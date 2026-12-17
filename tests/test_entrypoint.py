import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from datasets.lorenz.dataset import load
from datasets.loader import build_loader
from train import parse_args
from utils.config import load_config
from utils.logger import training_summary


class EntryPointTest(unittest.TestCase):
    def test_shared_config_keys(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        reference = yaml.safe_load((root / "mot17.yaml").read_text(encoding="utf-8"))
        for path in root.glob("*.yaml"):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            for section in ("model", "train", "loss", "swanlab"):
                self.assertEqual(list(raw[section]), list(reference[section]), path.name)
            cfg = load_config(path)
            active = "steps" if cfg["name"] == "lorenz" else "epochs"
            self.assertEqual({"steps", "epochs"}.intersection(cfg["train"]), {active})

    def test_modes(self):
        self.assertEqual(parse_args(["--config", "configs/lorenz.yaml"]).mode, "train")
        self.assertEqual(parse_args(["--config", "configs/lorenz.yaml", "--steps", "5"]).steps, 5)
        for mode in ("val", "test"):
            args = parse_args(["--mode", mode, "--weights", "model.pt"])
            self.assertEqual(args.mode, mode)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--mode", mode])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--mode", mode, "--weights", "model.pt", "--epochs", "2"])

    def test_window_draw_matches_server(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/lorenz.yaml")
        cfg["train"]["batch_size"] = 32  # Reference run, independent of local tuning.
        self.assertEqual(cfg["train"]["steps"], 3500)
        self.assertEqual(cfg["train"]["eval_every"], 50)
        self.assertEqual(cfg["data"]["eval_start"], 1)
        self.assertEqual(cfg["model"]["embedding_dim"], 128)
        self.assertEqual(cfg["model"]["hidden_dim"], 128)
        # Encode the source sample ID and frame number in each observation.
        obs = torch.arange(3000000, dtype=torch.float32).view(1000, 1, 3000)
        with patch("datasets.lorenz.dataset.torch.load", return_value=[obs, obs + 1]):
            loader = build_loader(cfg, "train")
        self.assertEqual(len(loader.dataset), 1000)
        self.assertEqual(len(loader), 1)
        before = loader.generator.get_state()
        output = io.StringIO()
        with redirect_stdout(output):
            training_summary(cfg, loader, loader, 1e-5, 1, False)
        self.assertIn("256 updates/step", output.getvalue())
        self.assertTrue(torch.equal(before, loader.generator.get_state()))
        rng = torch.Generator().manual_seed(cfg["seed"])
        for _ in range(3):
            ids = torch.randint(1000, (32,), generator=rng)
            starts = torch.randint(2745, (32,), generator=rng)
            expected = 3000 * ids[:, None] + starts[:, None] + torch.arange(256)
            batch = next(iter(loader))
            torch.testing.assert_close(batch["observations"][:, :, 0], expected.float())
            torch.testing.assert_close(batch["targets"][:, :, 0], expected.float() + 1)

    def test_lorenz_windows(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs/lorenz.yaml")
        timeline = torch.arange(3000).expand(1, 3, -1).float()
        archive = [timeline + offset for offset in (0, 1, 10, 11, 20, 21)]
        with patch("datasets.lorenz.dataset.torch.load", return_value=archive):
            train = load(cfg, "train")
            with patch("torch.randint", side_effect=[torch.tensor(0), torch.tensor(2744)]):
                for start in (0, 2744):
                    window = train[0]
                    expected = timeline[0, :, start:start+256].T
                    torch.testing.assert_close(window["observations"], expected)
                    torch.testing.assert_close(window["targets"], expected + 1)
            for split, offset in (("val", 10), ("test", 20)):
                sample = load(cfg, split)[0]
                torch.testing.assert_close(sample["observations"], timeline[0].T + offset)
                torch.testing.assert_close(sample["targets"], timeline[0].T + offset + 1)
