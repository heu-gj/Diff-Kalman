import json
from types import SimpleNamespace

import torch

from datasets import build_system
from datasets.loader import build_loader
from models import DiffKalman, KalmanFilter, DiffKalmanLoss
from utils.config import load_config
from utils.logger import display, progress, report
from utils.plots import plot_track
from utils.tools import get_device, move_batch, new_run
from .metrics import InertialReport, Metrics


class Validator:
    def __init__(self, cfg, model, device):
        self.cfg, self.model, self.device = cfg, model, device
        self.baseline = KalmanFilter(model.system).to(device).eval()
        self.baseline_name = model.system.baseline_name
        self.criterion = DiffKalmanLoss(model.system, **cfg["loss"])
        self._val_loader = None
        self._references = {}

    def references(self, loader, i, inputs, cache):
        if not cache:
            yield from self.baseline.iterate(**inputs)
            return
        if loader is not self._val_loader:
            self._references.clear()
            self._val_loader = loader
        if i in self._references:
            yield from self._references[i]
            return
        saved = []
        for r in self.baseline.iterate(**inputs):
            saved.append(SimpleNamespace(prior=r.prior.clone(), posterior=r.posterior.clone()))
            yield r
        self._references[i] = saved

    @torch.inference_mode()
    def evaluate(self, loader, stage="Val", directory=None, smoke=False, summary=True):
        self.model.eval()
        metrics, samples = Metrics(self.criterion.inertial), []
        n = self.model.n
        details = None
        if self.criterion.inertial and stage == "Test":
            details = InertialReport(self.cfg["data"]["hz"], self.model.system.R)
        start = self.cfg["data"].get("eval_start", 0)
        with progress(loader, "", stage) as bar:
            for i, batch in enumerate(loader):
                targets, inputs = move_batch(batch, self.device, smoke)
                outputs = self.model.iterate(**inputs)
                # Only the ordered, deterministic EuRoC validation split is reusable.
                cache = (stage == "Val" and not smoke and self.criterion.inertial
                         and getattr(getattr(loader, "dataset", None), "split", None) == "val"
                         and isinstance(loader.sampler, torch.utils.data.SequentialSampler))
                references = self.references(loader, i, inputs, cache)
                track, reference = [], []
                for t, (out, ref) in enumerate(zip(outputs, references, strict=True)):
                    if t < start:
                        continue  # Process warmup frames, but omit them from scores.
                    if details:
                        track.append(out)
                        reference.append(ref)
                    target = targets[:, t]
                    _, parts = self.criterion(out, target)
                    metrics.add(out, parts, ref, target if self.criterion.inertial else target[:, :n])
                    if directory is not None and i == 0:
                        samples.append((target[0, :n], out.prior[0, :n], out.posterior[0, :n],
                                        ref.posterior[0, :n], out.alpha[0],
                                        out.scale_p[0].diag(), out.scale_k[0].diag()))
                    if (t + 1) % 25 == 0 or t + 1 == targets.size(1):
                        display(bar, metrics, i, t + 1, targets.size(1))
                if details:
                    dataset = loader.dataset
                    if isinstance(dataset, torch.utils.data.Subset):
                        name = dataset.dataset.names[dataset.indices[i]]
                    else:
                        name = dataset.names[i]
                    details.add(name, targets[0, start:], track)
                    details.add(name, targets[0, start:], reference, "kf_")
        result = metrics.result()
        if details:
            result.update(details.result())
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "sequences.json").write_text(json.dumps(details.sequences, indent=2), encoding="utf-8")
        if summary:
            report(result, self.model.system.fusion, stage, self.baseline_name)
        plots = plot_track(directory, self.cfg["name"], samples) if samples else []
        return result, plots


def run_evaluation(split, weights, config=None, device=None, eval_start=None, smoke=False):
    saved = torch.load(weights, weights_only=True, map_location="cpu")
    cfg = load_config(config) if config else saved.get("config")
    if not cfg:
        raise ValueError("Provide --config for weights without metadata")
    if saved.get("config") and saved["config"]["name"] != cfg["name"]:
        raise ValueError("Dataset differs from the checkpoint")
    if eval_start is not None:
        cfg["data"]["eval_start"] = eval_start
    device = get_device(device or cfg["device"])
    model = DiffKalman(build_system(cfg), **cfg["model"])
    model.load_state_dict(saved.get("state_dict", saved), strict=True)
    model.to(device)
    smoke = smoke or saved.get("smoke", False)
    print(f"{cfg['name']} | {split} | first scored frame: {cfg['data'].get('eval_start', 0)} | smoke: {smoke}")
    loader = build_loader(cfg, split, smoke)
    directory = new_run(cfg, ("smoke_" if smoke else "") + split)
    values, _ = Validator(cfg, model, device).evaluate(loader, split.title(), directory=directory, smoke=smoke)
    record = dict(weights=str(weights), split=split, smoke=smoke, config=cfg, metrics=values)
    (directory / "metrics.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved to {directory}")
