import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch

from engine.trainer import Trainer
from utils.logger import TrainingTable, report


class SelectionTest(unittest.TestCase):
    def test_independent_minima_and_strict_joint(self):
        for windowed in (False, True):
            trainer = Trainer.__new__(Trainer)
            trainer.windowed = windowed
            trainer.best = {}
            saved = {}

            def capture(path, payload):
                saved[path.name] = payload["epoch"]

            with patch("engine.trainer.save_checkpoint", side_effect=capture):
                notices = []
                for epoch, (prior, post) in enumerate([(8, 8), (6, 6), (4, 7), (7, 3), (6, 5)], 1):
                    val = dict(prior=prior, posterior=post, kf_prior=1, kf_posterior=1)
                    notices.append(trainer.save_best(Path("weights"), dict(epoch=epoch, metrics=val)))
            all_three = ["prior", "posterior", "joint"]
            self.assertEqual(notices, [all_three, all_three, ["prior"], ["posterior"], []])
            self.assertEqual(saved["best_prior.pt"], 3)
            self.assertEqual(saved["best_posterior.pt"], 4)
            self.assertEqual(saved["best_joint.pt"], 2)
            self.assertEqual(saved["best.pt"], 4 if windowed else 2)

    def test_report_units(self):
        for fusion, metric, unit in [(False, "db", "[dB]"), (True, "rmse", "[m]")]:
            values = {f"{k}_{metric}": 1. for k in ("prior", "posterior", "kf_prior", "kf_posterior")}
            output = io.StringIO()
            with redirect_stdout(output):
                report(values, fusion, "Test")
            self.assertIn(f"Prior {unit}", output.getvalue())
            self.assertIn(f"Posterior {unit}", output.getvalue())
            self.assertNotIn("Error", output.getvalue())

    def test_train_and_val_alignment(self):
        table = TrainingTable("Epoch", torch.device("cpu"), False)
        table.width = 100
        values = dict(total=2., prior_db=1., posterior_db=0., kf_prior_db=3., kf_posterior_db=2.)
        output = io.StringIO()
        with redirect_stdout(output):
            table.header()
            table.show("7/300", "Train", values, 1e-5)
            table.show("", "Val", values, saved=["prior", "joint"])
            table.header()
            table.show("8/300", "Train", values, 1e-5)
            table.show("", "Val", values)
        lines = output.getvalue().splitlines()
        self.assertEqual(output.getvalue().count("Epoch"), 2)
        self.assertIn("Prior [dB]", lines[1])
        self.assertIn("Posterior [dB]", lines[1])
        self.assertEqual(output.getvalue().count("KF/EKF"), 2)
        train, val, baseline, notice = lines[3:7]
        self.assertEqual(train.index("Train"), baseline.index("KF/EKF"))
        self.assertEqual(val.index("1.0000"), baseline.index("3.0000"))
        self.assertEqual(output.getvalue().count("Saved:"), 1)
        self.assertEqual(notice.index("Saved:"), baseline.index("KF/EKF"))
        self.assertEqual(notice.strip(), "Saved: Best Prior | Best Joint (both improved)")
        self.assertEqual(train.index("Train"), val.index("Val"))
        self.assertIn("7/300", train)
        self.assertNotIn("7/300", val)

    def test_windowed_validation_notice(self):
        table = TrainingTable("Step", torch.device("cpu"), False)
        values = dict(total=2., prior_db=1., posterior_db=0., kf_prior_db=3., kf_posterior_db=2.)
        output = io.StringIO()
        with redirect_stdout(output):
            table.show("50/3500", "Train", values, 1e-5)
            table.show("", "Val", values, saved=["posterior"])
        train, val, baseline, notice = output.getvalue().splitlines()
        self.assertIn("50/3500", train)
        self.assertIn("Val", val)
        self.assertIn("KF/EKF", baseline)
        self.assertEqual(notice.strip(), "Saved: Best Posterior")
