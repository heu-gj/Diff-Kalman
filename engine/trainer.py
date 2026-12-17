import json
import random
from pathlib import Path

import torch

from datasets import build_system
from datasets.loader import build_loader
from models import DiffKalman
from utils.config import save_config
from utils.logger import Logger, TrainingTable, display, progress, report_checkpoints, training_summary
from utils.plots import save_curves
from utils.tools import get_device, move_batch, new_run, save_checkpoint, set_seed
from .metrics import Metrics
from .validator import Validator


class Trainer:
    def __init__(self, cfg, resume=None, smoke=False):
        self.cfg = cfg
        self.opts = cfg["train"]
        self.windowed = "steps" in self.opts
        self.device = get_device(cfg["device"])
        self.smoke = smoke
        set_seed(cfg["seed"])
        self.train_loader = build_loader(cfg, "train", smoke)
        self.val_loader = build_loader(cfg, "val", smoke)
        self.model = DiffKalman(build_system(cfg), **cfg["model"]).to(self.device)
        if self.model.increment_scale is not None and not resume:
            dataset = self.train_loader.dataset
            if isinstance(dataset, torch.utils.data.Subset):
                dataset = dataset.dataset
            if not hasattr(dataset, "training_states"):
                raise ValueError("normalize_increment requires dataset.training_states()")
            self.model.fit_increment_scale(dataset.training_states())
        self.validator = Validator(cfg, self.model, self.device)
        self.criterion = self.validator.criterion
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.opts["lr"],
                                          weight_decay=self.opts["weight_decay"])
        self.scheduler = None
        if self.opts["plateau"]:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=5)
        self.best = {}
        self.start = 1
        if resume:
            self.directory = Path(resume).resolve().parent.parent
            self.restore(resume)
        else:
            self.directory = new_run(cfg, "smoke" if smoke else "train")
            (self.directory / "weights").mkdir()
        save_config(cfg, self.directory)
        self.logger = Logger(cfg, self.directory)

    def restore(self, path):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        self.model.load_state_dict(ckpt["state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        self.start = ckpt["epoch"] + 1
        self.best = ckpt["best"]
        # Older epoch runs stored the joint record only as best.pt.
        weights = self.directory / "weights"
        if "joint" in self.best and not (weights / "best_joint.pt").exists():
            old = torch.load(weights / "best.pt", map_location="cpu", weights_only=True)
            if old["epoch"] != self.best["joint"]["epoch"]:
                raise ValueError("Existing best.pt does not match the saved joint record")
            save_checkpoint(weights / "best_joint.pt", old)
        if self.windowed:
            self.train_loader.generator.set_state(ckpt["window_rng"])
        random.setstate(ckpt["random"])
        torch.set_rng_state(ckpt["rng"])
        if self.device.type == "cuda" and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], self.device)

    def train_one_epoch(self, epoch):
        self.model.train()
        metrics = Metrics(self.criterion.inertial)
        every = self.opts["update_every"]
        with progress(self.train_loader, epoch, "Train") as bar:
            for i, batch in enumerate(self.train_loader):
                targets, inputs = move_batch(batch, self.device, self.smoke)
                self.optimizer.zero_grad(set_to_none=True)
                # Each recurrence is detached. NCLT averages detached-step losses
                # over chunks, while MOT17 and Lorenz take one Adam step per frame.
                for t, out in enumerate(self.model.iterate(**inputs)):
                    loss, parts = self.criterion(out, targets[:, t])
                    chunk_size = min(every, targets.size(1) - t // every * every)
                    (loss / chunk_size).backward()
                    if (t + 1) % every == 0 or t + 1 == targets.size(1):
                        if self.opts["grad_clip"]:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.opts["grad_clip"],
                                                           error_if_nonfinite=True)
                        self.optimizer.step()
                        self.optimizer.zero_grad(set_to_none=True)
                    metrics.add(out, parts, target=targets[:, t])
                    if (t + 1) % 25 == 0 or t + 1 == targets.size(1):
                        display(bar, metrics, i, t + 1, targets.size(1))
        return metrics.result()

    def save_best(self, weights, payload):
        val, epoch = payload["metrics"], payload["epoch"]
        saved = []
        for key in ("prior", "posterior"):
            if key not in self.best or val[key] < self.best[key]["mse"]:
                self.best[key] = {"mse": val[key], "epoch": epoch}
                save_checkpoint(weights / f"best_{key}.pt", payload)
                saved.append(key)
                if self.windowed and key == "posterior":
                    save_checkpoint(weights / "best.pt", payload)
        # Joint means strict improvement on both axes over the last joint
        # checkpoint. The two independent minima can occur in different rounds.
        previous = self.best.get("joint", {})
        if all(val[k] < previous.get(k, float("inf")) for k in ("prior", "posterior")):
            self.best["joint"] = dict(epoch=epoch, prior=val["prior"], posterior=val["posterior"])
            save_checkpoint(weights / "best_joint.pt", payload)
            saved.append("joint")
            if not self.windowed:
                save_checkpoint(weights / "best.pt", payload)
        return saved

    def save(self, epoch, val):
        weights = self.directory / "weights"
        payload = dict(config=self.cfg, epoch=epoch, state_dict=self.model.state_dict(),
                       metrics=val, smoke=self.smoke)
        if self.windowed:
            payload["step"] = epoch
        saved = self.save_best(weights, payload) if val is not None else []
        period = self.opts["save_period"]
        if period and epoch % period == 0:
            save_checkpoint(weights / f"epoch{epoch}.pt", payload)
        if self.windowed:
            payload["window_rng"] = self.train_loader.generator.get_state()
        payload.update(optimizer=self.optimizer.state_dict(), best=self.best,
                       scheduler=self.scheduler.state_dict() if self.scheduler else None,
                       random=random.getstate(), rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None)
        save_checkpoint(weights / "last.pt", payload)
        (self.directory / "metrics.json").write_text(
            json.dumps(dict(epoch=epoch, val=val, best=self.best, smoke=self.smoke), indent=2),
            encoding="utf-8")
        return saved

    def test_best(self):
        loader = build_loader(self.cfg, "test", self.smoke)
        directory = self.directory / "test"
        directory.mkdir(exist_ok=True)
        unit = "step" if self.windowed else "epoch"
        results = {}
        for key in ("prior", "posterior", "joint"):
            path = self.directory / "weights" / f"best_{key}.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            if ckpt["epoch"] != self.best[key]["epoch"]:
                raise ValueError(f"{path.name} does not match its validation record")
            self.model.load_state_dict(ckpt["state_dict"])
            metrics, _ = self.validator.evaluate(loader, stage="Test", directory=directory / key,
                                                 smoke=self.smoke, summary=False)
            results[key] = {"weights": path.name, unit: ckpt["epoch"],
                            "validation": ckpt["metrics"], "metrics": metrics}
        result = dict(checkpoints=results, smoke=self.smoke)
        if self.windowed:
            # Keep the original Lorenz summary fields tied to the posterior pick.
            result.update(best_step=self.best["posterior"]["epoch"],
                          best_validation_mse=self.best["posterior"]["mse"],
                          metrics=results["posterior"]["metrics"])
        (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        report_checkpoints(results, unit, self.model.system.fusion, directory, self.validator.baseline_name)

    def train(self):
        name = self.cfg["name"]
        unit = "Step" if self.windowed else "Epoch"
        total = self.opts["steps" if self.windowed else "epochs"]
        interval = self.opts.get("eval_every", 1)
        table = TrainingTable(unit, self.device, self.model.system.fusion, self.validator.baseline_name)
        duration = f"{total} {unit.lower()}" + ("s" if total != 1 else "")
        print(f"Diff-Kalman | {name} | {self.device} | seed {self.cfg['seed']} | {duration}")
        print(f"Run: {self.directory}", flush=True)
        training_summary(self.cfg, self.train_loader, self.val_loader, self.optimizer.param_groups[0]["lr"],
                         self.start, self.smoke)
        print("Prior / Posterior:", "RMSE [m]" if table.fusion else "MSE [dB]")
        if self.smoke:
            print("SMOKE TEST: at most 2 sequences x 8 steps per split")
        try:
            for epoch in range(self.start, total + 1):
                label = f"{epoch}/{total}"
                lr = self.optimizer.param_groups[0]["lr"]
                table.header()
                train = self.train_one_epoch(label)
                table.show(label, "Train", train, lr)
                val, plots = None, []
                if epoch == 1 or epoch % interval == 0 or epoch == total:
                    period = self.cfg["swanlab"]["plot_interval"]
                    draw = (period and epoch % period == 0) or epoch == total
                    val, plots = self.validator.evaluate(self.val_loader, summary=False, smoke=self.smoke,
                                                          directory=self.directory if draw else None)
                    if self.scheduler:
                        self.scheduler.step(val["posterior_rmse"])
                saved = self.save(epoch, val)
                if val is not None:
                    table.show("", "Val", val, saved=saved)
                self.logger.log(epoch, lr, train, val, plots)
            save_curves(self.directory)
            if self.opts.get("test_best", True):
                self.test_best()
            else:
                print(f"Best validation {unit.lower()}s: " + ", ".join(
                    f"{key}={record['epoch']}" for key, record in self.best.items()))
        finally:
            self.logger.close()
