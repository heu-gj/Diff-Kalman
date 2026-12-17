import csv
import os
import shutil
import sys
import time
import warnings

import torch
from tqdm import tqdm

if sys.platform == "win32":
    from colorama import just_fix_windows_console

    just_fix_windows_console()


def use_color():
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb"


def style(text, code):
    return f"\033[{code}m{text}\033[0m" if use_color() else text


def heading(header):
    print(style(header, "1;36"))
    print(style("-" * len(header), "2"), flush=True)


def training_summary(cfg, train, val, lr, start, smoke):
    """Use loader metadata only: sampling a window would advance the training RNG."""
    opts, model = cfg["train"], cfg["model"]
    draw = "steps" in opts
    unit = "step" if draw else "epoch"
    dataset = train.dataset
    base = dataset.dataset if isinstance(dataset, torch.utils.data.Subset) else dataset
    window = getattr(base, "window", None) or cfg["data"].get("train_window")
    every = opts["update_every"]
    if window:
        window = min(window, 8) if smoke else window
        updates = len(train) * ((window + every - 1) // every)
    else:
        # Full-length NCLT drives have different lengths and use batch size one.
        lengths = [end - begin for _, begin, end in base.index][:len(dataset)]
        updates = sum(((min(n, 8) if smoke else n) + every - 1) // every for n in lengths)
    count = len(dataset)

    def batch(actual, configured):
        return str(actual) if actual == configured else f"{actual} (configured {configured})"

    size = train.batch_size if draw else min(train.batch_size, count)
    interval = opts.get("eval_every", 1)
    schedule = f"every {unit}" if interval == 1 else f"first, every {interval}, last"
    print(style("Training settings", "1;36"))
    print(f"  Train   {count} samples | batch {batch(size, opts['batch_size'])} | batches/{unit}: {len(train)}")
    print(f"  Model   window {window or 'full'} | history {model['history_length']} | "
          f"embed {model['embedding_dim']} | hidden {model['hidden_dim']} | heads {model['num_heads']}")
    print(f"  Adam    LR {lr:g} | clip {opts['grad_clip'] or 'off'} | update every {every} frames | "
          f"{updates} updates/{unit}")
    print(f"  Val     batch {batch(val.batch_size, opts['eval_batch_size'])} | {schedule} | start {unit} {start}")
    weights = " | ".join(f"{key}={value:g}" for key, value in cfg["loss"].items())
    print(f"  Loss    {weights}")
    print(f"  Model   normalize_increment={model.get('normalize_increment', False)} | "
          f"alpha_init_bias={model.get('alpha_init_bias')}", flush=True)


def progress(loader, label, stage):
    # A batch may contain a single, very long rollout. Show fractional batch
    # progress, then clear the line before printing the permanent summary.
    color = "cyan" if stage == "Train" else "green"
    return tqdm(total=len(loader), desc=f"{label:>9}  {stage:<6}", leave=False,
                file=sys.stdout, disable=None, mininterval=0.25, miniters=0,
                colour=color if use_color() else None,
                ncols=min(96, shutil.get_terminal_size().columns - 1),
                bar_format="{desc}  {percentage:3.0f}% {bar:12}  {elapsed}  ETA {remaining}{postfix}")


def display(bar, metrics, batch, frame, length):
    if bar.disable:
        return
    if bar.n == 0 or time.time() - bar.last_print_t >= bar.mininterval:
        loss = float(metrics.total["total"] / metrics.count)
        bar.set_postfix_str(f"Loss {loss:.4g}", refresh=False)
    bar.update(batch + frame / length - bar.n)


def score_headers(fusion):
    unit = "[m]" if fusion else "[dB]"
    return f"Prior {unit}", f"Posterior {unit}"


class TrainingTable:
    """Train and validation share columns. Only Train starts a new round."""

    def __init__(self, unit, device, fusion, baseline="KF/EKF"):
        self.baseline = baseline
        self.unit = unit
        self.device = device
        self.fusion = fusion
        self.metric = "rmse" if fusion else "db"
        self.width = shutil.get_terminal_size().columns

    def row(self, label, stage, loss, prior, post, lr, gpu, velocity="Vel [m/s]", attitude="Rot [deg]"):
        fields = [f"{label:>9}", f"{stage:<6}", f"{loss:>10}", f"{prior:>10}", f"{post:>14}"]
        width = self.width
        if self.baseline == "ESKF":
            fields.extend([f"{velocity:>9}", f"{attitude:>9}"])
            width -= 22
        if width >= 69:
            fields.append(f"{lr:>9}")
        if width >= 79 and self.device.type == "cuda":
            fields.append(f"{gpu:>8}")
        return "  ".join(fields).rstrip()

    def header(self):
        header = self.row(self.unit, "Stage", "Loss", *score_headers(self.fusion), "LR", "GPU GiB")
        print()
        heading(header)

    def show(self, label, stage, values, lr=None, *, saved=()):
        def motion(prefix):
            return [f"{values[prefix + key]:.4g}" for key in ("velocity_rmse", "attitude_rmse")] if self.baseline == "ESKF" else []

        gpu = ""
        if stage == "Train" and self.device.type == "cuda":
            gpu = f"{torch.cuda.memory_reserved(self.device) / 2**30:.2f}"
        line = self.row(label, stage, f"{values['total']:.5g}", f"{values['prior_' + self.metric]:.4f}",
                        f"{values['posterior_' + self.metric]:.4f}",
                        "" if lr is None else f"{lr:.3g}", gpu, *motion(""))
        # Apply ANSI codes after padding so numeric columns stay aligned.
        print(line.replace(stage, style(stage, "36" if stage == "Train" else "1;32"), 1), flush=True)
        if stage == "Val":
            prior = values[f"kf_prior_{self.metric}"]
            post = values[f"kf_posterior_{self.metric}"]
            baseline = self.row("", self.baseline, "-", f"{prior:.4f}", f"{post:.4f}", "", "", *motion("kf_"))
            print(style(baseline, "2"), flush=True)
            if saved:
                names = {"prior": "Best Prior", "posterior": "Best Posterior",
                         "joint": "Best Joint (both improved)"}
                notice = " | ".join(names[key] for key in saved)
                print(style(f"{'':>9}  Saved: {notice}", "1;33"), flush=True)


def report_inertial(rows):
    groups = [
        ("Posterior RMSE", ["Vel [m/s]", "Rot [deg]", "Bg [rad/s]", "Ba [m/s^2]"],
         ["posterior_velocity_m_s", "posterior_rotation_deg", "posterior_gyro_rad_s", "posterior_accel_m_s2"]),
        ("Trajectory RMSE", ["ATE [m]", "RPE [m]", "RPE [deg]", "RTE3 [m]", "RTE5 [m]", "RTE10 [m]"],
         ["ate_m", "rpe_m", "rpe_deg", "rte_3m", "rte_5m", "rte_10m"]),
        ("Consistency", ["NIS", "NEES-P", "NEES-V", "NEES-R", "NEES-15", "Cov95 [%]", "PSD [%]"],
         ["nis", "nees_position", "nees_velocity", "nees_rotation", "nees_full", "coverage95_pct", "psd_pct"]),
    ]
    for title, labels, keys in groups:
        heading(f"{title:<19}" + "".join(f"{label:>11}" for label in labels))
        for name, values, prefix in rows:
            cells = [f"{values[prefix+k]:.4g}" if prefix+k in values else "N/A" for k in keys]
            print(f"{name:<19}" + "".join(f"{cell:>11}" for cell in cells))


def report(values, fusion, stage, baseline="KF/EKF"):
    metric = "rmse" if fusion else "db"
    scale = "RMSE" if fusion else "MSE"
    prior_label, post_label = score_headers(fusion)
    heading(f"{stage + ' | ' + scale:>18} {prior_label:>12} {post_label:>15}")
    for model, prefix in ((baseline, "kf_"), ("Diff-Kalman", "")):
        prior = values[f"{prefix}prior_{metric}"]
        post = values[f"{prefix}posterior_{metric}"]
        print(style(f"{model:>18} {prior:12.4f} {post:15.4f}", "2" if prefix else "1;32"))
    if "posterior_velocity_m_s" in values:
        report_inertial([(baseline, values, "kf_"), ("Diff-Kalman", values, "")])
    elif "velocity_rmse" in values:
        heading(f"{'Posterior RMSE':>18} {'Vel [m/s]':>12} {'Rot [deg]':>15}")
        for name, prefix in ((baseline, "kf_"), ("Diff-Kalman", "")):
            print(f"{name:>18} {values[prefix+'velocity_rmse']:12.4f} {values[prefix+'attitude_rmse']:15.4f}")


def report_checkpoints(results, unit, fusion, directory, baseline_name="KF/EKF"):
    metric = "rmse" if fusion else "db"
    scale = "RMSE" if fusion else "MSE"
    prior_label, post_label = score_headers(fusion)
    print(f"\nTest | {scale} | selected on validation")
    header = f"{'Checkpoint':<19} {unit.title():>7} {prior_label:>12} {post_label:>15}"
    heading(header)
    fields = ("prior", "posterior")
    baseline = results["prior"]["metrics"]
    scores = [baseline[f"kf_{key}_{metric}"] for key in fields]
    print(style(f"{baseline_name:<19} {'-':>7} {scores[0]:12.4f} {scores[1]:15.4f}", "2"))
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["checkpoint", unit, *(f"{k}_{metric}" for k in fields)])
        for result in results.values():
            scores = [result["metrics"][f"{k}_{metric}"] for k in fields]
            name = style(f"{result['weights']:<19}", "32")
            print(f"{name} {result[unit]:>7} {scores[0]:12.4f} {scores[1]:15.4f}")
            writer.writerow([result["weights"], result[unit], *scores])
    if "posterior_velocity_m_s" in baseline:
        report_inertial([(baseline_name, baseline, "kf_")] +
                        [(r["weights"], r["metrics"], "") for r in results.values()])
    print(f"Results: {directory / 'summary.csv'}", flush=True)


class Logger:
    def __init__(self, cfg, directory):
        self.path = directory / "results.csv"
        self.unit = "step" if "steps" in cfg["train"] else "epoch"
        self.tracker = None
        settings = cfg["swanlab"]
        if settings["enabled"]:
            try:
                import swanlab

                kwargs = {"workspace": settings["workspace"]} if settings["workspace"] else {}
                swanlab.init(project=settings["project"], config=cfg, mode=settings.get("mode", "offline"),
                             logdir=str(directory / "swanlog"),
                             experiment_name=f"{cfg['name']}-{directory.name}-s{cfg['seed']}", **kwargs)
                self.tracker = swanlab
            except Exception as exc:
                warnings.warn(f"SwanLab unavailable, continuing with local CSV: {exc}")

    def log(self, epoch, lr, train, val, plots):
        row = {self.unit: epoch, "lr": lr}
        for split, metrics in (("train", train), ("val", val or {})):
            row.update({f"{split}/{k}": v for k, v in metrics.items()})
        with self.path.open("a", newline="", encoding="utf-8") as f:
            # Step 1 is always validated. Reuse its header for sparse validation.
            if not f.tell():
                self.columns = list(row)
            elif not hasattr(self, "columns"):
                with self.path.open(encoding="utf-8") as source:
                    self.columns = next(csv.reader(source))
            writer = csv.DictWriter(f, fieldnames=self.columns)
            if f.tell() == 0:
                writer.writeheader()
            # Older EuRoC runs have no motion columns. Keep the existing CSV schema.
            if self.columns:
                for key in list(row):
                    if key not in self.columns and key.endswith(("velocity", "attitude", "velocity_rmse", "attitude_rmse")):
                        row.pop(key)
            writer.writerow(row)
        if self.tracker:
            try:
                row.update({f"plots/{p.stem}": self.tracker.Image(str(p)) for p in plots})
                self.tracker.log(row, step=epoch)
            except Exception as exc:
                warnings.warn(f"SwanLab logging failed: {exc}")

    def close(self):
        if self.tracker:
            self.tracker.finish()
