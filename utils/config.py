from pathlib import Path

import yaml


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg["name"] not in ("mot17", "lorenz", "nclt", "euroc"):
        raise ValueError("Unknown system")
    if cfg["data"].get("eval_start", 0) not in (0, 1):
        raise ValueError("data.eval_start must be 0 or 1")
    train = cfg["train"]
    # YAML exposes both duration keys; existing training code uses the active key.
    for key in ("epochs", "steps"):
        if train.get(key) is None:
            train.pop(key, None)
    if ("steps" in train) == ("epochs" in train):
        raise ValueError("Specify exactly one of train.steps and train.epochs")
    if "steps" in train:
        if cfg["name"] != "lorenz" or train["update_every"] != 1:
            raise ValueError("train.steps requires Lorenz with per-frame Adam updates")
        if not 2 <= (cfg["data"].get("train_window") or 0) <= 3000:
            raise ValueError("Lorenz window training requires train_window in [2, 3000]")
    if train.get("eval_every", 1) < 1:
        raise ValueError("train.eval_every must be positive")
    unit = "steps" if "steps" in train else "epochs"
    for key in (unit, "batch_size", "eval_batch_size", "update_every"):
        if cfg["train"][key] < 1:
            raise ValueError(f"train.{key} must be positive")
    return cfg


def save_config(cfg, directory):
    train = cfg["train"]
    duration = {k: train.get(k) for k in ("epochs", "steps")}
    snapshot = {}
    for key, value in train.items():
        if key in duration:
            snapshot.update(duration)
        else:
            snapshot[key] = value
    (directory / "config.yaml").write_text(
        yaml.safe_dump(dict(cfg, train=snapshot), sort_keys=False), encoding="utf-8"
    )
