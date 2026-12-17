from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .lorenz import dataset as lorenz
from .mot17 import dataset as mot17
from .nclt.dataset import NCLTDataset
from .euroc.dataset import EuRoCDataset


def build_loader(cfg, split, smoke=False):
    training = split == "train"
    data = cfg["data"]
    batch_size = cfg["train"]["batch_size" if training else "eval_batch_size"]
    if cfg["name"] == "euroc":
        dataset = EuRoCDataset(cfg, split)
        if not training:
            batch_size = 1
    elif cfg["name"] == "nclt":
        filename = split + ("_rtk" if data["use_rtk"] else "") + ".pt"
        dataset = NCLTDataset(Path(data["root"]) / filename, split,
                              window_size=data["train_window"] if training else None,
                              stride=data["stride"])
        if not training or not data["train_window"]:
            batch_size = 1  # Each drive has its own length.
    else:
        dataset = {"mot17": mot17, "lorenz": lorenz}[cfg["name"]].load(cfg, split)

    # Validation must not advance the global RNG used by training dropout.
    generator = None
    if cfg["name"] == "lorenz" and "steps" in cfg["train"]:
        if training:
            return lorenz.WindowBatch(dataset, 2 if smoke else batch_size, cfg["seed"])
        generator = torch.Generator().manual_seed(cfg["seed"])
    if smoke:
        dataset = Subset(dataset, range(min(2, len(dataset))))
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, generator=generator,
                      num_workers=0 if smoke else data["workers"])
