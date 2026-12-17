from pathlib import Path

import torch

from ..windows import Trajectories


def load(cfg, split):
    data = cfg["data"]
    path = Path(data["root"]) / data["file"]
    obs, targets = torch.load(path, map_location="cpu", weights_only=True)[split]
    return Trajectories(obs, targets, data.get("train_window") if split == "train" else None)
