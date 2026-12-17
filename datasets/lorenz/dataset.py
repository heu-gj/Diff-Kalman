from pathlib import Path

import torch

from ..windows import Trajectories


class WindowBatch:
    """Each iteration draws exactly one batch, as in the windowed server run."""

    def __init__(self, dataset, batch_size, seed):
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return 1

    def __iter__(self):
        data = self.dataset
        # Match the original CPU generator: all sample IDs, then all start indices.
        ids = torch.randint(len(data), (self.batch_size,), generator=self.generator)
        starts = torch.randint(data.obs.size(1) - data.window + 1, (self.batch_size,),
                               generator=self.generator)
        times = starts[:, None] + torch.arange(data.window)
        yield {"observations": data.obs[ids[:, None], times],
               "targets": data.target[ids[:, None], times]}


def load(cfg, split):
    data = cfg["data"]
    r = cfg["system"]["r_var"]
    path = Path(data["root"]) / f"Lorenze_xyz_T3000_train1000_val10_test10_r{r:g}.pt"
    tensors = torch.load(path, weights_only=True, map_location="cpu")
    i = {"train": 0, "val": 2, "test": 4}[split]
    limit = data.get("train_count") if split == "train" else None
    obs, target = [t[:limit].transpose(1, 2).float() for t in tensors[i:i+2]]
    window = data.get("train_window") if split == "train" else None
    return Trajectories(obs, target, window)
