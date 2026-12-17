import torch
from torch.utils.data import Dataset


class Trajectories(Dataset):
    """One complete track or one random contiguous window per sample per epoch."""

    def __init__(self, obs, target, window=None):
        if obs.ndim != 3 or target.shape[:2] != obs.shape[:2]:
            raise ValueError("Expected aligned [B,T,D] observations and targets")
        if window is not None and not 0 < window <= obs.size(1):
            raise ValueError("train_window must fit the sequence")
        self.obs, self.target = obs, target
        self.window = window or obs.size(1)

    def __len__(self):
        return self.obs.size(0)

    def __getitem__(self, i):
        remaining = self.obs.size(1) - self.window
        start = torch.randint(remaining + 1, ()).item() if remaining else 0
        s = slice(start, start + self.window)
        return {"observations": self.obs[i, s], "targets": self.target[i, s]}
