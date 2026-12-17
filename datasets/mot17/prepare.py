"""Convert the original DatasetMOTS4 numpy archives into tensor-only splits."""
import argparse
from pathlib import Path

import numpy as np
import torch


def prepare(path, dest):
    # The original .pt files use NumPy arrays from numpy.core, not plain tensors.
    core = np._core if hasattr(np, "_core") else np.core
    # Torch 2.5 expects callables, not (callable, name) pairs. Resolve the
    # original NumPy 1.x archive name even when running under NumPy 2.x.
    def _reconstruct(*args):
        return core.multiarray._reconstruct(*args)

    _reconstruct.__module__ = "numpy.core.multiarray"
    _reconstruct.__qualname__ = "_reconstruct"
    types = [type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64)]
    with torch.serialization.safe_globals([np.ndarray, np.dtype, _reconstruct, *types]):
        data = torch.load(path, weights_only=True, map_location="cpu")
    result = {}
    for i, split in enumerate(("train", "val", "test")):
        obs, gt = [torch.as_tensor(t[:, 2:6, :]).clamp_min(0).transpose(1, 2)
                   for t in data[2*i:2*i+2]]
        velocity = torch.diff(gt, dim=1, prepend=gt[:, :1])
        result[split] = (obs.float().contiguous(), torch.cat([gt, velocity], dim=2).float())
    dest.mkdir(exist_ok=True, parents=True)
    out = dest / f"T{gt.size(1)}.pt"
    with out.open("xb") as f:
        torch.save(result, f)
    print(path, "->", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("data/mot17"))
    args = parser.parse_args()
    paths = sorted(args.source.glob("mot17_xywh_T*_train*_val*_test*.pt")) if args.source.is_dir() else [args.source]
    if not paths:
        parser.error("No original MOT17 split archives found")
    for path in paths:
        prepare(path, args.dest)
