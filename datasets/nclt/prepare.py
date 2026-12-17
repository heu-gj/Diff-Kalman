"""Validate and import existing FilterNet NCLT wheel/GPS splits."""
import argparse
from pathlib import Path

import torch

from .dataset import NCLTDataset


def prepare(source, dest, rtk=False):
    dest.mkdir(exist_ok=True, parents=True)
    for split in ("train", "val", "test"):
        name = split + ("_rtk" if rtk else "") + ".pt"
        data = torch.load(source / name, map_location="cpu", weights_only=True)
        for seq in data:
            NCLTDataset._prepare_sequence(seq)
        with (dest / name).open("xb") as f:
            torch.save(data, f)
        print(name, len(data), "trajectories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("data/nclt"))
    parser.add_argument("--rtk", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.dest, args.rtk)
