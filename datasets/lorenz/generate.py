"""Decimate the original high-resolution trajectory and perturb the observations."""
import argparse
from pathlib import Path

import torch


def generate(source, dest, variance, seed):
    [truth] = torch.load(source, weights_only=True, map_location="cpu")["All Data"]
    # dt_gen=1e-5, dt=0.02, offset=0. Same latent trajectory across all splits.
    truth = truth[:, :, ::2000]
    if truth.shape != (1, 3, 3000):
        raise ValueError(f"Unexpected decimated shape: {truth.shape}")
    rng = torch.Generator().manual_seed(seed)

    def sample(count):
        target = truth.repeat(count, 1, 1)
        noise = torch.randn(target.shape, generator=rng, dtype=target.dtype)
        return target + noise * variance**0.5, target

    test, train, val = sample(10), sample(1000), sample(10)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"Lorenze_xyz_T3000_train1000_val10_test10_r{variance:g}.pt"
    with path.open("xb") as f:
        torch.save([*train, *val, *test], f)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("data/lorenz"))
    parser.add_argument("--variance", type=float, choices=[1, .1, .01, .001], default=1)
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    generate(args.source, args.dest, args.variance, args.seed)
