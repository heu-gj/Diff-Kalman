"""Plots use the first validation track; the test set is never used during training."""
import csv

import torch


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_curves(directory):
    plt = pyplot()
    with (directory / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    unit = "step" if "step" in rows[0] else "epoch"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name in zip(axes, ("prior", "posterior", "covariance")):
        for split in ("train", "val"):
            key = f"{split}/{name}"
            points = [r for r in rows if r[key]]
            ax.plot([int(r[unit]) for r in points], [float(r[key]) for r in points], label=split)
        ax.set(title=name, xlabel=unit.title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "results.png", dpi=140)
    plt.close(fig)


def plot_track(directory, name, samples):
    plt = pyplot()
    folder = directory / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    target, prior, post, base, alpha, sp, sk = [torch.stack(s).cpu().numpy() for s in zip(*samples)]
    paths = []
    baseline = "ESKF" if name == "euroc" else "KF/EKF"

    def save(fig, key):
        fig.tight_layout()
        path = folder / f"{key}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)

    fig, axes = plt.subplots(target.shape[-1], 1, figsize=(10, 2.4 * target.shape[-1]))
    for i, ax in enumerate(axes):
        for values, label in ((target, "Truth"), (base, baseline), (prior, "Prior"), (post, "Posterior")):
            ax.plot(values[:, i], label=label, lw=1)
    axes[0].legend(ncol=4)
    save(fig, "states")
    fig = plt.figure(figsize=(7, 6))
    dims = 3 if name in ("lorenz", "euroc") else 2
    ax = fig.add_subplot(projection="3d" if dims == 3 else None)
    for values, label in ((target, "Truth"), (base, baseline), (post, "Diff-Kalman")):
        ax.plot(*values[:, :dims].T, label=label, lw=1)
    ax.legend()
    save(fig, "trajectory")
    for values, label in ((alpha, "alpha"), (sp, "scale_p"), (sk, "scale_k")):
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(values)
        ax.set(xlabel="Step", ylabel=label)
        save(fig, label)
    return paths
