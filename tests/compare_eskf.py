"""Full-rate NumPy diagnostic, run with python -m tests.compare_eskf."""
import argparse
import csv
import json
from pathlib import Path
import zlib

import numpy as np
import torch
from matplotlib.figure import Figure

from tests.reference_eskf import GRAVITY, predict_covariance, propagate, update


def evaluate(item, args):
    name = item["sequence"]
    calib = item["calibration"]["imu0"]
    if not np.allclose(np.reshape(calib["T_BS"]["data"], (4, 4)), np.eye(4)):
        raise ValueError("Expected IMU body frame")
    noise = [args.noise_scale * float(calib[key]) for key in ("gyroscope_noise_density", "accelerometer_noise_density",
                                           "gyroscope_random_walk", "accelerometer_random_walk")]
    dt = item["dt"].numpy()
    gyro = item["gyroscope"].numpy().astype(float)
    accel = item["accelerometer"].numpy().astype(float)
    truth = item["position"].numpy().astype(float)
    x = np.concatenate([item[key][0].numpy() for key in
                        ("position", "velocity", "quaternion", "gyro_bias", "accel_bias")]).astype(float)
    x[6:10] /= np.linalg.norm(x[6:10])
    free = x.copy()
    P = np.diag(np.repeat(args.initial_std, 3) ** 2)
    stride = int(calib["rate_hz"]) // args.hz
    ids = np.arange(stride, len(dt), stride)
    rng = np.random.default_rng([args.seed, zlib.crc32(name.encode())])
    obs = truth[ids] + args.sigma * rng.standard_normal((len(ids), 3))
    prior = np.empty_like(truth)
    post = np.empty_like(truth)
    imu = np.empty_like(truth)
    prior[0] = post[0] = imu[0] = x[:3]
    min_eig = np.inf
    norm_error = 0.
    nis = []
    for k in range(1, len(dt)):
        inputs = ((gyro[k-1] + gyro[k]) / 2, (accel[k-1] + accel[k]) / 2, dt[k])
        free = propagate(free, *inputs, linearize=False)
        imu[k] = free[:3]
        x, F = propagate(x, *inputs)
        P = predict_covariance(P, F, dt[k], noise)
        prior[k] = x[:3]
        if k % stride == 0:
            z = obs[k // stride - 1]
            r = z - x[:3]
            nis.append(r @ np.linalg.solve(P[:3, :3] + args.sigma**2 * np.eye(3), r))
            x, P = update(x, P, z, args.sigma)
        post[k] = x[:3]
        min_eig = min(min_eig, np.linalg.eigvalsh(P)[0])
        norm_error = max(norm_error, abs(np.linalg.norm(x[6:10]) - 1))
        if min_eig < -1e-10 or norm_error > 1e-10 or not np.isfinite(P).all():
            raise ValueError(f"{name} frame {k}: invalid covariance or orientation")

    def rmse(diff):
        return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))

    row = dict(sequence=name, frames=len(dt)-1, fixes=len(ids),
               imu_m=rmse((imu-truth)[1:]), prior_m=rmse((prior-truth)[1:]),
               post_m=rmse((post-truth)[1:]), fix_prior_m=rmse(prior[ids]-truth[ids]),
               fix_post_m=rmse(post[ids]-truth[ids]), obs_m=rmse(obs-truth[ids]),
               mean_nis=float(np.mean(nis)), min_eigenvalue=float(min_eig), max_norm_error=float(norm_error))
    if not np.isfinite(list(row.values())[1:]).all():
        raise ValueError(name)
    t = np.cumsum(dt)
    np.savez_compressed(args.output / f"{name}.npz", timestamp_ns=item["timestamp_ns"].numpy(),
                        fix_indices=ids, observations=obs, imu=imu, prior=prior, posterior=post)
    fig = Figure(figsize=(12, 4), layout="constrained")
    ax, err = fig.subplots(1, 2)
    ax.plot(*truth[:, :2].T, label="Reference", lw=2)
    ax.plot(*post[:, :2].T, label="ESKF", lw=1)
    ax.set(xlabel="X [m]", ylabel="Y [m]", title=name, aspect="equal")
    for label, positions in [("IMU only", imu), ("ESKF", post)]:
        err.semilogy(t[1:], np.linalg.norm((positions-truth)[1:], axis=1), label=label)
    err.set(xlabel="Time [s]", ylabel="3D position error [m]", title="Known initial state")
    for a in (ax, err):
        a.legend()
        a.grid(alpha=0.25)
    fig.savefig(args.output / f"{name}.png", dpi=130)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hz", type=int, default=10)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--noise-scale", type=float, default=5.0)
    parser.add_argument("--initial-std", nargs=5, type=float, default=[0.] * 5,
                        help="Initial standard deviations: p v theta bg ba")
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["val"])
    args = parser.parse_args()
    if args.hz <= 0 or 200 % args.hz or not 0 < args.sigma < np.inf or args.seed < 0:
        parser.error("Use a divisor of 200 Hz, positive finite sigma and nonnegative seed")
    if not 0 < args.noise_scale < np.inf or not all(0 <= s < np.inf for s in args.initial_std):
        parser.error("Invalid noise scale or initial standard deviations")
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), gravity=GRAVITY.tolist(), initialization="reference frame 0",
                  metric="3D position RMSE, no alignment, exclude frame 0; fix_* only at updates",
                  observations="simulated from reference, independent Gaussian per axis")
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str))
    with (args.output / "results.csv").open("w", newline="") as f:
        writer = None
        for split in args.splits:
            items = torch.load(args.root / f"{split}.pt", map_location="cpu", weights_only=True)
            for item in items:
                row = dict(split=split, **evaluate(item, args))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row["sequence"], "ESKF [m]", round(row["post_m"], 4), flush=True)


if __name__ == "__main__":
    main()
