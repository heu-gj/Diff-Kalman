"""Prepare EuRoC raw sequences without interpolating or synthesizing observations."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml


def read_csv(path, width):
    # Parsing nanoseconds through float64 would lose sub-microsecond offsets.
    rows = np.loadtxt(path, delimiter=",", skiprows=1,
                      dtype=[("ns", "i8"), ("data", "f8", (width,))])
    if rows.size < 2 or not np.isfinite(rows["data"]).all():
        raise ValueError(f"Invalid samples in {path}")
    return rows["ns"], rows["data"]


def match(imu, ref):
    if any(np.any(np.diff(t) <= 0) for t in (imu, ref)):
        raise ValueError("Non-increasing timestamps")
    right = np.searchsorted(imu, ref).clip(1, len(imu) - 1)
    idx = right - (ref - imu[right - 1] <= imu[right] - ref)
    if np.max(np.abs(imu[idx] - ref)) > 1000:
        raise ValueError("Timestamp mismatch exceeds 1 microsecond")
    if np.any(np.diff(idx) != 1):
        raise ValueError("Repeated or skipped IMU index")
    gaps = np.diff(imu[idx])
    if np.any((gaps < 4_500_000) | (gaps > 5_500_000)):
        raise ValueError("Unexpected sample interval for 200 Hz IMU")
    return idx


def residuals(data):
    dt = data["dt"][1:, None]
    def midpoint(x):
        return (x[:-1] + x[1:]) / 2

    velocity = np.diff(data["position"], axis=0) / dt
    q = data["quaternion"]
    # Body-frame rotation vector from conjugate(q[k]) * q[k+1], wxyz.
    w, v = q[:, :1], q[:, 1:]
    xyz = w[:-1] * v[1:] - w[1:] * v[:-1] - np.cross(v[:-1], v[1:])
    scalar = (q[:-1] * q[1:]).sum(axis=1, keepdims=True)
    xyz = np.where(scalar < 0, -xyz, xyz)
    length = np.linalg.norm(xyz, axis=1, keepdims=True)
    angle = 2 * np.arctan2(length, np.abs(scalar))
    omega = xyz * angle / np.maximum(length, 1e-15) / dt
    return (velocity - midpoint(data["velocity"]),
            omega - midpoint(data["gyroscope"] - data["gyro_bias"]))


def plot(path, name, data, dv, dw):
    from matplotlib.figure import Figure

    path.mkdir(parents=True)
    fig = Figure(figsize=(15, 13), layout="constrained")
    fig.suptitle(f"EuRoC   /   {name}     |     IMU and reference alignment", fontsize=16)
    t = (data["timestamp_ns"] - data["timestamp_ns"][0]) * 1e-9
    ax = fig.add_subplot(4, 3, 1, projection="3d")
    p = data["position"]
    ax.plot(*p.T, lw=0.8)
    ax.scatter(*p[[0, -1]].T, c=["green", "red"])
    ax.set(title="Trajectory [m]", xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_box_aspect(np.maximum(np.ptp(p, axis=0), 0.1))
    traces = [
        ("Position [m]", p), ("Velocity [m/s]", data["velocity"]),
        ("Orientation [wxyz]", data["quaternion"]),
        ("Gyroscope [rad/s]", data["gyroscope"]),
        ("Accelerometer [m/s^2]", data["accelerometer"]),
        ("Gyro bias [rad/s]", data["gyro_bias"]),
        ("Accel bias [m/s^2]", data["accel_bias"]),
        ("Velocity residual [m/s]", dv), ("Angular rate residual [rad/s]", dw),
        ("IMU minus reference [ns]", data["timestamp_ns"] - data["reference_timestamp_ns"]),
    ]
    for i, (title, y) in enumerate(traces, 2):
        ax = fig.add_subplot(4, 3, i)
        if y.ndim == 1:
            offsets, counts = np.unique(y, return_counts=True)
            ax.bar(offsets, counts, width=90)
            ax.set(xlabel="Offset [ns]", ylabel="Samples")
        else:
            ax.plot(t[-len(y):], y, lw=0.6)
            ax.legend(list("wxyz" if y.shape[1] == 4 else "xyz"), ncol=4, fontsize=8)
            ax.set_xlabel("Time [s]")
        ax.set_title(title)
        ax.grid(alpha=0.2)
    ax = fig.add_subplot(4, 3, 12)
    ax.hist(np.diff(data["timestamp_ns"]) - 5_000_000, bins=20)
    ax.set(title="IMU interval deviation", xlabel="dt minus 5 ms [ns]", ylabel="Samples")
    fig.savefig(path / "overview.png", dpi=120)


def prepare(folder, output):
    name = folder.parent.name
    imu_ns, imu = read_csv(folder / "imu0/data.csv", 6)
    ref_ns, ref = read_csv(folder / "state_groundtruth_estimate0/data.csv", 16)
    idx = match(imu_ns, ref_ns)
    ts = imu_ns[idx]
    data = dict(timestamp_ns=ts, reference_timestamp_ns=ref_ns,
                dt=np.diff(ts, prepend=ts[0]) * 1e-9,
                gyroscope=imu[idx, :3], accelerometer=imu[idx, 3:],
                position=ref[:, :3], quaternion=ref[:, 3:7], velocity=ref[:, 7:10],
                gyro_bias=ref[:, 10:13], accel_bias=ref[:, 13:16])
    norms = np.linalg.norm(data["quaternion"], axis=1, keepdims=True)
    norm_error = np.max(abs(norms - 1))
    if norm_error > 1e-3:
        raise ValueError(f"{name}: invalid quaternion norm")
    data["quaternion"] = data["quaternion"] / norms
    dv, dw = residuals(data)
    plot(output / "plots" / name, name, data, dv, dw)
    stats = dict(frames=len(ts), imu_frames=len(imu_ns), first_imu_index=int(idx[0]),
                 max_offset_ns=int(abs(ts - ref_ns).max()),
                 min_dt_ns=int(np.diff(ts).min()), max_dt_ns=int(np.diff(ts).max()),
                 max_raw_quaternion_norm_error=float(norm_error),
                 velocity_rmse_m_s=float(np.sqrt(np.mean(dv**2))),
                 angular_rate_rmse_rad_s=float(np.sqrt(np.mean(dw**2))))
    tensors = {k: torch.from_numpy(v.copy() if k.endswith("_ns") or k == "dt"
                                   else v.astype(np.float32)) for k, v in data.items()}
    calibration = {sensor: yaml.safe_load((folder / sensor / "sensor.yaml").read_text())
                   for sensor in ("imu0", "state_groundtruth_estimate0")}
    return dict(sequence=name, calibration=calibration, **tensors), stats


def convert(root, dest):
    raw = root / "raw"
    with (raw / "sequence_splits.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    splits = {"train": [], "validation": [], "test": []}
    names = [row["sequence"] for row in rows]
    available = {p.parent.name for p in raw.glob("*/mav0")}
    if len(set(names)) != len(names) or set(names) != available:
        raise ValueError("Duplicate or missing sequences in split manifest")
    for row in rows:
        splits[row["split"]].append(row["sequence"])
    if not all(splits.values()):
        raise ValueError("Empty split")
    meta = dict(time="IMU nanoseconds; dt in seconds since previous sample, dt[0]=0",
                quaternion="normalized wxyz, sensor to reference", units="SI", tolerance_ns=1000,
                residuals="Per-component RMS: reference derivatives minus midpoint velocity or debiased gyro",
                sequences={})
    for split, sequences in splits.items():
        key = "val" if split == "validation" else split
        items = []
        for name in sequences:
            item, stats = prepare(raw / name / "mav0", dest)
            items.append(item)
            meta["sequences"][name] = dict(split=key, **stats)
            print(key, name, stats["frames"], "frames", stats["max_offset_ns"], "ns", flush=True)
        path = dest / f"{key}.pt"
        torch.save(items, path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        for orig, copy in zip(items, loaded, strict=True):
            for k, value in orig.items():
                if not (torch.equal(value, copy[k]) if torch.is_tensor(value) else value == copy[k]):
                    raise ValueError(f"Round-trip failed: {path} {k}")
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="EuRoC folder containing raw/")
    parser.add_argument("--output", type=Path, help="New folder (default: ROOT/pytorch)")
    args = parser.parse_args()
    output = args.output or args.root / "pytorch"
    if output.exists():
        parser.error(f"{output} exists; specify a new --output")
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "pytorch"
        dest.mkdir()
        convert(args.root, dest)
        dest.rename(output)
    print(f"Saved to {output}")
