import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class EuRoCDataset(Dataset):
    """Each step consumes a block of midpoint IMU readings and one position fix."""

    def __init__(self, cfg, split):
        data, system = cfg["data"], cfg["system"]
        self.split = split
        hz = data["hz"]
        if not isinstance(hz, int) or hz < 1 or 200 % hz:
            raise ValueError("Position frequency must divide 200 Hz")
        step = 200 // hz
        records = torch.load(Path(data["root"]) / f"{split}.pt", map_location="cpu", weights_only=True)
        self.tracks, self.index = [], []
        self.names = [item["sequence"] for item in records]
        for i, item in enumerate(records):
            name = item["sequence"]
            calib = item["calibration"]["imu0"]
            noise = [float(calib[k]) for k in ("gyroscope_noise_density", "accelerometer_noise_density",
                                                "gyroscope_random_walk", "accelerometer_random_walk")]
            if (calib["rate_hz"] != 200 or not np.allclose(noise, system["noise"], atol=0)
                    or not np.allclose(np.reshape(calib["T_BS"]["data"], (4, 4)), np.eye(4))):
                raise ValueError(f"Check IMU calibration for {name}")
            count = (len(item["dt"])-1) // step
            end = count * step + 1
            state = torch.cat([item[k][:end:step] for k in
                               ("position", "velocity", "quaternion", "gyro_bias", "accel_bias")], -1).double()
            u = torch.cat((item["gyroscope"][:end], item["accelerometer"][:end]), -1).double()
            rng = np.random.default_rng([data["observation_seed"], zlib.crc32(name.encode())])
            eps = torch.from_numpy(rng.standard_normal((count, 3)))
            track = dict(controls=((u[1:] + u[:-1])/2).reshape(count, step, 6),
                         dt=item["dt"][1:end].reshape(count, step),
                         observations=state[1:, :3] + system["sigma"]*eps, targets=state[1:])
            self.tracks.append((state, track))
            window = data["train_window"] if split == "train" else count
            if not 1 <= window <= count:
                raise ValueError(f"Invalid window for {name}")
            starts = list(range(0, count-window+1, data["stride"]))
            if starts[-1] != count-window:
                starts.append(count-window)
            self.index.extend((i, start, start+window) for start in starts)

    def training_states(self):
        if self.split != "train":
            raise ValueError("Increment statistics require the training split")
        return (state for state, _ in self.tracks)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        i, start, end = self.index[idx]
        state, track = self.tracks[i]
        return dict(initial_state=state[start], **{k: v[start:end] for k, v in track.items()})
