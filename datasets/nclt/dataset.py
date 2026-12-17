from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .system import wrap_to_pi


class NCLTDataset(Dataset):
    """Adapter for FilterNet's preprocessed NCLT wheel/GPS fusion files.

    Training trajectories can be split into fixed windows. Validation and test
    should use ``window_size=None`` so each date is filtered continuously.
    """

    def __init__(
        self,
        data_path: str,
        mode: str,
        window_size: Optional[int] = None,
        stride: Optional[int] = None,
        max_sequences: Optional[int] = None,
        max_steps: Optional[int] = None,
    ) -> None:
        super().__init__()
        if mode not in {"train", "val", "test"}:
            raise ValueError("mode must be train, val, or test")

        path = Path(data_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"NCLT data file not found: {path}")

        raw_sequences = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw_sequences, list) or not raw_sequences:
            raise ValueError(f"Expected a non-empty list in {path}")
        if max_sequences is not None:
            raw_sequences = raw_sequences[:max_sequences]

        self.mode = mode
        self.window_size = window_size
        self.stride = stride or window_size
        self.max_steps = max_steps
        self.sequences = [self._prepare_sequence(item) for item in raw_sequences]
        self.index: List[Tuple[int, int, int]] = []

        for sequence_id, sequence in enumerate(self.sequences):
            length = sequence["wheel"].shape[-1]
            if window_size is None:
                self.index.append((sequence_id, 0, length))
                continue
            if window_size <= 0 or self.stride is None or self.stride <= 0:
                raise ValueError("window_size and stride must be positive")
            if length < window_size:
                continue
            starts = list(range(0, length - window_size + 1, self.stride))
            tail_start = length - window_size
            if starts[-1] != tail_start:
                starts.append(tail_start)
            for start in starts:
                self.index.append((sequence_id, start, start + window_size))

        if not self.index:
            raise ValueError("No NCLT samples were produced with the requested window")

    @staticmethod
    def _prepare_sequence(item: Dict) -> Dict:
        required = {
            "filtered_gps",
            "wheel",
            "ground_truth",
            "theta_gt",
            "initial_state",
            "data_date",
        }
        missing = required.difference(item)
        if missing:
            raise KeyError(f"NCLT sample is missing fields: {sorted(missing)}")

        gps = torch.as_tensor(item["filtered_gps"], dtype=torch.float32).T.contiguous()
        wheel = torch.as_tensor(item["wheel"], dtype=torch.float32).T.contiguous()
        position = torch.as_tensor(item["ground_truth"], dtype=torch.float32)
        theta = torch.as_tensor(item["theta_gt"], dtype=torch.float32)
        initial_state = torch.as_tensor(item["initial_state"], dtype=torch.float32)

        length = position.shape[0]
        if gps.shape[-1] != length or wheel.shape[-1] != length or theta.shape[0] != length:
            raise ValueError(f"Inconsistent sequence lengths for {item['data_date']}")

        previous_position = torch.cat([initial_state[:2].unsqueeze(0), position[:-1]], dim=0)
        velocity = position - previous_position
        previous_theta = torch.cat([initial_state[4:5].reshape(1, 1), theta[:-1]], dim=0)
        omega = wrap_to_pi(theta - previous_theta)
        target_state = torch.cat([position, velocity, theta, omega], dim=1).T.contiguous()

        return {
            "wheel": wheel,
            "gps": gps,
            "target": target_state,
            "initial_state": initial_state,
            "data_date": str(item["data_date"]),
        }

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> Dict:
        sequence_id, start, end = self.index[index]
        sequence = self.sequences[sequence_id]
        if self.max_steps is not None:
            end = min(end, start + self.max_steps)

        if start == 0:
            initial_state = sequence["initial_state"]
        else:
            initial_state = sequence["target"][:, start - 1]

        gps = sequence["gps"][:, start:end]
        return {
            "controls": sequence["wheel"][:, start:end].T,
            "observations": gps.T,
            "mask": torch.isfinite(gps).all(dim=0),
            "targets": sequence["target"][:, start:end].T,
            "initial_state": initial_state,
        }
