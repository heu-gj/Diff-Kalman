import random
from pathlib import Path

import torch


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name):
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    if str(name).isdigit():
        name = f"cuda:{name}"
    device = torch.device(name)
    if device.type == "cpu":
        # Tiny, recurrent matrix operations are expensive with many CPU threads.
        torch.set_num_threads(1)
    return device


def new_run(cfg, label):
    root = Path(cfg["output_dir"]) / cfg["name"]
    index = 1
    while True:
        path = root / (label if index == 1 else f"{label}{index}")
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            index += 1


def save_checkpoint(path, checkpoint):
    temp = path.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(path)


def move_batch(batch, device, smoke):
    data = {}
    for key in ("observations", "targets", "initial_state", "controls", "mask", "dt"):
        if key in batch:
            value = batch[key]
            if smoke and key != "initial_state":
                value = value[:, :8]
            data[key] = value.to(device)
    return data.pop("targets"), data
