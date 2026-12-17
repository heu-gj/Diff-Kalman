from .euroc import EuRoCSystem
from .lorenz import LorenzSystem
from .mot17 import MOT17System
from .nclt import NCLTSystem


def build_system(config):
    if config["name"] == "euroc" and "limits" in config["system"]:
        raise ValueError("Legacy EuRoC residual model: use the current configs/euroc.yaml and retrain.")
    systems = {"mot17": MOT17System, "lorenz": LorenzSystem, "nclt": NCLTSystem, "euroc": EuRoCSystem}
    return systems[config["name"]](**config["system"])
