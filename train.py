import argparse
from pathlib import Path

import torch

from engine.trainer import Trainer
from engine.validator import run_evaluation
from utils.config import load_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train, validate or test Diff-Kalman")
    parser.add_argument("--mode", choices=("train", "val", "test"), default="train")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="Training YAML or legacy evaluation config")
    source.add_argument("--resume", type=Path, help="Resume from weights/last.pt")
    parser.add_argument("--weights", type=Path, help="Checkpoint for val or test")
    parser.add_argument("--eval-start", type=int, choices=[0, 1],
                        help="First scored frame for val/test (both process frame zero)")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    count = parser.add_mutually_exclusive_group()
    count.add_argument("--epochs", type=int, help="Total dataset passes for epoch training")
    count.add_argument("--steps", type=int, help="Total window draws for Lorenz step training")
    parser.add_argument("--no-swanlab", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Short offline pipeline check")
    args = parser.parse_args(argv)
    if args.mode == "train":
        if not args.config and not args.resume:
            parser.error("Training requires --config or --resume")
        if args.weights or args.eval_start is not None:
            parser.error("--weights and --eval-start require --mode val or --mode test")
        if any(n is not None and n < 1 for n in (args.epochs, args.steps)):
            parser.error("Training duration must be positive")
    else:
        if not args.weights:
            parser.error(f"--mode {args.mode} requires --weights")
        if args.resume or args.seed is not None or args.epochs is not None or args.steps is not None or args.no_swanlab:
            parser.error("--resume, --seed, --epochs, --steps and --no-swanlab are training options")
    return args


def main():
    args = parse_args()
    if args.mode != "train":
        run_evaluation(args.mode, args.weights, args.config, args.device, args.eval_start, args.smoke)
        return

    if args.resume:
        if args.seed is not None or args.smoke or args.resume.name != "last.pt":
            raise SystemExit("Resume from last.pt with its original seed and dataset")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = ckpt["config"]
        args.smoke = ckpt["smoke"]
        completed = ckpt["epoch"]
        del ckpt
    else:
        cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.device:
        cfg["device"] = args.device
    if args.smoke:
        cfg["swanlab"]["mode"] = "offline"
    if args.no_swanlab:
        cfg["swanlab"]["enabled"] = False
    unit = "steps" if "steps" in cfg["train"] else "epochs"
    if (args.steps and unit != "steps") or (args.epochs and unit != "epochs"):
        raise SystemExit(f"This configuration uses --{unit}")
    if args.steps or args.epochs:
        cfg["train"][unit] = args.steps or args.epochs
    elif args.smoke and not args.resume:
        cfg["train"][unit] = 1
    if args.resume and cfg["train"][unit] <= completed:
        raise SystemExit(f"Increase --{unit} beyond {completed}")
    Trainer(cfg, args.resume, args.smoke).train()


if __name__ == "__main__":
    main()
