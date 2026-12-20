"""Train canonical folds with optional Soft-KD distillation and EMA selection."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from src.config import load_config
from src.training.loop import train_all


def train_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--fold", type=int, nargs="+")
    for name in (
        "epochs",
        "batch-size",
        "workers",
        "accumulation",
        "max-train-images",
        "max-val-images",
    ):
        parser.add_argument("--" + name, type=int)
    for name in ("lr", "max-minutes"):
        parser.add_argument("--" + name, type=float)
    for name in (
        "output-dir",
        "data-root",
        "folds-path",
        "encoder",
        "decoder",
        "encoder-weights",
        "resume",
    ):
        parser.add_argument("--" + name)
    parser.add_argument("--head", choices=["sigmoid", "softmax"])
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument(
        "--wandb-mode", choices=["auto", "online", "offline", "disabled"]
    )
    parser.add_argument("--clahe", action="store_true", default=None)
    parser.add_argument("--calibrate-only", action="store_true", default=None)
    args = vars(parser.parse_args())
    path = args.pop("config")
    args["folds"] = args.pop("fold")
    cfg = load_config(path, **args)
    train_all(cfg)


if __name__ == "__main__":
    train_main()
