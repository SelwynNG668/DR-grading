"""Evaluate a checkpoint against a labeled CSV manifest."""

from __future__ import annotations

import argparse
import json

from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .data import FundusDataset, build_transform
from .engine import run_epoch
from .runtime import resolve_device


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--csv", required=True, help="Evaluation CSV manifest.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint(args.checkpoint, device)
    dataset = FundusDataset(
        args.data_root,
        args.csv,
        build_transform(config.image_size, training=False),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    result = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
