"""Train a five-class diabetic retinopathy classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

from .model import SUPPORTED_ARCHITECTURES
from .training import TrainingConfig, train_model


def build_parser() -> argparse.ArgumentParser:
    """Build the training command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Root directory containing images.")
    parser.add_argument("--train-csv", required=True, help="Training CSV manifest.")
    parser.add_argument("--val-csv", required=True, help="Validation CSV manifest.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for checkpoints and metrics.",
    )
    parser.add_argument("--arch", choices=SUPPORTED_ARCHITECTURES, default="resnet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weights",
        choices=("imagenet", "none"),
        default="imagenet",
        help="ImageNet weights require an internet connection on first use.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Translate command-line values into the public training configuration."""

    return TrainingConfig(
        data_root=Path(args.data_root),
        train_manifest=Path(args.train_csv),
        val_manifest=Path(args.val_csv),
        output_dir=Path(args.output_dir),
        architecture=args.arch,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        imagenet_weights=args.weights == "imagenet",
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train_model(config_from_args(args))


if __name__ == "__main__":
    main()
