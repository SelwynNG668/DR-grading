"""Predict five-class DR grades for an image or directory."""

from __future__ import annotations

import argparse

from .checkpoint import load_checkpoint
from .data import build_transform, discover_images
from .inference import predict_images, write_predictions
from .runtime import resolve_device


def build_parser() -> argparse.ArgumentParser:
    """Build the prediction command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Image file or directory.")
    parser.add_argument("--output", default="", help="Optional output CSV path.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint(args.checkpoint, device)
    predictions = predict_images(
        model,
        discover_images(args.input),
        build_transform(config.image_size, training=False),
        device,
        top_k=args.top_k,
    )

    if args.output:
        output_path = write_predictions(args.output, predictions)
        print(f"wrote {len(predictions)} rows to {output_path}")
        return

    for prediction in predictions:
        print(
            f"{prediction.image} rank={prediction.rank} "
            f"class={prediction.class_id} ({prediction.class_name}) "
            f"probability={prediction.probability:.4f}"
        )


if __name__ == "__main__":
    main()
