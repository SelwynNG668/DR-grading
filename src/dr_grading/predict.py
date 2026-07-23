"""Predict five-class DR grades for an image or directory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from . import CLASS_NAMES
from .checkpoint import load_checkpoint
from .data import build_transform, discover_images
from .runtime import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True, help="Image file or directory.")
    parser.add_argument("--output", default="", help="Optional output CSV path.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.top_k not in range(1, 6):
        raise ValueError("top-k must be between 1 and 5.")

    device = resolve_device(args.device)
    model, config, _ = load_checkpoint(args.checkpoint, device)
    model.eval()
    transform = build_transform(config.image_size, training=False)
    results: list[dict[str, str | int | float]] = []

    for image_path in discover_images(args.input):
        with Image.open(image_path) as source:
            tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = model(tensor).softmax(dim=1)[0]
        scores, class_ids = probabilities.topk(args.top_k)
        for rank, (class_id, score) in enumerate(
            zip(class_ids.cpu().tolist(), scores.cpu().tolist(), strict=True), start=1
        ):
            results.append(
                {
                    "image": str(image_path),
                    "rank": rank,
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "probability": score,
                }
            )

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"wrote {len(results)} rows to {output_path}")
    else:
        for result in results:
            print(
                f"{result['image']} rank={result['rank']} class={result['class_id']} "
                f"({result['class_name']}) probability={result['probability']:.4f}"
            )


if __name__ == "__main__":
    main()
