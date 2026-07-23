#!/usr/bin/env python3
"""Generate a tiny synthetic dataset for pipeline testing only."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


def create_image(path: Path, class_id: int, index: int, size: int) -> None:
    random.seed(class_id * 1000 + index)
    image = Image.new("RGB", (size, size), (20 + class_id * 8, 8, 8))
    draw = ImageDraw.Draw(image)
    center = size // 2
    radius = int(size * (0.36 + class_id * 0.015))
    draw.ellipse(
        (center - radius, center - radius, center + radius, center + radius),
        fill=(85 + class_id * 15, 30 + class_id * 8, 20),
    )
    for _ in range(class_id + 1):
        x = random.randint(center - radius // 2, center + radius // 2)
        y = random.randint(center - radius // 2, center + radius // 2)
        r = max(2, size // 35)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(240, 210, 80))
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/demo")
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, str | int]] = []
    val_rows: list[dict[str, str | int]] = []
    for class_id in range(5):
        for index in range(4):
            filename = f"class_{class_id}_{index}.png"
            create_image(images / filename, class_id, index, args.size)
            row = {"image": f"images/{filename}", "label": class_id}
            (train_rows if index < 3 else val_rows).append(row)

    for split, selected in (("train", train_rows), ("val", val_rows)):
        with (output / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("image", "label"))
            writer.writeheader()
            writer.writerows(selected)
    print(f"created synthetic smoke-test data at {output}")


if __name__ == "__main__":
    main()
