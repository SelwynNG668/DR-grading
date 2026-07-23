"""Create a Grad-CAM overlay for one fundus image."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .checkpoint import load_checkpoint
from .data import build_transform
from .explainability import grad_cam, overlay_heatmap
from .runtime import resolve_device


def build_parser() -> argparse.ArgumentParser:
    """Build the explanation command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--class-id", type=int, default=None)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    model, config, _ = load_checkpoint(args.checkpoint, device)
    model.eval()
    transform = build_transform(config.image_size, training=False)
    with Image.open(args.image) as source:
        tensor = transform(source.convert("RGB"))
    heatmap, class_id, probability = grad_cam(
        model,
        tensor.unsqueeze(0).to(device),
        args.class_id,
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_heatmap(tensor, heatmap).save(output_path)
    print(f"class={class_id} probability={probability:.4f} output={output_path}")


if __name__ == "__main__":
    main()
