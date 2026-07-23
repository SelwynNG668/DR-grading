"""Create a Grad-CAM overlay for one fundus image."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from .checkpoint import load_checkpoint
from .data import IMAGENET_MEAN, IMAGENET_STD, build_transform
from .model import final_convolution
from .runtime import resolve_device


class ActivationCapture:
    def __init__(self, layer: torch.nn.Module) -> None:
        self.activation: torch.Tensor | None = None
        self.gradient: torch.Tensor | None = None
        self.forward_handle = layer.register_forward_hook(self._save_activation)
        self.backward_handle = layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activation = output

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradient = grad_output[0]

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def grad_cam(
    model: torch.nn.Module, image: torch.Tensor, class_id: int | None
) -> tuple[np.ndarray, int, float]:
    capture = ActivationCapture(final_convolution(model))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        probabilities = logits.softmax(dim=1)
        selected = int(probabilities.argmax(dim=1).item()) if class_id is None else class_id
        if selected not in range(5):
            raise ValueError("class-id must be between 0 and 4.")
        logits[0, selected].backward()
        if capture.activation is None or capture.gradient is None:
            raise RuntimeError("Failed to capture model activations.")
        weights = capture.gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * capture.activation).sum(dim=1, keepdim=True).relu()
        cam = functional.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )[0, 0]
        cam -= cam.min()
        cam /= cam.max().clamp_min(1e-8)
        return cam.detach().cpu().numpy(), selected, float(probabilities[0, selected].item())
    finally:
        capture.close()


def overlay(image_tensor: torch.Tensor, heatmap: np.ndarray) -> Image.Image:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = (image_tensor.cpu() * std + mean).clamp(0, 1)
    rgb = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    heat = np.zeros_like(rgb)
    heat[..., 0] = (heatmap * 255).astype(np.uint8)
    heat[..., 1] = ((1.0 - np.abs(heatmap - 0.5) * 2.0) * 100).astype(np.uint8)
    blended = (0.65 * rgb + 0.35 * heat).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def build_parser() -> argparse.ArgumentParser:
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
        model, tensor.unsqueeze(0).to(device), args.class_id
    )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay(tensor, heatmap).save(output_path)
    print(f"class={class_id} probability={probability:.4f} output={output_path}")


if __name__ == "__main__":
    main()
