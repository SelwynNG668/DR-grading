"""Grad-CAM generation and visualization utilities."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from torch import nn

from .data import IMAGENET_MEAN, IMAGENET_STD
from .model import final_convolution


class ActivationCapture:
    """Capture forward activations and backward gradients from one layer."""

    def __init__(self, layer: nn.Module) -> None:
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
    model: nn.Module,
    image: torch.Tensor,
    class_id: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Calculate a normalized Grad-CAM heatmap for one image tensor."""

    capture = ActivationCapture(final_convolution(model))
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image)
        probabilities = logits.softmax(dim=1)
        selected = (
            int(probabilities.argmax(dim=1).item())
            if class_id is None
            else class_id
        )
        if selected not in range(5):
            raise ValueError("class_id must be between 0 and 4.")

        logits[0, selected].backward()
        if capture.activation is None or capture.gradient is None:
            raise RuntimeError("Failed to capture model activations.")
        weights = capture.gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * capture.activation).sum(dim=1, keepdim=True).relu()
        cam = functional.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        cam -= cam.min()
        cam /= cam.max().clamp_min(1e-8)
        return (
            cam.detach().cpu().numpy(),
            selected,
            float(probabilities[0, selected].item()),
        )
    finally:
        capture.close()


def overlay_heatmap(image_tensor: torch.Tensor, heatmap: np.ndarray) -> Image.Image:
    """Blend a Grad-CAM heatmap with its normalized input image."""

    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = (image_tensor.cpu() * std + mean).clamp(0, 1)
    rgb = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    heat = np.zeros_like(rgb)
    heat[..., 0] = (heatmap * 255).astype(np.uint8)
    heat[..., 1] = (
        (1.0 - np.abs(heatmap - 0.5) * 2.0) * 100
    ).astype(np.uint8)
    blended = (0.65 * rgb + 0.35 * heat).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)
