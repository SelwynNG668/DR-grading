"""Checkpoint serialization and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from . import CLASS_NAMES, __version__
from .model import ModelConfig, create_model

CHECKPOINT_FORMAT = 1


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    config: ModelConfig,
    epoch: int,
    metrics: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT,
        "package_version": __version__,
        "model_config": config.to_dict(),
        "class_names": list(CLASS_NAMES),
        "epoch": epoch,
        "metrics": metrics,
        "model_state": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[nn.Module, ModelConfig, dict[str, Any]]:
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    required = {"format_version", "model_config", "class_names", "model_state"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("Unsupported checkpoint format.")
    if payload["format_version"] != CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint version: {payload['format_version']}")
    if tuple(payload["class_names"]) != CLASS_NAMES:
        raise ValueError("Checkpoint class names do not match this package.")

    config = ModelConfig(**payload["model_config"])
    model = create_model(config, imagenet_weights=False)
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    return model, config, payload
