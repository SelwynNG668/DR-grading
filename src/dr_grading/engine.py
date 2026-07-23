"""Reusable training and evaluation primitives."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import FundusDataset
from .metrics import ClassificationMetrics, calculate_metrics


@dataclass(frozen=True)
class EpochResult:
    """Loss and metrics produced by one complete dataset pass."""

    loss: float
    metrics: ClassificationMetrics

    def to_dict(self) -> dict[str, Any]:
        return {"loss": self.loss, **self.metrics.to_dict()}


def compute_class_weights(dataset: FundusDataset, device: torch.device) -> torch.Tensor:
    """Return inverse-frequency weights for all five classes."""

    counts = Counter(label for _, label, _ in dataset.samples)
    if set(counts) != set(range(5)):
        missing = sorted(set(range(5)) - set(counts))
        raise ValueError(f"Training manifest is missing classes: {missing}")
    total = sum(counts.values())
    weights = [total / (5 * counts[class_id]) for class_id in range(5)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def ensure_disjoint_splits(
    train_dataset: FundusDataset, val_dataset: FundusDataset
) -> None:
    """Reject image-level overlap between training and validation."""

    train_images = {path for path, _, _ in train_dataset.samples}
    val_images = {path for path, _, _ in val_dataset.samples}
    overlap = train_images & val_images
    if overlap:
        example = min(overlap)
        raise ValueError(
            f"Training and validation manifests overlap ({len(overlap)} images); "
            f"example: {example.name}"
        )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochResult:
    """Run one training or evaluation epoch.

    Passing an optimizer enables training. Omitting it runs inference mode.
    """

    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets: list[int] = []
    predictions: list[int] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels, _ in tqdm(loader, desc="train" if training else "validate"):
            images = images.to(device)
            labels = labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    return EpochResult(
        loss=total_loss / len(loader.dataset),
        metrics=calculate_metrics(targets, predictions),
    )
