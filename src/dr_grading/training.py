"""High-level training orchestration API."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .data import FundusDataset, build_transform
from .engine import compute_class_weights, ensure_disjoint_splits, run_epoch
from .model import SUPPORTED_ARCHITECTURES, ModelConfig, create_model
from .runtime import resolve_device, seed_everything, write_json


@dataclass(frozen=True)
class TrainingConfig:
    """All inputs required for a reproducible training run."""

    data_root: Path
    train_manifest: Path
    val_manifest: Path
    output_dir: Path
    architecture: str = "resnet18"
    image_size: int = 224
    epochs: int = 30
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    workers: int = 4
    device: str = "auto"
    seed: int = 42
    imagenet_weights: bool = True

    def validate(self) -> None:
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32.")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive.")
        if self.workers < 0:
            raise ValueError("workers cannot be negative.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative.")

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        for field in ("data_root", "train_manifest", "val_manifest", "output_dir"):
            values[field] = str(values[field])
        return values

    def to_cli_dict(self) -> dict[str, Any]:
        """Return the original CLI-shaped metadata for compatibility."""

        return {
            "data_root": str(self.data_root),
            "train_csv": str(self.train_manifest),
            "val_csv": str(self.val_manifest),
            "output_dir": str(self.output_dir),
            "arch": self.architecture,
            "image_size": self.image_size,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "workers": self.workers,
            "device": self.device,
            "seed": self.seed,
            "weights": "imagenet" if self.imagenet_weights else "none",
        }


@dataclass(frozen=True)
class TrainingSummary:
    """Key outputs returned to Python callers after training."""

    output_dir: Path
    best_macro_recall: float
    epochs_completed: int
    elapsed_seconds: float


def _build_loaders(
    config: TrainingConfig, device: torch.device
) -> tuple[FundusDataset, DataLoader, DataLoader]:
    train_dataset = FundusDataset(
        config.data_root,
        config.train_manifest,
        build_transform(config.image_size, training=True),
    )
    val_dataset = FundusDataset(
        config.data_root,
        config.val_manifest,
        build_transform(config.image_size, training=False),
    )
    ensure_disjoint_splits(train_dataset, val_dataset)

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    return train_dataset, train_loader, val_loader


def train_model(config: TrainingConfig) -> TrainingSummary:
    """Train a model and persist reproducible run artifacts."""

    config.validate()
    seed_everything(config.seed)
    device = resolve_device(config.device)
    output_dir = config.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config = ModelConfig(
        architecture=config.architecture,
        image_size=config.image_size,
    )
    train_dataset, train_loader, val_loader = _build_loaders(config, device)
    model = create_model(
        model_config, imagenet_weights=config.imagenet_weights
    ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=compute_class_weights(train_dataset, device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.2,
        patience=3,
    )

    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    started = time.time()
    print(
        f"device={device} train={len(train_dataset)} val={len(val_loader.dataset)} "
        f"classes=5 architecture={config.architecture}"
    )

    for epoch in range(1, config.epochs + 1):
        train_result = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )
        val_result = run_epoch(model, val_loader, criterion, device)
        score = val_result.metrics.macro_recall
        scheduler.step(score)

        record = {
            "epoch": epoch,
            "train_loss": train_result.loss,
            "val_loss": val_result.loss,
            "train": train_result.metrics.to_dict(),
            "validation": val_result.metrics.to_dict(),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        write_json(output_dir / "history.json", {"epochs": history})
        print(
            f"epoch={epoch:03d} train_loss={train_result.loss:.4f} "
            f"val_loss={val_result.loss:.4f} "
            f"val_acc={val_result.metrics.accuracy:.4f} "
            f"val_macro_recall={score:.4f} "
            f"val_kappa={val_result.metrics.quadratic_kappa:.4f}"
        )

        save_checkpoint(
            output_dir / "last.pt",
            model=model,
            config=model_config,
            epoch=epoch,
            metrics=record,
            optimizer=optimizer,
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                config=model_config,
                epoch=epoch,
                metrics=record,
            )

    elapsed_seconds = time.time() - started
    write_json(
        output_dir / "run.json",
        {
            "arguments": config.to_cli_dict(),
            "device": str(device),
            "config": config.to_dict(),
            "resolved_device": str(device),
            "best_macro_recall": best_score,
            "elapsed_seconds": elapsed_seconds,
        },
    )
    print(f"completed best_macro_recall={best_score:.4f} output={output_dir}")
    return TrainingSummary(
        output_dir=output_dir,
        best_macro_recall=best_score,
        epochs_completed=config.epochs,
        elapsed_seconds=elapsed_seconds,
    )
