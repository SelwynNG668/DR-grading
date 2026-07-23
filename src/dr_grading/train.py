"""Train a five-class diabetic retinopathy classifier."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpoint import save_checkpoint
from .data import FundusDataset, build_transform
from .metrics import calculate_metrics
from .model import SUPPORTED_ARCHITECTURES, ModelConfig, create_model
from .runtime import resolve_device, seed_everything, write_json


def class_weights(dataset: FundusDataset, device: torch.device) -> torch.Tensor:
    counts = Counter(label for _, label, _ in dataset.samples)
    if set(counts) != set(range(5)):
        missing = sorted(set(range(5)) - set(counts))
        raise ValueError(f"Training manifest is missing classes: {missing}")
    total = sum(counts.values())
    weights = [total / (5 * counts[class_id]) for class_id in range(5)]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def ensure_disjoint_splits(train_dataset: FundusDataset, val_dataset: FundusDataset) -> None:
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
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, dict]:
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
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            targets.extend(labels.detach().cpu().tolist())
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    metrics = calculate_metrics(targets, predictions).to_dict()
    return total_loss / len(loader.dataset), metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Root directory containing images.")
    parser.add_argument("--train-csv", required=True, help="Training CSV manifest.")
    parser.add_argument("--val-csv", required=True, help="Validation CSV manifest.")
    parser.add_argument(
        "--output-dir", required=True, help="Directory for checkpoints and metrics."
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


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative.")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ModelConfig(architecture=args.arch, image_size=args.image_size)
    train_dataset = FundusDataset(
        args.data_root, args.train_csv, build_transform(args.image_size, training=True)
    )
    val_dataset = FundusDataset(
        args.data_root, args.val_csv, build_transform(args.image_size, training=False)
    )
    ensure_disjoint_splits(train_dataset, val_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = create_model(config, imagenet_weights=args.weights == "imagenet").to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_dataset, device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.2, patience=3
    )

    history: list[dict] = []
    best_score = float("-inf")
    started = time.time()
    print(
        f"device={device} train={len(train_dataset)} val={len(val_dataset)} "
        f"classes=5 architecture={args.arch}"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_metrics = run_epoch(model, val_loader, criterion, device, None)
        score = float(val_metrics["macro_recall"])
        scheduler.step(score)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train": train_metrics,
            "validation": val_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        write_json(output_dir / "history.json", {"epochs": history})
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_recall={score:.4f} val_kappa={val_metrics['quadratic_kappa']:.4f}"
        )

        save_checkpoint(
            output_dir / "last.pt",
            model=model,
            config=config,
            epoch=epoch,
            metrics=record,
            optimizer=optimizer,
        )
        if score > best_score:
            best_score = score
            save_checkpoint(
                output_dir / "best.pt",
                model=model,
                config=config,
                epoch=epoch,
                metrics=record,
            )

    write_json(
        output_dir / "run.json",
        {
            "arguments": vars(args),
            "device": str(device),
            "best_macro_recall": best_score,
            "elapsed_seconds": time.time() - started,
        },
    )
    print(f"completed best_macro_recall={best_score:.4f} output={output_dir}")


if __name__ == "__main__":
    main()
