"""Reusable prediction API for images and directories."""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import nn

from . import CLASS_NAMES


@dataclass(frozen=True)
class Prediction:
    """One ranked class prediction for one image."""

    image: Path
    rank: int
    class_id: int
    class_name: str
    probability: float

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["image"] = str(self.image)
        return values


def predict_images(
    model: nn.Module,
    image_paths: Iterable[Path],
    transform: Callable,
    device: torch.device,
    *,
    top_k: int = 3,
) -> list[Prediction]:
    """Predict ranked classes for one or more image paths."""

    if top_k not in range(1, len(CLASS_NAMES) + 1):
        raise ValueError("top_k must be between 1 and 5.")

    model.eval()
    results: list[Prediction] = []
    for image_path in image_paths:
        with Image.open(image_path) as source:
            tensor = transform(source.convert("RGB")).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = model(tensor).softmax(dim=1)[0]
        scores, class_ids = probabilities.topk(top_k)
        for rank, (class_id, score) in enumerate(
            zip(class_ids.cpu().tolist(), scores.cpu().tolist(), strict=True),
            start=1,
        ):
            results.append(
                Prediction(
                    image=image_path,
                    rank=rank,
                    class_id=class_id,
                    class_name=CLASS_NAMES[class_id],
                    probability=score,
                )
            )
    return results


def write_predictions(path: str | Path, predictions: list[Prediction]) -> Path:
    """Write structured predictions to CSV."""

    if not predictions:
        raise ValueError("Cannot write an empty prediction collection.")
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [prediction.to_dict() for prediction in predictions]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output_path
