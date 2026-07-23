"""Dependency-light classification metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    macro_recall: float
    macro_f1: float
    quadratic_kappa: float
    per_class_recall: tuple[float, ...]

    def to_dict(self) -> dict[str, float | tuple[float, ...]]:
        return asdict(self)


def confusion_matrix(
    targets: list[int], predictions: list[int], num_classes: int = 5
) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target, prediction] += 1
    return matrix


def calculate_metrics(
    targets: list[int], predictions: list[int], num_classes: int = 5
) -> ClassificationMetrics:
    if not targets or len(targets) != len(predictions):
        raise ValueError("targets and predictions must be non-empty and have equal length.")

    matrix = confusion_matrix(targets, predictions, num_classes)
    total = int(matrix.sum())
    accuracy = float(np.trace(matrix) / total)

    recalls: list[float] = []
    f1_scores: list[float] = []
    for class_id in range(num_classes):
        true_positive = float(matrix[class_id, class_id])
        actual = float(matrix[class_id, :].sum())
        predicted = float(matrix[:, class_id].sum())
        recall = true_positive / actual if actual else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_scores.append(f1)

    row_histogram = matrix.sum(axis=1).astype(np.float64)
    column_histogram = matrix.sum(axis=0).astype(np.float64)
    expected = np.outer(row_histogram, column_histogram) / total
    indices = np.arange(num_classes, dtype=np.float64)
    weights = ((indices[:, None] - indices[None, :]) / (num_classes - 1)) ** 2
    observed_disagreement = float((weights * matrix).sum() / total)
    expected_disagreement = float((weights * expected).sum() / total)
    kappa = (
        1.0 - observed_disagreement / expected_disagreement
        if expected_disagreement > 0
        else 1.0
    )

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_recall=float(np.mean(recalls)),
        macro_f1=float(np.mean(f1_scores)),
        quadratic_kappa=kappa,
        per_class_recall=tuple(recalls),
    )
