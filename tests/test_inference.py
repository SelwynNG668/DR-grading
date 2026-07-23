from pathlib import Path

import pytest
import torch

from dr_grading.inference import Prediction, write_predictions


def test_prediction_serializes_path():
    prediction = Prediction(
        image=Path("images/example.png"),
        rank=1,
        class_id=2,
        class_name="Moderate",
        probability=0.75,
    )

    assert prediction.to_dict()["image"] == "images/example.png"


def test_write_predictions_rejects_empty_collection(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        write_predictions(tmp_path / "predictions.csv", [])


def test_write_predictions_creates_csv(tmp_path):
    prediction = Prediction(
        image=Path("images/example.png"),
        rank=1,
        class_id=0,
        class_name="No DR",
        probability=1.0,
    )

    output = write_predictions(tmp_path / "nested" / "predictions.csv", [prediction])

    assert output.is_file()
    assert "probability" in output.read_text(encoding="utf-8")


def test_prediction_top_k_validation():
    from dr_grading.inference import predict_images

    with pytest.raises(ValueError, match="between 1 and 5"):
        predict_images(
            torch.nn.Identity(),
            [],
            lambda image: image,
            torch.device("cpu"),
            top_k=0,
        )
