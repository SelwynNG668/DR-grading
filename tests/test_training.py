from pathlib import Path

import pytest

from dr_grading.training import TrainingConfig


def make_config(**overrides):
    values = {
        "data_root": Path("data"),
        "train_manifest": Path("train.csv"),
        "val_manifest": Path("val.csv"),
        "output_dir": Path("runs/test"),
    }
    values.update(overrides)
    return TrainingConfig(**values)


def test_training_config_accepts_defaults():
    config = make_config()

    config.validate()

    assert config.architecture == "resnet18"
    assert config.to_dict()["data_root"] == "data"
    assert config.to_cli_dict()["arch"] == "resnet18"
    assert config.to_cli_dict()["weights"] == "imagenet"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("image_size", 16),
        ("epochs", 0),
        ("batch_size", 0),
        ("workers", -1),
        ("learning_rate", 0),
        ("weight_decay", -1),
    ],
)
def test_training_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        make_config(**{field: value}).validate()
