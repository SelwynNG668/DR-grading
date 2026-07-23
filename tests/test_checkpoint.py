import torch

from dr_grading.checkpoint import load_checkpoint, save_checkpoint
from dr_grading.model import ModelConfig, create_model


def test_checkpoint_round_trip(tmp_path):
    config = ModelConfig(image_size=64)
    model = create_model(config, imagenet_weights=False)
    path = tmp_path / "model.pt"
    save_checkpoint(path, model=model, config=config, epoch=1, metrics={"accuracy": 0.5})

    loaded, loaded_config, payload = load_checkpoint(path, torch.device("cpu"))

    assert loaded_config == config
    assert payload["epoch"] == 1
    assert loaded.fc.out_features == 5
