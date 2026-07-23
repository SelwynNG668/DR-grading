"""Model construction for five-class DR grading."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet50_Weights,
    resnet18,
    resnet50,
)

SUPPORTED_ARCHITECTURES = ("resnet18", "resnet50")


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "resnet18"
    num_classes: int = 5
    image_size: int = 224

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def create_model(config: ModelConfig, *, imagenet_weights: bool = False) -> nn.Module:
    """Build a ResNet classifier with a five-class output layer."""

    if config.architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture: {config.architecture}")
    if config.num_classes != 5:
        raise ValueError("This project supports exactly five DR classes.")

    if config.architecture == "resnet18":
        weights = ResNet18_Weights.DEFAULT if imagenet_weights else None
        model = resnet18(weights=weights)
    else:
        weights = ResNet50_Weights.DEFAULT if imagenet_weights else None
        model = resnet50(weights=weights)

    model.fc = nn.Linear(model.fc.in_features, config.num_classes)
    return model


def final_convolution(model: nn.Module) -> nn.Module:
    """Return the final convolutional layer used by Grad-CAM."""

    if not hasattr(model, "layer4"):
        raise TypeError("Grad-CAM currently supports torchvision ResNet models.")
    block = model.layer4[-1]
    return block.conv3 if hasattr(block, "conv3") else block.conv2
