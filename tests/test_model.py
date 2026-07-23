import torch

from dr_grading.metrics import calculate_metrics
from dr_grading.model import ModelConfig, create_model


def test_resnet18_outputs_five_classes():
    model = create_model(ModelConfig(image_size=64), imagenet_weights=False)
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 64, 64))
    assert output.shape == (2, 5)


def test_perfect_metrics():
    metrics = calculate_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    assert metrics.accuracy == 1.0
    assert metrics.macro_recall == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.quadratic_kappa == 1.0
