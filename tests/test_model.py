import torch

from src.models import MNISTClassifier


def test_mnist_classifier_output_shape() -> None:
    model = MNISTClassifier()
    output = model(torch.randn(4, 1, 28, 28))
    assert output.shape == (4, 10)
