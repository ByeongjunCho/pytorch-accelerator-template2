import torch

from src.losses import create_loss
from src.metrics import create_metric
from src.models import create_model
from src.optim import create_optimizer


def test_registry_components_work_together() -> None:
    model = create_model("mnist_cnn")
    loss = create_loss("cross_entropy")
    metric = create_metric("accuracy")
    optimizer = create_optimizer("adamw", model.parameters(), lr=1e-3)
    logits = model(torch.randn(2, 1, 28, 28))
    targets = torch.tensor([0, 1])
    assert loss(logits, targets).item() > 0
    assert 0 <= metric(logits, targets).item() <= 2
    assert optimizer.param_groups[0]["lr"] == 1e-3
