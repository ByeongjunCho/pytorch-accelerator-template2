import torch


def accuracy(**params):
    """Create an accuracy metric callable; params are reserved for future variants."""
    if params:
        raise ValueError(f"accuracy does not accept parameters: {sorted(params)}")

    def compute(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return correct-example count for DDP-safe aggregation."""
        return (predictions.argmax(dim=1) == targets).sum()

    return compute
