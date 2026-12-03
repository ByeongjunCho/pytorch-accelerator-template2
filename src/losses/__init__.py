from .classification import cross_entropy

LOSSES = {"cross_entropy": cross_entropy}


def create_loss(name: str, **params):
    try:
        return LOSSES[name](**params)
    except KeyError as error:
        raise ValueError(f"Unknown loss '{name}'. Available: {sorted(LOSSES)}") from error


__all__ = ["LOSSES", "create_loss", "cross_entropy"]
