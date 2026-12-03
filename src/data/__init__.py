from .librispeech import create_librispeech_dataloaders
from .mnist import create_mnist_dataloaders

DATAMODULES = {"mnist": create_mnist_dataloaders, "librispeech": create_librispeech_dataloaders}


def create_dataloaders(name: str, **params):
    """Return one train loader, one or more ordered val loaders, and an optional test loader."""
    try:
        return DATAMODULES[name](**params)
    except KeyError as error:
        raise ValueError(f"Unknown data module '{name}'. Available: {sorted(DATAMODULES)}") from error


__all__ = ["DATAMODULES", "create_dataloaders", "create_mnist_dataloaders"]
