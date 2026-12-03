from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def create_mnist_dataloaders(**config) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test MNIST dataloaders."""
    transform = transforms.ToTensor()
    root = Path(config.get("root", "data"))
    download = config.get("download", True)
    train_dataset = datasets.MNIST(root, train=True, download=download, transform=transform)
    test_dataset = datasets.MNIST(root, train=False, download=download, transform=transform)

    common = {
        "batch_size": config.get("batch_size", 128),
        "num_workers": config.get("num_workers", 4),
        "pin_memory": config.get("pin_memory", True),
        "persistent_workers": config.get("num_workers", 4) > 0,
    }
    # MNIST has a fixed test split; use it for both validation and final test in this starter example.
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(test_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
    )
