"""MNIST dataset helpers shared by training and evaluation."""

from pathlib import Path

from torchvision import transforms
from torchvision.datasets import MNIST


IMAGE_SIZE = 28
CLASS_NAMES = tuple(str(digit) for digit in range(10))


def load_mnist(data_dir: str | Path, train: bool, download: bool = False) -> MNIST:
    """Load a normalized MNIST split through torchvision."""
    return MNIST(
        root=Path(data_dir),
        train=train,
        download=download,
        transform=transforms.ToTensor(),
    )
