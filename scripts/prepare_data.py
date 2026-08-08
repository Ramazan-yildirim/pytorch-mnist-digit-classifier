"""Download the standard MNIST train and test splits through torchvision."""

from pathlib import Path

from torchvision.datasets import MNIST


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    print(f"Preparing MNIST at: {DATA_DIR}")
    train_dataset = MNIST(root=DATA_DIR, train=True, download=True)
    test_dataset = MNIST(root=DATA_DIR, train=False, download=True)
    print(f"Training images: {len(train_dataset)}")
    print(f"Test images: {len(test_dataset)}")
    print("MNIST preparation completed.")


if __name__ == "__main__":
    main()
