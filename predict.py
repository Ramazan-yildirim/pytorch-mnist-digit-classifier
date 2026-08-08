"""Evaluate the checkpoint or classify one external digit image."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageOps
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import CLASS_NAMES, load_mnist
from model import MNISTModel


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mnist_model.pth"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate the checkpoint on the 10,000-image test split."
    )
    evaluate_parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    evaluate_parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "reports"
    )
    evaluate_parser.add_argument("--batch-size", type=int, default=256)
    evaluate_parser.add_argument(
        "--num-workers", type=int, default=min(4, os.cpu_count() or 0)
    )

    image_parser = subparsers.add_parser(
        "image", help="Classify one external JPG or PNG digit image."
    )
    image_parser.add_argument("image", type=Path)
    image_parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert black-on-white input to MNIST's white-on-black convention.",
    )

    for subparser in (evaluate_parser, image_parser):
        subparser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)

    return parser


def load_model(model_path: Path, device: torch.device) -> MNISTModel:
    model_path = model_path.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {model_path}")

    model = MNISTModel().to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def save_evaluation_plots(
    labels: list[int],
    predictions: list[int],
    wrong_examples: list[tuple[torch.Tensor, int, int]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix = confusion_matrix(labels, predictions, labels=range(10))
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", colorbar=False)
    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()
    confusion_path = output_dir / "confusion_matrix.png"
    plt.savefig(confusion_path, dpi=160)
    plt.close()

    if wrong_examples:
        columns = 4
        rows = (len(wrong_examples) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(10, 2.5 * rows))
        axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for axis, (image, label, prediction) in zip(axes, wrong_examples):
            axis.imshow(image.squeeze(0), cmap="gray")
            axis.set_title(f"actual={label}, predicted={prediction}")
            axis.axis("off")
        for axis in axes[len(wrong_examples) :]:
            axis.axis("off")
        figure.tight_layout()
        wrong_path = output_dir / "misclassified_examples.png"
        figure.savefig(wrong_path, dpi=160)
        plt.close(figure)

    print(f"Reports saved to: {output_dir}")


def evaluate_checkpoint(args: argparse.Namespace, device: torch.device) -> None:
    try:
        dataset = load_mnist(args.data_dir, train=False, download=False)
    except RuntimeError as error:
        raise RuntimeError(
            "MNIST data is missing. Run: python scripts/prepare_data.py"
        ) from error

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = load_model(args.model, device)
    correct = 0
    labels: list[int] = []
    predictions: list[int] = []
    wrong_examples: list[tuple[torch.Tensor, int, int]] = []

    with torch.inference_mode():
        for images, batch_labels in loader:
            outputs = model(images.to(device))
            batch_predictions = outputs.argmax(dim=1).cpu()
            correct += (batch_predictions == batch_labels).sum().item()
            labels.extend(batch_labels.tolist())
            predictions.extend(batch_predictions.tolist())

            for image, label, prediction in zip(
                images, batch_labels, batch_predictions
            ):
                if label.item() != prediction.item() and len(wrong_examples) < 12:
                    wrong_examples.append(
                        (image.cpu(), label.item(), prediction.item())
                    )

    accuracy = correct / len(dataset)
    print(f"Device: {device}")
    print(f"Test accuracy: {accuracy:.2%} ({correct}/{len(dataset)})")
    save_evaluation_plots(
        labels,
        predictions,
        wrong_examples,
        args.output_dir.expanduser().resolve(),
    )


def classify_image(args: argparse.Namespace, device: torch.device) -> None:
    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image was not found: {image_path}")

    image = Image.open(image_path).convert("L")
    if args.invert:
        image = ImageOps.invert(image)
    tensor = transforms.Compose(
        [transforms.Resize((28, 28), antialias=True), transforms.ToTensor()]
    )(image).unsqueeze(0)

    model = load_model(args.model, device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor.to(device)), dim=1).squeeze(0)
    values, indices = probabilities.topk(3)

    print(f"Predicted digit: {indices[0].item()}")
    print(f"Confidence: {values[0].item():.2%}")
    print("Top 3 predictions:")
    for rank, (value, index) in enumerate(zip(values, indices), start=1):
        print(f"  {rank}. {index.item()}: {value.item():.2%}")


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "evaluate":
        evaluate_checkpoint(args, device)
    else:
        classify_image(args, device)


if __name__ == "__main__":
    main()
