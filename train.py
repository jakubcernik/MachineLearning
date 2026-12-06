from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
import torch
from matplotlib import pyplot as plt
from PIL import Image, ImageEnhance, __version__ as pillow_version
from torch import nn
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ORDINAL_CLASS_ORDER = [
    "freshunripe", "unripe", "freshripe", "ripe", "overripe", "rotten"
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def image_to_tensor(image: Image.Image, size: int, training: bool) -> torch.Tensor:
    """Apply stochastic PIL augmentation, then convert pixels to normalized CHW."""
    image = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    if training:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        image = image.rotate(random.uniform(-12, 12), resample=Image.Resampling.BILINEAR)
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(random.uniform(0.8, 1.2))
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    tensor = (tensor - 0.5) / 0.5
    if training and random.random() < 0.25:
        height, width = tensor.shape[-2:]
        erase_height = random.randint(max(1, height // 12), max(1, height // 4))
        erase_width = random.randint(max(1, width // 12), max(1, width // 4))
        top = random.randint(0, height - erase_height)
        left = random.randint(0, width - erase_width)
        tensor[:, top:top + erase_height, left:left + erase_width] = 0
    return tensor


def class_directories(directory: Path) -> list[Path]:
    """Return directories containing images, sorted for stable class indices."""
    return sorted(
        path for path in directory.iterdir()
        if path.is_dir() and any(
            child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
            for child in path.iterdir()
        )
    )


def samples_in_directory(
    directory: Path, class_to_index: dict[str, int]
) -> list[tuple[Path, int, str]]:
    samples = []
    for class_directory in class_directories(directory):
        class_name = class_directory.name
        if class_name not in class_to_index:
            raise ValueError(f"Unknown class {class_name!r} in {directory}")
        samples.extend(
            (path, class_to_index[class_name], class_name)
            for path in sorted(class_directory.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return samples


def collect_samples(
    root: Path,
) -> tuple[
    list[tuple[Path, int, str]],
    list[tuple[Path, int, str]],
    list[tuple[Path, int, str]],
    list[str],
]:
    """Read real class labels and provided train/validation/test directories."""
    split_directories = {
        "train": next((path for path in root.rglob("train") if path.is_dir()), None),
        "validation": next(
            (path for path in root.rglob("valid") if path.is_dir()), None
        ) or next((path for path in root.rglob("validation") if path.is_dir()), None),
        "test": next((path for path in root.rglob("test") if path.is_dir()), None),
    }
    if split_directories["train"] is None:
        split_directories = {"train": root, "validation": None, "test": None}

    discovered_classes = {
        class_directory.name
        for directory in split_directories.values()
        if directory is not None
        for class_directory in class_directories(directory)
    }
    if len(discovered_classes) < 2:
        raise ValueError(f"Expected at least two class directories below {root}")
    class_names = sorted(discovered_classes)
    class_to_index = {name: index for index, name in enumerate(class_names)}
    train_samples = samples_in_directory(split_directories["train"], class_to_index)
    validation_samples = (
        samples_in_directory(split_directories["validation"], class_to_index)
        if split_directories["validation"] is not None
        else []
    )
    test_samples = (
        samples_in_directory(split_directories["test"], class_to_index)
        if split_directories["test"] is not None
        else []
    )
    if not train_samples:
        raise ValueError(f"No training images found below {root}")
    if not validation_samples:
        random.shuffle(train_samples)
        split_index = max(1, int(len(train_samples) * 0.8))
        validation_samples = train_samples[split_index:]
        train_samples = train_samples[:split_index]
    return train_samples, validation_samples, test_samples, class_names


class BananaDataset(Dataset[tuple[torch.Tensor, int]]):
    """Custom Dataset demonstrating explicit __len__ and __getitem__."""

    def __init__(
        self,
        samples: list[tuple[Path, int, str]],
        image_size: int = 128,
        training: bool = False,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label, _ = self.samples[index]
        with Image.open(path) as image:
            tensor = image_to_tensor(image, self.image_size, self.training)
        return tensor, label


class ResidualBlock(nn.Module):
    """Two-convolution residual block with a projected identity when needed."""

    def __init__(self, input_channels: int, output_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
        )
        self.shortcut = nn.Identity() if input_channels == output_channels and stride == 1 else nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(output_channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(inputs) + self.shortcut(inputs))


class OrdinalHead(nn.Module):
    """Cumulative-link head with monotonically increasing class thresholds."""

    def __init__(self, input_features: int, number_of_classes: int) -> None:
        super().__init__()
        self.score = nn.Linear(input_features, 1)
        self.first_threshold = nn.Parameter(torch.zeros(1))
        self.threshold_steps = nn.Parameter(torch.zeros(number_of_classes - 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        increments = nn.functional.softplus(self.threshold_steps)
        thresholds = torch.cat((
            self.first_threshold,
            self.first_threshold + torch.cumsum(increments, dim=0),
        ))
        return self.score(features) - thresholds.unsqueeze(0)


class OrdinalBCELoss(nn.Module):
    """Binary cross entropy over cumulative rank thresholds."""

    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.register_buffer(
            "thresholds", torch.arange(number_of_classes - 1), persistent=False
        )

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        targets = (labels.unsqueeze(1) > self.thresholds).to(logits.dtype)
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)


def decode_predictions(
    logits: torch.Tensor,
    ordinal: bool,
    class_names: list[str] | None = None,
) -> torch.Tensor:
    if ordinal:
        return (logits.sigmoid() > 0.5).sum(dim=1)
    if class_names is not None and set(class_names) == set(ORDINAL_CLASS_ORDER):
        rank_indices = torch.tensor(
            [class_names.index(name) for name in ORDINAL_CLASS_ORDER],
            device=logits.device,
        )
        ranked_probabilities = logits.softmax(dim=1).index_select(1, rank_indices)
        median_rank = (ranked_probabilities.cumsum(dim=1) < 0.5).sum(dim=1)
        return rank_indices[median_rank]
    return logits.argmax(dim=1)


def ordinal_class_probabilities(logits: torch.Tensor) -> torch.Tensor:
    cumulative = logits.sigmoid()
    first = 1 - cumulative[:, :1]
    middle = cumulative[:, :-1] - cumulative[:, 1:]
    last = cumulative[:, -1:]
    return torch.cat((first, middle, last), dim=1).clamp_min(0)


class ResidualCNN(nn.Module):
    """Compact residual image classifier with normalization and dropout."""

    def __init__(
        self, number_of_classes: int, dropout: float = 0.3, ordinal: bool = False
    ) -> None:
        super().__init__()
        self.ordinal = ordinal
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.stages = nn.Sequential(
            ResidualBlock(16, 16),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.ordinal_head = OrdinalHead(128, number_of_classes) if ordinal else None
        self.classifier = (
            nn.Identity() if ordinal else nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(128, number_of_classes),
            )
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.stages(self.stem(inputs)))
        if self.ordinal_head is not None:
            return self.ordinal_head(torch.flatten(features, start_dim=1))
        return self.classifier(features)


def run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    mixup_alpha: float = 0.0,
    ordinal: bool = False,
    class_names: list[str] | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad()
        if training and mixup_alpha > 0:
            mixup_lambda = float(np.random.beta(mixup_alpha, mixup_alpha))
            permutation = torch.randperm(images.size(0), device=device)
            mixed_images = mixup_lambda * images + (1 - mixup_lambda) * images[permutation]
            predictions = model(mixed_images)
            loss = (
                mixup_lambda * loss_function(predictions, labels)
                + (1 - mixup_lambda) * loss_function(predictions, labels[permutation])
            )
        else:
            predictions = model(images)
            loss = loss_function(predictions, labels)
        if training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (
            decode_predictions(predictions, ordinal, class_names) == labels
        ).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    device: torch.device,
    ordinal: bool = False,
    class_names: list[str] | None = None,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate loss, accuracy, predictions, and labels without gradients."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_predictions: list[int] = []
    all_labels: list[int] = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        predictions = model(images)
        loss = loss_function(predictions, labels)
        predicted_labels = decode_predictions(predictions, ordinal, class_names)
        total_loss += loss.item() * labels.size(0)
        correct += (predicted_labels == labels).sum().item()
        total += labels.size(0)
        all_predictions.extend(predicted_labels.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
    return (
        total_loss / total,
        correct / total,
        np.asarray(all_predictions, dtype=np.int64),
        np.asarray(all_labels, dtype=np.int64),
    )


def confusion_counts(
    predictions: np.ndarray, labels: np.ndarray, number_of_classes: int
) -> np.ndarray:
    confusion = np.zeros((number_of_classes, number_of_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    return confusion


def class_metrics(
    predictions: np.ndarray, labels: np.ndarray, number_of_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate per-class precision, recall, and F1 without sklearn."""
    confusion = confusion_counts(predictions, labels, number_of_classes)
    precision = np.divide(
        np.diag(confusion), confusion.sum(axis=0),
        out=np.zeros(number_of_classes, dtype=float),
        where=confusion.sum(axis=0) != 0,
    )
    recall = np.divide(
        np.diag(confusion), confusion.sum(axis=1),
        out=np.zeros(number_of_classes, dtype=float),
        where=confusion.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(number_of_classes, dtype=float),
        where=precision + recall != 0,
    )
    return precision, recall, f1


def ordinal_metrics(
    predictions: np.ndarray, labels: np.ndarray, class_names: list[str]
) -> tuple[float, float] | None:
    """Measure rank error when labels match the defined ripeness progression."""
    if set(class_names) != set(ORDINAL_CLASS_ORDER):
        return None
    rank_by_name = {name: rank for rank, name in enumerate(ORDINAL_CLASS_ORDER)}
    ranks = np.asarray([rank_by_name[name] for name in class_names])
    rank_errors = np.abs(ranks[predictions] - ranks[labels])
    return float(rank_errors.mean()), float((rank_errors <= 1).mean())


def save_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output: Path,
    title: str,
) -> None:
    """Save a labeled confusion matrix with true classes as rows."""
    number_of_classes = len(class_names)
    confusion = confusion_counts(predictions, labels, number_of_classes)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(number_of_classes),
        yticks=range(number_of_classes),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    threshold = confusion.max() / 2 if confusion.size else 0
    for row in range(number_of_classes):
        for column in range(number_of_classes):
            axis.text(
                column, row, str(confusion[row, column]),
                ha="center",
                color="white" if confusion[row, column] > threshold else "black",
            )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def save_metrics_csv(
    history: list[dict[str, float | int]], output: Path
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def save_learning_curves(history: list[dict[str, float | int]], output: Path) -> None:
    """Plot train/validation loss and accuracy from the reproducible epoch log."""
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for axis, metric, title in zip(axes[:2], ("loss", "accuracy"), ("Loss", "Accuracy")):
        axis.plot(epochs, [row[f"train_{metric}"] for row in history], label="Train")
        axis.plot(epochs, [row[f"validation_{metric}"] for row in history], label="Validation")
        axis.set(xlabel="Epoch", ylabel=title, title=title)
        axis.grid(alpha=0.25)
        axis.legend()
    axes[2].plot(
        epochs, [row["validation_macro_f1"] for row in history],
        label="Validation macro-F1", color="darkgreen",
    )
    axes[2].set(xlabel="Epoch", ylabel="Macro-F1", title="Validation macro-F1", ylim=(0, 1))
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


@torch.no_grad()
def save_failure_analysis(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    samples: list[tuple[Path, int, str]],
    class_names: list[str],
    device: torch.device,
    output_dir: Path,
    ordinal: bool = False,
) -> None:
    """Save per-image losses and a visual grid of the five hardest examples."""
    model.eval()
    rows: list[dict[str, str | float]] = []
    offset = 0
    for images, labels in loader:
        logits = model(images.to(device))
        if ordinal:
            threshold_indices = torch.arange(logits.size(1), device=device)
            targets = (labels.to(device).unsqueeze(1) > threshold_indices).to(logits.dtype)
            losses = nn.functional.binary_cross_entropy_with_logits(
                logits, targets, reduction="none"
            ).mean(dim=1)
        else:
            losses = nn.functional.cross_entropy(
                logits, labels.to(device), reduction="none"
            )
        probabilities = (
            ordinal_class_probabilities(logits) if ordinal else logits.softmax(dim=1)
        )
        predicted = decode_predictions(logits, ordinal, class_names).cpu().tolist()
        confidence = probabilities.max(dim=1).values.cpu().tolist()
        for batch_index, (label, prediction, score, loss) in enumerate(
            zip(labels.tolist(), predicted, confidence, losses.cpu().tolist())
        ):
            path = samples[offset + batch_index][0]
            rows.append({
                "path": str(path),
                "true_label": class_names[label],
                "predicted_label": class_names[prediction],
                "confidence": score,
                "cross_entropy": loss,
            })
        offset += len(labels)
    rows.sort(key=lambda row: float(row["cross_entropy"]), reverse=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "top_failure_cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:20])

    hardest = rows[:5]
    figure, axes = plt.subplots(1, len(hardest), figsize=(3.2 * len(hardest), 4))
    axes = np.atleast_1d(axes)
    for axis, row in zip(axes, hardest):
        with Image.open(str(row["path"])) as image:
            axis.imshow(image.convert("RGB"))
        axis.set_title(
            f"true: {row['true_label']}\npred: {row['predicted_label']}\n"
            f"loss: {float(row['cross_entropy']):.2f}",
            fontsize=9,
        )
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / "top_failure_cases.png", dpi=150)
    plt.close(figure)


def print_class_counts(
    samples: list[tuple[Path, int, str]], class_names: list[str], split: str
) -> None:
    counts = Counter(label for _, label, _ in samples)
    details = ", ".join(f"{name}={counts[index]}" for index, name in enumerate(class_names))
    print(f"{split} samples: {len(samples)} ({details})")


def overfit_sanity_check(
    model: nn.Module,
    dataset: Dataset[tuple[torch.Tensor, int]],
    device: torch.device,
    loss_function: nn.Module,
    ordinal: bool = False,
    class_names: list[str] | None = None,
    steps: int = 50,
) -> tuple[float, float]:
    """Verify gradients and label alignment on a tiny deterministic slice."""
    count = min(16, len(dataset))
    loader = DataLoader(
        torch.utils.data.Subset(dataset, range(count)), batch_size=count, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(steps):
        images, labels = next(iter(loader))
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_function(model(images), labels)
        loss.backward()
        optimizer.step()
    return run_epoch(
        model, loader, loss_function, device, None,
        ordinal=ordinal, class_names=class_names,
    )


def save_batch_preview(
    images: torch.Tensor, labels: torch.Tensor, class_names: list[str], output: Path
) -> None:
    """Save a transformed batch with the real dataset labels."""
    columns = min(4, images.size(0))
    figure, axes = plt.subplots(1, columns, figsize=(3 * columns, 3))
    axes = np.atleast_1d(axes)
    for axis, image, label in zip(axes, images[:columns], labels[:columns]):
        display_image = (image.permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1)
        axis.imshow(display_image.numpy())
        axis.set_title(f"dataset label:\n{class_names[label.item()]}", fontsize=9)
        axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120)
    plt.close(figure)


@torch.no_grad()
def save_prediction_preview(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    class_names: list[str],
    device: torch.device,
    output: Path,
    ordinal: bool = False,
) -> None:
    """Save model predictions separately from the data-pipeline preview."""
    model.eval()
    images, labels = next(iter(loader))
    predictions = decode_predictions(
        model(images.to(device)), ordinal, class_names
    ).cpu()
    columns = min(4, images.size(0))
    figure, axes = plt.subplots(1, columns, figsize=(3 * columns, 3))
    axes = np.atleast_1d(axes)
    for axis, image, label, prediction in zip(
        axes, images[:columns], labels[:columns], predictions[:columns]
    ):
        display_image = (image.permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1)
        axis.imshow(display_image.numpy())
        axis.set_title(
            f"true: {class_names[label.item()]}\n"
            f"predicted: {class_names[prediction.item()]}",
            fontsize=9,
        )
        axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--sanity-steps", type=int, default=50)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument(
        "--loss-type", choices=("cross-entropy", "ordinal"), default="cross-entropy"
    )
    parser.add_argument(
        "--selection-metric", choices=("auto", "validation-loss", "rank-mae"),
        default="auto",
    )
    parser.add_argument(
        "--class-weighting", choices=("none", "sqrt-inverse"), default="none"
    )
    parser.add_argument("--preview", type=Path, default=Path("outputs/batch_preview.png"))
    parser.add_argument(
        "--prediction-preview",
        type=Path,
        default=Path("outputs/prediction_preview.png"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.loss_type == "ordinal" and args.class_weighting != "none":
        parser.error("--class-weighting applies only to --loss-type cross-entropy")

    seed_everything(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    train_samples, validation_samples, test_samples, class_names = collect_samples(args.data)
    if args.loss_type == "ordinal":
        if set(class_names) != set(ORDINAL_CLASS_ORDER):
            raise ValueError(
                "Ordinal loss requires exactly these classes: "
                + ", ".join(ORDINAL_CLASS_ORDER)
            )
        rank_by_name = {name: rank for rank, name in enumerate(ORDINAL_CLASS_ORDER)}

        def rank_samples(
            samples: list[tuple[Path, int, str]],
        ) -> list[tuple[Path, int, str]]:
            return [(path, rank_by_name[name], name) for path, _, name in samples]

        train_samples = rank_samples(train_samples)
        validation_samples = rank_samples(validation_samples)
        test_samples = rank_samples(test_samples)
        class_names = ORDINAL_CLASS_ORDER.copy()
    if args.selection_metric == "auto":
        args.selection_metric = (
            "rank-mae"
            if set(class_names) == set(ORDINAL_CLASS_ORDER)
            else "validation-loss"
        )
        print(f"checkpoint selection metric: {args.selection_metric}")
    train_class_counts = np.bincount(
        [label for _, label, _ in train_samples], minlength=len(class_names)
    )
    class_weights = None
    if args.class_weighting == "sqrt-inverse":
        raw_weights = 1 / np.sqrt(train_class_counts)
        raw_weights /= raw_weights.mean()
        class_weights = torch.tensor(raw_weights, dtype=torch.float32, device=device)
        print("class weights:", dict(zip(class_names, raw_weights.round(3).tolist())))
    if args.loss_type == "ordinal":
        print("ordinal class order:", " -> ".join(class_names))
        training_loss_function = OrdinalBCELoss(len(class_names)).to(device)
        evaluation_loss_function = OrdinalBCELoss(len(class_names)).to(device)
    else:
        training_loss_function = nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=0.05
        )
        evaluation_loss_function = nn.CrossEntropyLoss(label_smoothing=0.05)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print_class_counts(train_samples, class_names, "train")
    print_class_counts(validation_samples, class_names, "validation")
    if test_samples:
        print_class_counts(test_samples, class_names, "test")
    train_dataset = BananaDataset(train_samples, args.image_size, training=True)
    validation_dataset = BananaDataset(validation_samples, args.image_size)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    test_loader = DataLoader(
        BananaDataset(test_samples, args.image_size),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    ) if test_samples else None
    preview_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )
    batch_images, batch_labels = next(iter(preview_loader))
    print(f"device={device}; classes={class_names}")
    print(f"batch images={tuple(batch_images.shape)}; labels={tuple(batch_labels.shape)}")
    save_batch_preview(batch_images, batch_labels, class_names, args.preview)
    print(f"saved transformed batch preview to {args.preview}")

    sanity_dataset = BananaDataset(train_samples[:16], args.image_size)
    ordinal = args.loss_type == "ordinal"
    sanity_model = ResidualCNN(len(class_names), args.dropout, ordinal=ordinal).to(device)
    sanity_loss, sanity_accuracy = overfit_sanity_check(
        sanity_model, sanity_dataset, device, training_loss_function,
        ordinal=ordinal, class_names=class_names, steps=args.sanity_steps,
    )
    print(f"overfit check: loss={sanity_loss:.4f}, accuracy={sanity_accuracy:.1%}")

    model = ResidualCNN(len(class_names), args.dropout, ordinal=ordinal).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=args.weight_decay
    )
    warmup_epochs = max(0, args.warmup_epochs)

    def learning_rate_factor(epoch: int) -> float:
        if warmup_epochs and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    history: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_selection_score = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_model_path = args.output_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        current_learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = run_epoch(
            model, train_loader, training_loss_function, device, optimizer,
            args.mixup_alpha, ordinal, class_names,
        )
        validation_loss, validation_accuracy, validation_predictions, validation_labels = evaluate(
            model, validation_loader, evaluation_loss_function, device,
            ordinal, class_names,
        )
        _, _, epoch_f1 = class_metrics(
            validation_predictions, validation_labels, len(class_names)
        )
        validation_macro_f1 = float(epoch_f1.mean())
        validation_rank_metrics = ordinal_metrics(
            validation_predictions, validation_labels, class_names
        )
        history.append({
            "epoch": epoch,
            "learning_rate": current_learning_rate,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "validation_macro_f1": validation_macro_f1,
            "validation_rank_mae": (
                validation_rank_metrics[0] if validation_rank_metrics else ""
            ),
            "validation_within_one_accuracy": (
                validation_rank_metrics[1] if validation_rank_metrics else ""
            ),
            "epoch_seconds": time.perf_counter() - epoch_started,
        })
        rank_log = (
            f"rank_mae={validation_rank_metrics[0]:.3f}; "
            f"within_one={validation_rank_metrics[1]:.1%}; "
            if validation_rank_metrics else ""
        )
        print(
            f"epoch {epoch:02d}: train loss={train_loss:.4f} acc={train_accuracy:.1%}; "
            f"validation loss={validation_loss:.4f} acc={validation_accuracy:.1%}; "
            f"macro_f1={validation_macro_f1:.1%}; "
            f"{rank_log}"
            f"lr={current_learning_rate:.2e}; "
            f"seconds={history[-1]['epoch_seconds']:.1f}"
        )
        if args.selection_metric == "rank-mae":
            if validation_rank_metrics is None:
                raise ValueError("rank-mae selection requires the known ripeness class order")
            selection_score = validation_rank_metrics[0]
        else:
            selection_score = validation_loss
        if selection_score < best_selection_score:
            best_selection_score = selection_score
            best_epoch = epoch
            epochs_without_improvement = 0
            best_validation_loss = validation_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
                "model_name": "ResidualCNN",
                "loss_type": args.loss_type,
                "class_order": class_names,
                "epoch": epoch,
                "validation_loss": validation_loss,
                "selection_metric": args.selection_metric,
                "selection_score": selection_score,
            }, best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"early stopping after epoch {epoch}")
                break
        scheduler.step()
    save_metrics_csv(history, args.output_dir / "metrics.csv")
    save_learning_curves(history, args.output_dir / "learning_curves.png")
    run_config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "model": "ResidualCNN",
        "optimizer": "AdamW",
        "scheduler": "linear warmup + cosine decay",
        "loss": (
            "cumulative ordinal binary cross entropy"
            if ordinal
            else "sqrt-inverse-frequency weighted cross entropy with label smoothing"
            if class_weights is not None
            else "cross entropy with label smoothing"
        ),
        "loss_type": args.loss_type,
        "selection_metric": args.selection_metric,
        "ordinal_class_order": class_names if ordinal else None,
        "class_weighting": args.class_weighting,
        "class_weights": (
            dict(zip(class_names, class_weights.cpu().tolist()))
            if class_weights is not None else None
        ),
        "device": str(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "pillow_version": pillow_version,
        "python_version": platform.python_version(),
        "class_names": class_names,
        "train_class_counts": dict(Counter(name for _, _, name in train_samples)),
    }
    with (args.output_dir / "run_config.json").open("w") as file:
        json.dump(run_config, file, indent=2)
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"best checkpoint: epoch {best_epoch}, "
        f"{args.selection_metric}={best_selection_score:.4f}, "
        f"validation loss={best_validation_loss:.4f}"
    )
    validation_loss, validation_accuracy, validation_predictions, validation_labels = evaluate(
        model, validation_loader, evaluation_loss_function, device,
        ordinal, class_names,
    )
    precision, recall, f1 = class_metrics(
        validation_predictions, validation_labels, len(class_names)
    )
    validation_rank_metrics = ordinal_metrics(
        validation_predictions, validation_labels, class_names
    )
    for index, name in enumerate(class_names):
        print(
            f"validation {name}: precision={precision[index]:.1%}, "
            f"recall={recall[index]:.1%}, f1={f1[index]:.1%}"
        )
    save_confusion_matrix(
        validation_predictions, validation_labels, class_names,
        args.output_dir / "validation_confusion_matrix.png",
        "Validation confusion matrix",
    )
    save_failure_analysis(
        model, validation_loader, validation_samples, class_names, device,
        args.output_dir, ordinal,
    )
    test_loss = None
    test_accuracy = None
    test_macro_f1 = None
    test_rank_metrics = None
    if test_loader is not None:
        test_loss, test_accuracy, test_predictions, test_labels = evaluate(
            model, test_loader, evaluation_loss_function, device,
            ordinal, class_names,
        )
        _, _, test_f1 = class_metrics(test_predictions, test_labels, len(class_names))
        test_macro_f1 = float(test_f1.mean())
        test_rank_metrics = ordinal_metrics(test_predictions, test_labels, class_names)
        print(
            f"test loss={test_loss:.4f} acc={test_accuracy:.1%} "
            f"macro_f1={test_macro_f1:.1%}"
        )
        save_confusion_matrix(
            test_predictions, test_labels, class_names,
            args.output_dir / "test_confusion_matrix.png",
            "Test confusion matrix",
        )
    summary = {
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_selection_score": best_selection_score,
        "best_validation_loss": best_validation_loss,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": float(f1.mean()),
        "validation_rank_mae": (
            validation_rank_metrics[0] if validation_rank_metrics else None
        ),
        "validation_within_one_accuracy": (
            validation_rank_metrics[1] if validation_rank_metrics else None
        ),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_rank_mae": test_rank_metrics[0] if test_rank_metrics else None,
        "test_within_one_accuracy": test_rank_metrics[1] if test_rank_metrics else None,
        "class_names": class_names,
        "validation_class_metrics": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, name in enumerate(class_names)
        },
    }
    with (args.output_dir / "run_summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    save_prediction_preview(
        model, validation_loader, class_names, device, args.prediction_preview, ordinal
    )
    print(f"saved model prediction preview to {args.prediction_preview}")
    print(f"saved learning curves and top-loss validation cases to {args.output_dir}")


if __name__ == "__main__":
    main()
