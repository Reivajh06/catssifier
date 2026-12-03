from copy import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only: no GUI window to freeze during training
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

from reivajh06 import model_evaluation

COLORS = {"Conv": 34, "MaxPool": 31, "Linear": 32}  # blue, red, green
TRAIN_COLOR, VALIDATION_COLOR = "#2a78d6", "#eb6834"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[2] / "resources" / "training"


def _base_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _with_transform(dataset, transform):
    """Copy the dataset wrappers so validation never changes training transforms."""
    if isinstance(dataset, Subset):
        return Subset(_with_transform(dataset.dataset, transform), dataset.indices)
    dataset = copy(dataset)
    if hasattr(dataset, "transform"):
        dataset.transform = transform
    return dataset


def split_validation(train_loader, test_loader, fraction=0.2, seed=42):
    """Reserve training images for validation, using the test image transform.

    Intended for the standard batched DataLoaders returned by prepare_dataset().
    The test images themselves are never used in this split.
    """
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    size = len(train_loader.dataset)
    validation_size = max(1, int(size * fraction))
    if validation_size >= size:
        raise ValueError("At least two training samples are needed for a validation split")

    training, validation = random_split(
        train_loader.dataset, [size - validation_size, validation_size],
        generator=torch.Generator().manual_seed(seed),
    )
    validation.dataset = _with_transform(
        train_loader.dataset, getattr(_base_dataset(test_loader.dataset), "transform", None)
    )
    loader_kwargs = dict(
        batch_size=train_loader.batch_size, collate_fn=train_loader.collate_fn,
        num_workers=train_loader.num_workers, pin_memory=train_loader.pin_memory,
    )
    return (
        DataLoader(training, shuffle=True, **loader_kwargs),
        DataLoader(validation, shuffle=False, **loader_kwargs),
    )


def _collect_batch(metrics, outputs, labels, criterion, collect_predictions=False):
    size = labels.size(0)
    loss = criterion(outputs, labels).item()
    metrics["loss_sum"] += loss * (1 if getattr(criterion, "reduction", "mean") == "sum" else size)
    metrics["total"] += size
    predicted = outputs.argmax(dim=1)
    metrics["correct"] += (predicted == labels).sum().item()
    if collect_predictions:
        metrics["targets"].extend(labels.cpu().tolist())
        metrics["predictions"].extend(predicted.cpu().tolist())


def _new_metrics():
    return {"loss_sum": 0.0, "total": 0, "correct": 0, "targets": [], "predictions": []}


def evaluate_validation(model, loader, criterion):
    """Measure a fixed model, then restore its previous training/evaluation mode."""
    metrics = _new_metrics()
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                _collect_batch(metrics, model(images), labels, criterion)
    finally:
        model.train(was_training)
    if metrics["total"] == 0:
        raise ValueError("The validation loader contains no samples")
    return metrics["loss_sum"] / metrics["total"], 100 * metrics["correct"] / metrics["total"]


def plot_curves(history, output_dir):
    """Save complete epoch histories once training has finished."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for metric, ylabel in (("loss", "Loss per image"), ("accuracy", "Accuracy (%)")):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, [row[f"train_{metric}"] for row in history], label="Training (augmented)", color=TRAIN_COLOR)
        ax.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation", color=VALIDATION_COLOR)
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"Training and validation {metric}")
        if metric == "accuracy":
            ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(output_dir / f"{metric}_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(targets, predictions, class_names, save_path):
    """Use original class IDs, including predictions outside the cat-only subset."""
    class_ids = sorted(set(targets) | set(predictions))
    positions = {class_id: i for i, class_id in enumerate(class_ids)}
    counts = np.zeros((len(class_ids), len(class_ids)), dtype=int)
    for target, prediction in zip(targets, predictions):
        counts[positions[target], positions[prediction]] += 1
    totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    names = [str(class_names[class_id]) if class_names is not None else str(class_id) for class_id in class_ids]

    side = max(8, 0.65 * len(class_ids))
    fig, ax = plt.subplots(figsize=(side, side))
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    ticks = range(len(class_ids))
    ax.set_xticks(ticks, names, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(ticks, [f"{name} (n={total})" for name, total in zip(names, totals[:, 0])], fontsize=9)
    for row, column in np.ndindex(counts.shape):
        # Zero-support rows can occur when a dog class is predicted for a cat.
        label = f"{percentages[row, column]:.0f}%\n({counts[row, column]})" if totals[row, 0] else "—"
        ax.text(column, row, label, ha="center", va="center", fontsize=7,
                color="white" if percentages[row, column] > 50 else "black")
    ax.set(xlabel="Predicted breed", ylabel="Actual breed",
           title="Final test confusion matrix\nRow percentages; counts in parentheses")
    fig.colorbar(heatmap, ax=ax, label="Percentage of actual breed", fraction=0.046, pad=0.04)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"class_ids": class_ids, "class_names": names, "counts": counts.tolist()}


def train_and_plot(model, train_loader, test_loader, epochs=10, output_dir=DEFAULT_REPORT_DIR,
                   validation_loader=None, validation_fraction=0.2, seed=42, class_names=None, **train_kwargs):
    """Train once, validate each epoch, then test once and save a static report.

    Returns the history and final test metrics also written to metrics.json.
    When no validation loader is supplied, reserve 20% of the training dataset.
    """
    if validation_loader is None:
        train_loader, validation_loader = split_validation(train_loader, test_loader, validation_fraction, seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    criterion = train_kwargs.get("criterion_type", torch.nn.CrossEntropyLoss)()
    history = []

    def record_epoch(metrics):
        val_loss, val_accuracy = evaluate_validation(model, validation_loader, criterion)
        history.append({**metrics, "val_loss": val_loss, "val_accuracy": val_accuracy})
        print(f'[VALIDATION]: Loss: {val_loss}, Accuracy: {val_accuracy}%')

    model_evaluation.train(model, train_loader, epochs=epochs, on_epoch_end=record_epoch, **train_kwargs)
    test_metrics = _new_metrics()

    def record_test_batch(outputs, labels):
        _collect_batch(test_metrics, outputs, labels, criterion, collect_predictions=True)

    test_accuracy = model_evaluation.test(model, test_loader, on_batch_end=record_test_batch)
    if class_names is None:
        class_names = getattr(_base_dataset(test_loader.dataset), "classes", None)
    plot_curves(history, output_dir)
    confusion = plot_confusion_matrix(
        test_metrics["targets"], test_metrics["predictions"], class_names, output_dir / "confusion_matrix.png"
    )
    report = {
        "history": history,
        "test": {"loss": test_metrics["loss_sum"] / test_metrics["total"], "accuracy": test_accuracy,
                 "sample_count": test_metrics["total"], "confusion_matrix": confusion},
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PLOT]: Saved curves, confusion matrix and metrics to {output_dir.resolve()}")
    return report


def visualize(model, input_shape=(3, 128, 128), max_height=16):
    x = torch.zeros(1, *input_shape, device=next(model.parameters()).device)
    largest = max(input_shape[1:])
    slabs = []  # (name, shape, color, height)

    with torch.no_grad():
        for layer in model._net:
            x = layer(x)
            name = type(layer).__name__
            color = next((c for key, c in COLORS.items() if name.startswith(key)), None)

            if color is None:  # ReLU, Flatten: no slab of their own
                continue

            shape = x.shape[1:]
            # slab height follows the spatial size; linear layers get a short slab
            height = max(1, round(max_height * shape[-1] / largest)) if len(shape) > 1 else 1
            slabs.append((name, shape, color, height))

    tallest = max(height for *_, height in slabs)

    for row in range(tallest):
        line = ""
        for _, _, color, height in slabs:
            top = (tallest - height) // 2  # center each slab vertically
            filled = top <= row < top + height
            line += f"\033[{color}m██\033[0m  " if filled else "    "
        print(line)

    print("".join(f"{i:<4}" for i in range(1, len(slabs) + 1)))
    print()

    for i, (name, shape, color, _) in enumerate(slabs, 1):
        print(f"\033[{color}m██\033[0m {i:>2}  {name:<10} {' x '.join(map(str, shape))}")
