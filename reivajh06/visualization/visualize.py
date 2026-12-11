from copy import copy
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")  # file output only: no GUI window to freeze during training
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset, random_split

from reivajh06 import model_evaluation

COLORS = {"Conv": 34, "MaxPool": 31, "Linear": 32}  # blue, red, green
TRAIN_COLOR, VALIDATION_COLOR = "#2a78d6", "#eb6834"
DEFAULT_REPORT_DIR = Path(__file__).resolve().parents[2] / "resources" / "training"


def _base_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _get_class_names(loader, model=None, class_names=None):
    if class_names is not None:
        return list(class_names)
    if loader is not None:
        names = getattr(_base_dataset(loader.dataset), "classes", None)
        if names is not None:
            return list(names)
    if model is not None and hasattr(model, "get_classes"):
        names = model.get_classes()
        if names is not None:
            return list(names)
    return None


def _with_transform(dataset, transform):
    """Copy the dataset wrappers so validation never changes training transforms."""
    if isinstance(dataset, Subset):
        return Subset(_with_transform(dataset.dataset, transform), dataset.indices)
    if isinstance(dataset, ConcatDataset):
        copied = ConcatDataset([_with_transform(part, transform) for part in dataset.datasets])
        if hasattr(dataset, "classes"):
            copied.classes = dataset.classes
        return copied
    dataset = copy(dataset)
    if hasattr(dataset, "transform"):
        dataset.transform = transform
    return dataset


def split_validation(train_loader, test_loader, fraction=0.2, seed=42):
    """Reserve training images for validation, using the test image transform.

    Intended for the standard batched DataLoaders returned by prepare_*_dataset().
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


def _to_image(tensor):
    return (tensor.detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1)


def _class_name(class_names, class_id):
    return str(class_names[class_id]) if class_names is not None else str(class_id)


def _save(fig, output_dir, filename):
    save_path = Path(output_dir) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT]: Saved {save_path.resolve()}")
    return save_path


def _prefixed(title, prefix):
    return f"{prefix} - {title}" if prefix else title


def plot_curves(history, output_dir, title_prefix=None):
    """Save epoch loss and accuracy curves. Validation series are plotted when present."""
    if not history:
        raise ValueError("Training history is empty")
    epochs = [row["epoch"] for row in history]
    for metric, ylabel in (("loss", "Loss per image"), ("accuracy", "Accuracy (%)")):
        has_val = all(f"val_{metric}" in row and row[f"val_{metric}"] is not None for row in history)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, [row[f"train_{metric}"] for row in history], label="Training (augmented)", color=TRAIN_COLOR)
        if has_val:
            ax.plot(epochs, [row[f"val_{metric}"] for row in history], label="Validation", color=VALIDATION_COLOR)
            base_title = f"Training and validation {metric}"
        else:
            base_title = f"Training {metric}"
        ax.set(xlabel="Epoch", ylabel=ylabel, title=_prefixed(base_title, title_prefix))
        if metric == "accuracy":
            ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend()
        _save(fig, output_dir, f"{metric}_curves.png")


def plot_confusion_matrix(targets, predictions, class_names, save_path, title=None):
    """Label target and prediction IDs using the dataset's class mapping."""
    if not targets:
        raise ValueError("No targets provided for confusion matrix")
    class_ids = sorted(set(targets) | set(predictions))
    positions = {class_id: i for i, class_id in enumerate(class_ids)}
    counts = np.zeros((len(class_ids), len(class_ids)), dtype=int)
    for target, prediction in zip(targets, predictions):
        counts[positions[target], positions[prediction]] += 1
    totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    names = [_class_name(class_names, class_id) for class_id in class_ids]

    side = max(8, 0.65 * len(class_ids))
    fig, ax = plt.subplots(figsize=(side, side))
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    ticks = range(len(class_ids))
    ax.set_xticks(ticks, names, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(ticks, [f"{name} (n={total})" for name, total in zip(names, totals[:, 0])], fontsize=9)
    for row, column in np.ndindex(counts.shape):
        # A predicted class may have no actual samples in this test split.
        label = f"{percentages[row, column]:.0f}%\n({counts[row, column]})" if totals[row, 0] else "—"
        ax.text(column, row, label, ha="center", va="center", fontsize=7,
                color="white" if percentages[row, column] > 50 else "black")
    ax.set(
        xlabel="Predicted class",
        ylabel="Actual class",
        title=title or "Final test confusion matrix\nRow percentages; counts in parentheses",
    )
    fig.colorbar(heatmap, ax=ax, label="Percentage of actual class", fraction=0.046, pad=0.04)
    save_path = Path(save_path)
    _save(fig, save_path.parent, save_path.name)
    return {"class_ids": class_ids, "class_names": names, "counts": counts.tolist()}


def plot_dataset_samples(loader, output_dir=DEFAULT_REPORT_DIR, filename="dataset_samples.png", per_label=10,
                         seed=None, title=None):
    dataset = loader.dataset
    if len(dataset) == 0:
        raise ValueError("The loader contains no samples")
    class_names = _get_class_names(loader)
    samples = {}
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    for index in torch.randperm(len(dataset), generator=generator).tolist():
        images, labels = loader.collate_fn([dataset[index]])
        bucket = samples.setdefault(int(labels[0]), [])
        if len(bucket) < per_label:
            bucket.append(images[0])
        if class_names is not None and len(samples) == len(class_names) and all(len(b) == per_label for b in samples.values()):
            break

    label_ids = sorted(samples)
    fig, axes = plt.subplots(len(label_ids), per_label, figsize=(per_label * 1.6, len(label_ids) * 1.9),
                             squeeze=False, layout="constrained")
    for row, label_id in enumerate(label_ids):
        for column, ax in enumerate(axes[row]):
            ax.axis("off")
            if column < len(samples[label_id]):
                ax.imshow(_to_image(samples[label_id][column]))
                ax.set_title(_class_name(class_names, label_id), fontsize=8)
    if title:
        fig.suptitle(title, fontsize=12, weight="bold")
    return _save(fig, output_dir, filename)


def plot_loaders_samples(train_loader, test_loader, output_dir=DEFAULT_REPORT_DIR, per_label=10, seed=42,
                         title_prefix=None):
    """Save sample grids for both train and test loaders of a classification run."""
    train_path = plot_dataset_samples(
        train_loader,
        output_dir=output_dir,
        filename="train_samples.png",
        per_label=per_label,
        seed=seed,
        title=_prefixed("Train loader samples", title_prefix),
    )
    test_path = plot_dataset_samples(
        test_loader,
        output_dir=output_dir,
        filename="test_samples.png",
        per_label=per_label,
        seed=seed,
        title=_prefixed("Test loader samples", title_prefix),
    )
    return train_path, test_path


def plot_mistakes(model, loader, output_dir=DEFAULT_REPORT_DIR, filename="test_mistakes.png", count=10, columns=5,
                  seed=None, class_names=None, title_prefix=None):
    class_names = _get_class_names(loader, model=model, class_names=class_names)
    rng = random.Random(seed)
    picked, seen = [], 0
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for images, labels in loader:
                predictions = model(images.to(device)).argmax(dim=1).cpu()
                for image, label, prediction in zip(images, labels.tolist(), predictions.tolist()):
                    if label == prediction:
                        continue
                    seen += 1
                    entry = (image, label, prediction)
                    if len(picked) < count:
                        picked.append(entry)
                    elif (slot := rng.randrange(seen)) < count:
                        picked[slot] = entry
    finally:
        model.train(was_training)

    if not picked:
        print("[PLOT]: No test mistakes to show")
        return 0

    columns = min(columns, len(picked))
    rows = -(-len(picked) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 3.0), squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, label, prediction) in zip(axes.flat, picked):
        ax.imshow(_to_image(image))
        ax.set_title(f"Predicted: {_class_name(class_names, prediction)}\nActual: {_class_name(class_names, label)}",
                     fontsize=9)
    fig.suptitle(_prefixed(f"{len(picked)} of {seen} misclassified test images", title_prefix))
    _save(fig, output_dir, filename)
    return seen


BENCHMARK_COLUMNS = (("name", "Name"), ("model", "Model"), ("version", "Version"),
                     ("epochs", "Epochs"), ("accuracy", "Accuracy (%)"))
BENCHMARK_BACKGROUND, BENCHMARK_ROWS, BENCHMARK_TEXT = "#16181d", ("#23262e", "#2b2f38"), "#e6e8ec"
BENCHMARK_ACCENTS = ("#4c9be8", "#f0913f", "#4cc27e", "#b783e8", "#e8657a")


def _mix(color, other, amount):
    return tuple(amount * a + (1 - amount) * b
                 for a, b in zip(matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(other)))


def _active_benchmark_columns(results):
    active = tuple((key, title) for key, title in BENCHMARK_COLUMNS if any(key in row for row in results))
    return active or BENCHMARK_COLUMNS


def _benchmark_table(ax, title, results, accent, columns):
    ax.axis("off")
    cells = [[f"{row[key]:.2f}" if key == "accuracy" and isinstance(row.get(key), (int, float))
              else str(row.get(key, "")) for key, _ in columns]
             for row in results]
    best = max(range(len(results)), key=lambda i: results[i]["accuracy"])
    table = ax.table(cellText=cells, colLabels=[col_title for _, col_title in columns], bbox=[0, 0, 1, 1],
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(range(len(columns)))
    for (row, _), cell in table.get_celld().items():
        cell.PAD = 0.3
        cell.set_edgecolor(BENCHMARK_BACKGROUND)
        cell.set_linewidth(1.5)
        if row == 0:
            cell.set_facecolor(accent)
            cell.set_text_props(color=BENCHMARK_BACKGROUND, weight="bold")
        elif row - 1 == best:
            cell.set_facecolor(_mix(accent, BENCHMARK_BACKGROUND, 0.35))
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor(BENCHMARK_ROWS[row % 2])
            cell.set_text_props(color=BENCHMARK_TEXT)
    ax.set_title(title, weight="bold", fontsize=12, color=accent, loc="left", pad=8)


def plot_benchmark(results, output_dir=DEFAULT_REPORT_DIR, filename="benchmark.png"):
    if not results:
        raise ValueError("No benchmark results to plot")
    groups = {}
    for row in results:
        group = row.get("mode", row.get("classification", "Benchmark"))
        groups.setdefault(group, []).append(row)

    columns = _active_benchmark_columns(results)
    sizes = [len(rows) + 1 for rows in groups.values()]
    widest = sum(max(len(title), *(len(f"{row.get(key, '')}") for row in results)) for key, title in columns)
    fig, axes = plt.subplots(len(groups), 1, figsize=(max(10, 0.14 * widest), 0.42 * sum(sizes) + 0.8 * len(groups)),
                             gridspec_kw={"height_ratios": sizes}, squeeze=False, facecolor=BENCHMARK_BACKGROUND,
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=0.25)
    for index, (ax, (mode, rows)) in enumerate(zip(axes[:, 0], groups.items())):
        _benchmark_table(ax, str(mode), rows, BENCHMARK_ACCENTS[index % len(BENCHMARK_ACCENTS)], columns)
    fig.suptitle("Benchmark results", weight="bold", fontsize=15, color=BENCHMARK_TEXT)
    return _save(fig, output_dir, filename)


class RunVisualizer:
    """Collects metrics from train/test hooks and saves all plots for a model run.

    Can be used in two ways:
    1. All-in-one via `run(...)` (or `train_and_plot(...)`), which calls
       `model_evaluation.train` and `model_evaluation.test` internally.
    2. Hooked into your own `train(..., on_epoch_end=...)` and
       `test(..., on_batch_end=...)` calls, followed by `save_report(...)`.
    """

    def __init__(self, output_dir=DEFAULT_REPORT_DIR, class_names=None, validation_loader=None,
                 criterion=None, seed=42, title_prefix=None):
        self.output_dir = Path(output_dir)
        self.class_names = list(class_names) if class_names is not None else None
        self.validation_loader = validation_loader
        self.criterion = criterion or torch.nn.CrossEntropyLoss()
        self.seed = seed
        self.title_prefix = title_prefix
        self.history = []
        self.test_metrics = _new_metrics()

    def make_epoch_callback(self, model, on_epoch_end=None):
        def record_epoch(metrics):
            entry = dict(metrics)
            if self.validation_loader is not None:
                val_loss, val_accuracy = evaluate_validation(model, self.validation_loader, self.criterion)
                entry["val_loss"] = val_loss
                entry["val_accuracy"] = val_accuracy
                print(f"[TRAIN] VALIDATION: Loss: {val_loss}, Accuracy: {val_accuracy}%")
            self.history.append(entry)
            if on_epoch_end is not None:
                on_epoch_end(entry)

        return record_epoch

    def on_test_batch(self, outputs, labels):
        _collect_batch(self.test_metrics, outputs, labels, self.criterion, collect_predictions=True)

    def save_report(self, model, test_loader, test_accuracy=None):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        class_names = _get_class_names(test_loader, model=model, class_names=self.class_names)

        if self.history:
            plot_curves(self.history, self.output_dir, title_prefix=self.title_prefix)

        confusion = None
        if self.test_metrics["targets"]:
            cm_title = _prefixed("Final test confusion matrix", self.title_prefix)
            confusion = plot_confusion_matrix(
                self.test_metrics["targets"],
                self.test_metrics["predictions"],
                class_names,
                self.output_dir / "confusion_matrix.png",
                title=f"{cm_title}\nRow percentages; counts in parentheses",
            )

        mistakes_count = plot_mistakes(
            model,
            test_loader,
            self.output_dir,
            seed=self.seed,
            class_names=class_names,
            title_prefix=self.title_prefix,
        )

        total = self.test_metrics["total"]
        if test_accuracy is None and total > 0:
            test_accuracy = 100 * self.test_metrics["correct"] / total
        test_loss = self.test_metrics["loss_sum"] / total if total > 0 else None

        report = {
            "history": self.history,
            "test": {
                "loss": test_loss,
                "accuracy": test_accuracy,
                "sample_count": total,
                "mistakes_count": mistakes_count,
                "confusion_matrix": confusion,
            },
        }
        (self.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[PLOT]: Saved curves, confusion matrix, mistakes and metrics to {self.output_dir.resolve()}")
        return report

    def run(self, model, train_loader, test_loader, epochs=10, validation_fraction=0.2,
            train_fn=model_evaluation.train, test_fn=model_evaluation.test, on_epoch_end=None, **train_kwargs):
        active_train_loader = train_loader
        if self.validation_loader is None and validation_fraction:
            active_train_loader, self.validation_loader = split_validation(
                train_loader, test_loader, validation_fraction, self.seed
            )

        if "criterion_type" in train_kwargs:
            self.criterion = train_kwargs["criterion_type"]()

        self.history = []
        self.test_metrics = _new_metrics()

        train_fn(
            model,
            active_train_loader,
            epochs=epochs,
            on_epoch_end=self.make_epoch_callback(model, on_epoch_end=on_epoch_end),
            **train_kwargs,
        )
        test_accuracy = test_fn(model, test_loader, on_batch_end=self.on_test_batch)
        return self.save_report(model, test_loader, test_accuracy=test_accuracy)


def train_and_plot(model, train_loader, test_loader, epochs=10, output_dir=DEFAULT_REPORT_DIR,
                   validation_loader=None, validation_fraction=0.2, seed=42, class_names=None,
                   train_fn=model_evaluation.train, test_fn=model_evaluation.test, on_epoch_end=None,
                   title_prefix=None, **train_kwargs):
    """Train and test a model using model_evaluation methods and save all visualizations.

    Set `validation_fraction=0` (or `None`) with `validation_loader=None` to skip
    the validation split and plot training-only curves.
    Returns the report dict (including `report["test"]["accuracy"]`) also written to metrics.json.
    """
    criterion = train_kwargs.get("criterion_type", torch.nn.CrossEntropyLoss)()
    visualizer = RunVisualizer(
        output_dir=output_dir,
        class_names=class_names,
        validation_loader=validation_loader,
        criterion=criterion,
        seed=seed,
        title_prefix=title_prefix,
    )
    return visualizer.run(
        model,
        train_loader,
        test_loader,
        epochs=epochs,
        validation_fraction=validation_fraction,
        train_fn=train_fn,
        test_fn=test_fn,
        on_epoch_end=on_epoch_end,
        **train_kwargs,
    )


def visualize(model, input_shape=(3, 224, 224), max_height=16):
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
