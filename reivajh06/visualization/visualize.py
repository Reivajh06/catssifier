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
TRAIN_COLOR, VALIDATION_COLOR = "#4c9be8", "#f0913f"
SUCCESS_COLOR, ERROR_COLOR = "#4cc27e", "#e8657a"
BENCHMARK_BACKGROUND = "#14171f"
BENCHMARK_SURFACE = "#1c202b"
BENCHMARK_HEADER = "#242938"
BENCHMARK_ROWS = ("#1b1f2a", "#212634")
BENCHMARK_BORDER = "#2e3547"
BENCHMARK_TEXT = "#e8ecf4"
BENCHMARK_MUTED = "#9aa4b8"
BENCHMARK_ACCENTS = ("#4c9be8", "#f0913f", "#4cc27e", "#b783e8", "#e8657a")
CONFUSION_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "catssifier_blues", ["#1c202b", "#203a5c", "#2d6cb5", "#4c9be8", "#8ec5ff"]
)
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
    fig.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.22, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[PLOT]: Saved {save_path.resolve()}")
    return save_path


def _prefixed(title, prefix):
    return f"{prefix} - {title}" if prefix else title


def _style_axes(ax):
    ax.set_facecolor(BENCHMARK_SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BENCHMARK_BORDER)
    ax.spines["bottom"].set_color(BENCHMARK_BORDER)
    ax.tick_params(colors=BENCHMARK_MUTED, labelsize=9.5)
    ax.xaxis.label.set_color(BENCHMARK_TEXT)
    ax.yaxis.label.set_color(BENCHMARK_TEXT)


def plot_curves(history, output_dir, title_prefix=None):
    """Save epoch loss and accuracy curves. Validation series are plotted when present."""
    if not history:
        raise ValueError("Training history is empty")
    epochs = [row["epoch"] for row in history]
    for metric, ylabel in (("loss", "Loss per image"), ("accuracy", "Accuracy (%)")):
        has_val = all(f"val_{metric}" in row and row[f"val_{metric}"] is not None for row in history)
        train_vals = [row[f"train_{metric}"] for row in history]
        val_vals = [row[f"val_{metric}"] for row in history] if has_val else None

        fig, ax = plt.subplots(figsize=(8.6, 5.2), facecolor=BENCHMARK_BACKGROUND, layout="constrained")
        _style_axes(ax)

        ax.plot(
            epochs, train_vals,
            label="Training (augmented)", color=TRAIN_COLOR, linewidth=2.3,
            marker="o", markersize=4.8, markeredgecolor=BENCHMARK_SURFACE, markeredgewidth=0.9,
        )
        ax.fill_between(epochs, train_vals, color=TRAIN_COLOR, alpha=0.09)

        if has_val:
            ax.plot(
                epochs, val_vals,
                label="Validation", color=VALIDATION_COLOR, linewidth=2.3,
                marker="o", markersize=4.8, markeredgecolor=BENCHMARK_SURFACE, markeredgewidth=0.9,
            )
            ax.fill_between(epochs, val_vals, color=VALIDATION_COLOR, alpha=0.09)
            base_title = f"Training & Validation {metric.title()}"
            target_vals, target_color, target_tag = val_vals, VALIDATION_COLOR, "Val"
        else:
            base_title = f"Training {metric.title()}"
            target_vals, target_color, target_tag = train_vals, TRAIN_COLOR, "Train"

        # Highlight best epoch point
        best_idx = int(np.argmin(target_vals) if metric == "loss" else np.argmax(target_vals))
        best_epoch, best_val = epochs[best_idx], target_vals[best_idx]
        ax.scatter([best_epoch], [best_val], s=95, facecolor=BENCHMARK_SURFACE,
                   edgecolor=target_color, linewidth=2.2, zorder=6)
        badge = f"Best {target_tag}: {best_val:.3f} (ep {best_epoch})" if metric == "loss" \
            else f"Best {target_tag}: {best_val:.2f}% (ep {best_epoch})"
        y_offset = 14 if metric == "loss" else -18
        badge_ha = "left" if best_idx == 0 else ("right" if best_idx == len(epochs) - 1 else "center")
        ax.annotate(
            badge,
            xy=(best_epoch, best_val),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha=badge_ha,
            va="bottom" if y_offset > 0 else "top",
            fontsize=8.5,
            weight="bold",
            color=BENCHMARK_TEXT,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=BENCHMARK_HEADER, edgecolor=target_color, linewidth=1.0),
            zorder=7,
        )

        ax.set_xlabel("Epoch", fontsize=10, weight="bold", labelpad=8)
        ax.set_ylabel(ylabel, fontsize=10, weight="bold", labelpad=8)
        if title_prefix:
            ax.set_title(title_prefix, fontsize=9.5, color=BENCHMARK_MUTED, pad=8)
            fig.suptitle(base_title, fontsize=13.5, weight="bold", color=BENCHMARK_TEXT)
        else:
            ax.set_title(base_title, fontsize=13, weight="bold", color=BENCHMARK_TEXT, pad=12)

        if metric == "accuracy":
            ax.set_ylim(0, 104)
        else:
            ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(color=BENCHMARK_BORDER, linestyle="--", linewidth=0.8, alpha=0.55)
        legend = ax.legend(frameon=True, facecolor=BENCHMARK_HEADER, edgecolor=BENCHMARK_BORDER, fontsize=9.2)
        for text in legend.get_texts():
            text.set_color(BENCHMARK_TEXT)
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

    n_classes = len(class_ids)
    side = max(7.2, 0.72 * n_classes + 1.8)
    fig, ax = plt.subplots(figsize=(side, side * 0.94), facecolor=BENCHMARK_BACKGROUND, layout="constrained")
    ax.set_facecolor(BENCHMARK_SURFACE)

    heatmap = ax.imshow(percentages, cmap=CONFUSION_CMAP, vmin=0, vmax=100, aspect="equal")
    ticks = np.arange(n_classes)
    ax.set_xticks(ticks, names, rotation=45, ha="right", fontsize=9, color=BENCHMARK_TEXT)
    ax.set_yticks(ticks, [f"{name} (n={total})" for name, total in zip(names, totals[:, 0])],
                  fontsize=9, color=BENCHMARK_TEXT)

    # Crisp tile separators between cells
    ax.set_xticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_classes, 1), minor=True)
    ax.grid(which="minor", color=BENCHMARK_BACKGROUND, linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", colors=BENCHMARK_MUTED, length=4)
    for spine in ax.spines.values():
        spine.set_color(BENCHMARK_BORDER)
        spine.set_linewidth(1.2)

    cell_fontsize = 8.5 if n_classes <= 6 else (7.6 if n_classes <= 14 else 6.6)
    for row, column in np.ndindex(counts.shape):
        pct = percentages[row, column]
        cnt = counts[row, column]
        if not totals[row, 0]:
            label, color, weight = "—", BENCHMARK_MUTED, "normal"
        elif cnt == 0:
            label, color, weight = "0%\n(0)", "#566075", "normal"
        else:
            label = f"{pct:.0f}%\n({cnt})"
            color = BENCHMARK_BACKGROUND if pct >= 70 else BENCHMARK_TEXT
            weight = "bold" if row == column or pct >= 25 else "normal"
        ax.text(column, row, label, ha="center", va="center", fontsize=cell_fontsize, color=color, weight=weight)

    ax.set_xlabel("Predicted class", fontsize=10.5, weight="bold", color=BENCHMARK_TEXT, labelpad=10)
    ax.set_ylabel("Actual class", fontsize=10.5, weight="bold", color=BENCHMARK_TEXT, labelpad=10)

    raw_title = title or "Final Test Confusion Matrix\nRow percentages; counts in parentheses"
    lines = raw_title.split("\n", 1)
    if len(lines) == 2:
        fig.suptitle(lines[0], fontsize=13, weight="bold", color=BENCHMARK_TEXT)
        ax.set_title(lines[1], fontsize=9.2, color=BENCHMARK_MUTED, pad=10)
    else:
        ax.set_title(lines[0], fontsize=13, weight="bold", color=BENCHMARK_TEXT, pad=12)

    cbar = fig.colorbar(heatmap, ax=ax, fraction=0.044, pad=0.04)
    cbar.set_label("Percentage of actual class (%)", color=BENCHMARK_TEXT, fontsize=9.5, weight="bold", labelpad=8)
    cbar.ax.tick_params(colors=BENCHMARK_MUTED, labelsize=8.8)
    cbar.outline.set_edgecolor(BENCHMARK_BORDER)
    cbar.outline.set_linewidth(1.0)

    save_path = Path(save_path)
    _save(fig, save_path.parent, save_path.name)
    return {"class_ids": class_ids, "class_names": names, "counts": counts.tolist()}


def _frame_image_ax(ax, border_color=BENCHMARK_BORDER, linewidth=1.2):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(linewidth)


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
    names = [_class_name(class_names, lid) for lid in label_ids]
    max_name_len = max(len(n) for n in names)
    label_margin = max(1.4, min(3.2, 0.11 * max_name_len + 0.5))

    fig, axes = plt.subplots(
        len(label_ids), per_label,
        figsize=(per_label * 1.45 + label_margin, len(label_ids) * 1.55 + 0.8),
        squeeze=False,
        facecolor=BENCHMARK_BACKGROUND,
        layout="constrained",
    )
    for row, (label_id, name) in enumerate(zip(label_ids, names)):
        for column, ax in enumerate(axes[row]):
            ax.set_facecolor(BENCHMARK_BACKGROUND)
            if column < len(samples[label_id]):
                ax.imshow(_to_image(samples[label_id][column]))
                _frame_image_ax(ax, BENCHMARK_BORDER, linewidth=1.1)
            else:
                ax.axis("off")
        axes[row][0].set_ylabel(
            name, rotation=0, ha="right", va="center",
            fontsize=9.5, weight="bold", color=BENCHMARK_TEXT, labelpad=12,
        )

    if title:
        fig.suptitle(title, fontsize=14, weight="bold", color=BENCHMARK_TEXT)
    return _save(fig, output_dir, filename)


def plot_loaders_samples(train_loader, test_loader, output_dir=DEFAULT_REPORT_DIR, per_label=10, seed=42,
                         title_prefix=None):
    """Save sample grids for both train and test loaders of a classification run."""
    formatted_prefix = _format_classification_title(title_prefix) if title_prefix else None
    train_path = plot_dataset_samples(
        train_loader,
        output_dir=output_dir,
        filename="train_samples.png",
        per_label=per_label,
        seed=seed,
        title=_prefixed("Train Loader Samples (Augmented)", formatted_prefix),
    )
    test_path = plot_dataset_samples(
        test_loader,
        output_dir=output_dir,
        filename="test_samples.png",
        per_label=per_label,
        seed=seed,
        title=_prefixed("Test Loader Samples", formatted_prefix),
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
    fig, axes = plt.subplots(
        rows, columns,
        figsize=(columns * 2.55, rows * 2.95 + 0.9),
        squeeze=False,
        facecolor=BENCHMARK_BACKGROUND,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.set_facecolor(BENCHMARK_BACKGROUND)
        ax.axis("off")

    for ax, (image, label, prediction) in zip(axes.flat, picked):
        ax.set_axis_on()
        ax.imshow(_to_image(image))
        _frame_image_ax(ax, border_color=_mix(ERROR_COLOR, BENCHMARK_BORDER, 0.65), linewidth=1.6)
        ax.set_title(
            f"Pred: {_class_name(class_names, prediction)}",
            fontsize=9.2, weight="bold", color=ERROR_COLOR, pad=6,
        )
        ax.set_xlabel(
            f"Actual: {_class_name(class_names, label)}",
            fontsize=9.0, weight="bold", color=SUCCESS_COLOR, labelpad=6,
        )

    subtitle = f"Showing {len(picked)} of {seen} misclassified test images"
    if title_prefix:
        fig.suptitle(f"{title_prefix}\n", fontsize=13, weight="bold", color=BENCHMARK_TEXT)
        fig.text(0.5, 0.955, subtitle, ha="center", va="top", fontsize=9.5, color=BENCHMARK_MUTED)
    else:
        fig.suptitle(subtitle, fontsize=13, weight="bold", color=BENCHMARK_TEXT)

    _save(fig, output_dir, filename)
    return seen


def _mix(color, other, amount):
    return tuple(amount * a + (1 - amount) * b
                 for a, b in zip(matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(other)))


def _safe_filename(name):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name).strip()) or "benchmark"


def _format_classification_title(name):
    return str(name).replace("_", " ").upper()


def _model_label(row):
    name = str(row.get("name") or row.get("model") or "Model")
    version = row.get("version")
    if version and str(version) not in name:
        return f"{name} ({version})"
    return name


def _pivot_classification_rows(results):
    """Pivot flat run rows into (model_labels, sorted_epochs, matrix[model][epoch])."""
    epochs_set = set()
    models_order = []
    matrix = {}
    for row in results:
        label = _model_label(row)
        if label not in matrix:
            models_order.append(label)
            matrix[label] = {}
        epoch = row.get("epochs")
        epochs_set.add(epoch)
        matrix[label][epoch] = row.get("accuracy")

    epochs = sorted(
        epochs_set,
        key=lambda value: (value is None, value if isinstance(value, (int, float)) else str(value)),
    )
    return models_order, epochs, matrix


def _table_column_widths(models, epochs):
    model_chars = max(len("Model"), *(len(m) for m in models))
    model_width = max(2.6, min(6.2, 0.125 * model_chars + 0.7))
    epoch_headers = [f"{e} Epochs" if e is not None else "Accuracy" for e in epochs]
    epoch_widths = [max(1.35, 0.115 * max(len(h), 7) + 0.45) for h in epoch_headers]
    best_width = 1.45
    return [model_width, *epoch_widths, best_width], ["Model", *epoch_headers, "Best"]


def _draw_classification_table(ax, classification, results, accent):
    models, epochs, matrix = _pivot_classification_rows(results)
    col_widths, headers = _table_column_widths(models, epochs)
    total_width = sum(col_widths)

    banner_h = 0.95
    header_h = 0.65
    row_h = 0.62
    legend_h = 0.48
    total_height = banner_h + header_h + len(models) * row_h + legend_h

    ax.set_xlim(0, total_width)
    ax.set_ylim(0, total_height)
    ax.axis("off")

    # Find per-model bests and overall table best
    row_bests = {}
    overall_best = None
    for model in models:
        valid = [acc for acc in matrix[model].values() if isinstance(acc, (int, float))]
        best_val = max(valid) if valid else None
        row_bests[model] = best_val
        if best_val is not None and (overall_best is None or best_val > overall_best):
            overall_best = best_val

    # Outer table frame (excluding legend)
    table_bottom = legend_h
    table_height = banner_h + header_h + len(models) * row_h

    # 1. Spanning classification banner
    banner_y = total_height - banner_h
    ax.add_patch(matplotlib.patches.Rectangle(
        (0, banner_y), total_width, banner_h,
        facecolor=_mix(accent, BENCHMARK_BACKGROUND, 0.24),
        edgecolor=BENCHMARK_BORDER, linewidth=1.2,
    ))
    # Top accent stripe
    ax.add_patch(matplotlib.patches.Rectangle(
        (0, total_height - 0.09), total_width, 0.09,
        facecolor=accent, edgecolor="none",
    ))
    ax.text(
        total_width / 2, banner_y + banner_h * 0.56,
        _format_classification_title(classification),
        ha="center", va="center", fontsize=13, weight="bold", color=BENCHMARK_TEXT,
    )
    ax.text(
        total_width / 2, banner_y + banner_h * 0.20,
        "Test Accuracy (%) by Epochs",
        ha="center", va="center", fontsize=8.5, color=BENCHMARK_MUTED,
    )

    # 2. Column header row
    header_y = banner_y - header_h
    x = 0.0
    for col_idx, (width, title) in enumerate(zip(col_widths, headers)):
        is_best_col = col_idx == len(col_widths) - 1
        bg = _mix(accent, BENCHMARK_HEADER, 0.18) if is_best_col else BENCHMARK_HEADER
        ax.add_patch(matplotlib.patches.Rectangle(
            (x, header_y), width, header_h,
            facecolor=bg, edgecolor=BENCHMARK_BORDER, linewidth=1.0,
        ))
        ax.text(
            x + (0.22 if col_idx == 0 else width / 2),
            header_y + header_h / 2,
            title,
            ha="left" if col_idx == 0 else "center",
            va="center",
            fontsize=10,
            weight="bold",
            color=accent if is_best_col else BENCHMARK_TEXT,
        )
        x += width

    # 3. Data rows (one per model)
    best_cell_bg = _mix(accent, BENCHMARK_BACKGROUND, 0.46)
    row_best_bg = _mix(accent, BENCHMARK_BACKGROUND, 0.20)
    for row_idx, model in enumerate(models):
        y = header_y - (row_idx + 1) * row_h
        base_bg = BENCHMARK_ROWS[row_idx % 2]
        row_best = row_bests[model]
        is_overall_row = overall_best is not None and row_best == overall_best

        x = 0.0
        # Model name cell
        model_bg = _mix(accent, base_bg, 0.14) if is_overall_row else base_bg
        ax.add_patch(matplotlib.patches.Rectangle(
            (x, y), col_widths[0], row_h,
            facecolor=model_bg, edgecolor=BENCHMARK_BORDER, linewidth=0.9,
        ))
        ax.text(
            x + 0.22, y + row_h / 2, model,
            ha="left", va="center", fontsize=9.8,
            weight="bold" if is_overall_row else "normal",
            color="white" if is_overall_row else BENCHMARK_TEXT,
        )
        x += col_widths[0]

        # Epoch accuracy cells
        for epoch_idx, epoch in enumerate(epochs):
            width = col_widths[epoch_idx + 1]
            acc = matrix[model].get(epoch)
            is_overall_cell = isinstance(acc, (int, float)) and overall_best is not None and acc == overall_best
            is_row_best = isinstance(acc, (int, float)) and row_best is not None and acc == row_best

            if is_overall_cell:
                cell_bg, text_color, weight = best_cell_bg, "white", "bold"
            elif is_row_best:
                cell_bg, text_color, weight = row_best_bg, BENCHMARK_TEXT, "bold"
            else:
                cell_bg, text_color, weight = base_bg, BENCHMARK_TEXT if acc is not None else BENCHMARK_MUTED, "normal"

            ax.add_patch(matplotlib.patches.Rectangle(
                (x, y), width, row_h,
                facecolor=cell_bg,
                edgecolor=accent if is_overall_cell else BENCHMARK_BORDER,
                linewidth=1.6 if is_overall_cell else 0.9,
                zorder=3 if is_overall_cell else 2,
            ))
            text = f"{acc:.2f}%" if isinstance(acc, (int, float)) else "—"
            ax.text(
                x + width / 2, y + row_h / 2, text,
                ha="center", va="center", fontsize=9.8, weight=weight, color=text_color, zorder=4,
            )
            x += width

        # Best summary cell
        best_w = col_widths[-1]
        best_col_bg = best_cell_bg if is_overall_row else _mix(accent, base_bg, 0.12)
        ax.add_patch(matplotlib.patches.Rectangle(
            (x, y), best_w, row_h,
            facecolor=best_col_bg,
            edgecolor=accent if is_overall_row else BENCHMARK_BORDER,
            linewidth=1.4 if is_overall_row else 0.9,
            zorder=3 if is_overall_row else 2,
        ))
        best_text = f"{row_best:.2f}%" if isinstance(row_best, (int, float)) else "—"
        ax.text(
            x + best_w / 2, y + row_h / 2, best_text,
            ha="center", va="center", fontsize=9.8,
            weight="bold",
            color="white" if is_overall_row else accent,
            zorder=4,
        )

    # Crisp outer border around the table
    ax.add_patch(matplotlib.patches.Rectangle(
        (0, table_bottom), total_width, table_height,
        facecolor="none", edgecolor=BENCHMARK_BORDER, linewidth=1.4, zorder=5,
    ))

    # 4. Subtle legend below the table
    ly = legend_h * 0.42
    swatch_w, swatch_h = 0.22, 0.20
    ax.add_patch(matplotlib.patches.Rectangle(
        (0.05, ly - swatch_h / 2), swatch_w, swatch_h,
        facecolor=best_cell_bg, edgecolor=accent, linewidth=1.2,
    ))
    ax.text(0.35, ly, "Best in table", ha="left", va="center", fontsize=8, color=BENCHMARK_MUTED)
    offset = min(total_width * 0.42, 2.2)
    ax.add_patch(matplotlib.patches.Rectangle(
        (offset, ly - swatch_h / 2), swatch_w, swatch_h,
        facecolor=row_best_bg, edgecolor=BENCHMARK_BORDER, linewidth=0.9,
    ))
    ax.text(offset + 0.30, ly, "Best for model", ha="left", va="center", fontsize=8, color=BENCHMARK_MUTED)

    return total_width, total_height


def plot_classification_table(classification, results, output_dir=DEFAULT_REPORT_DIR, filename=None, accent=None):
    """Save a standalone pivoted benchmark table PNG for a single classification."""
    if not results:
        raise ValueError("No benchmark results to plot")
    accent = accent or BENCHMARK_ACCENTS[0]
    models, epochs, _ = _pivot_classification_rows(results)
    col_widths, _ = _table_column_widths(models, epochs)
    fig_w = max(6.5, sum(col_widths) * 0.92 + 0.8)
    fig_h = max(2.6, (0.95 + 0.65 + len(models) * 0.62 + 0.48) * 0.62 + 0.6)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=BENCHMARK_BACKGROUND, layout="constrained")
    _draw_classification_table(ax, classification, results, accent)
    out_name = filename or f"{_safe_filename(classification)}_benchmark.png"
    return _save(fig, output_dir, out_name)


def plot_benchmark(results, output_dir=DEFAULT_REPORT_DIR, filename="benchmark.png", save_per_classification=True):
    """Save a combined benchmark summary table and (optionally) one table PNG per classification."""
    if not results:
        raise ValueError("No benchmark results to plot")
    groups = {}
    for row in results:
        group = row.get("mode", row.get("classification", "Benchmark"))
        groups.setdefault(group, []).append(row)

    output_dir = Path(output_dir)
    group_dims = []
    for group_rows in groups.values():
        models, epochs, _ = _pivot_classification_rows(group_rows)
        col_widths, _ = _table_column_widths(models, epochs)
        group_dims.append((sum(col_widths), 0.95 + 0.65 + len(models) * 0.62 + 0.48))

    max_w = max(w for w, _ in group_dims)
    heights = [h for _, h in group_dims]
    fig_w = max(7.0, max_w * 0.92 + 0.8)
    fig_h = max(3.2, sum(heights) * 0.62 + 0.55 * len(groups) + 0.9)

    fig, axes = plt.subplots(
        len(groups), 1,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": heights},
        squeeze=False,
        facecolor=BENCHMARK_BACKGROUND,
        layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.30)
    for index, (ax, (mode, rows)) in enumerate(zip(axes[:, 0], groups.items())):
        accent = BENCHMARK_ACCENTS[index % len(BENCHMARK_ACCENTS)]
        _draw_classification_table(ax, mode, rows, accent)
    fig.suptitle("Benchmark Results", weight="bold", fontsize=15, color=BENCHMARK_TEXT)
    combined_path = _save(fig, output_dir, filename)

    if save_per_classification:
        for index, (mode, rows) in enumerate(groups.items()):
            accent = BENCHMARK_ACCENTS[index % len(BENCHMARK_ACCENTS)]
            safe_name = _safe_filename(mode)
            target_dir = output_dir / safe_name if (output_dir / safe_name).is_dir() else output_dir
            plot_classification_table(
                mode,
                rows,
                output_dir=target_dir,
                filename=f"{safe_name}_benchmark.png",
                accent=accent,
            )

    return combined_path


def plot_benchmark_winners(best_models, output_dir=DEFAULT_REPORT_DIR, filename="benchmark_winners.png"):
    """Save one card per category from benchmark()'s {category: (model, accuracy)} dict; empty slots are skipped."""
    winners = [(category, model, accuracy) for category, (model, accuracy) in best_models.items() if model is not None]
    if not winners:
        raise ValueError("No benchmark winners to plot")

    card_w, card_h, gap = 3.4, 2.3, 0.35
    total_w = len(winners) * card_w + (len(winners) - 1) * gap
    fig, ax = plt.subplots(figsize=(max(4.5, total_w * 0.95 + 0.6), card_h * 0.95 + 1.0),
                           facecolor=BENCHMARK_BACKGROUND, layout="constrained")
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, card_h)
    ax.set_aspect("equal")
    ax.axis("off")

    for index, (category, model, accuracy) in enumerate(winners):
        accent = BENCHMARK_ACCENTS[index % len(BENCHMARK_ACCENTS)]
        x = index * (card_w + gap)
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, 0), card_w, card_h, boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=_mix(accent, BENCHMARK_SURFACE, 0.10), edgecolor=accent, linewidth=1.4,
        ))
        ax.add_patch(matplotlib.patches.Rectangle((x + 0.25, card_h - 0.30), 0.55, 0.06, facecolor=accent))
        ax.text(x + 0.25, card_h - 0.55, _format_classification_title(category),
                ha="left", va="center", fontsize=9, weight="bold", color=accent)
        ax.text(x + 0.25, card_h - 0.95, model.get_name(),
                ha="left", va="center", fontsize=10.5, weight="bold", color=BENCHMARK_TEXT)
        ax.text(x + 0.25, 0.85, f"{accuracy:.2f}%",
                ha="left", va="center", fontsize=24, weight="bold", color="white")

        classes = model.get_classes()
        if classes:
            # chance level makes accuracies comparable across tasks with different class counts
            ax.text(x + 0.25, 0.30, f"{len(classes)} classes · chance {100 / len(classes):.1f}%",
                    ha="left", va="center", fontsize=8.5, color=BENCHMARK_MUTED)

    fig.suptitle("Benchmark Winners", weight="bold", fontsize=15, color=BENCHMARK_TEXT)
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
