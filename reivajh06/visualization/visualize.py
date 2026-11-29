import matplotlib
matplotlib.use("Agg")  # file output only: no GUI window to freeze during training
import matplotlib.pyplot as plt
import torch

from reivajh06 import model_evaluation

COLORS = {"Conv": 34, "MaxPool": 31, "Linear": 32}  # blue, red, green
TRAIN_COLOR, TEST_COLOR = "#2a78d6", "#eb6834"


def train_and_plot(model, train_loader, test_loader, epochs=10, save_path="training_curves.png", **train_kwargs):
    """Runs one full train() and one test(), then saves the final train vs test accuracy to save_path."""
    model_evaluation.train(model, train_loader, epochs=epochs, **train_kwargs)
    # read through the module: a `from ... import LAST_TRAIN_ACCURACY` would freeze the value at import time
    train_acc = model_evaluation.LAST_TRAIN_ACCURACY
    test_acc = model_evaluation.test(model, test_loader)

    plot_accuracy(train_acc, test_acc, epochs, save_path)
    return train_acc, test_acc


def plot_accuracy(train_acc, test_acc, epochs, save_path="training_curves.png"):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    bars = ax.bar(["Train", "Test"], [train_acc, test_acc], width=0.5, color=[TRAIN_COLOR, TEST_COLOR])
    ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10, color="#0b0b0b")
    ax.set(ylabel="Accuracy (%)", ylim=(0, 108), yticks=range(0, 101, 20),  # headroom for a ~100% label
           title=f"Accuracy after {epochs} epochs (gap {train_acc - test_acc:.1f} pts)")
    ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT]: Saved accuracy plot to {save_path}")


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