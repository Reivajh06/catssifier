import torch

COLORS = {"Conv": 34, "MaxPool": 31, "Linear": 32}  # blue, red, green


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