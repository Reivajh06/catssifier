import numpy as np
from matplotlib import pyplot as plt


def show_images(inp, title=None, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)):
    if plt.get_backend().lower() == "agg":
        plt.switch_backend("TkAgg")

    inp = inp.detach().cpu().numpy().transpose((1, 2, 0))
    inp = np.asarray(std) * inp + np.asarray(mean)
    inp = np.clip(inp, 0, 1)
    _, ax = plt.subplots()
    ax.imshow(inp)
    ax.axis("off")

    if title is not None:
        if isinstance(title, (list, tuple)):
            title = ", ".join(str(name) for name in title)
        ax.set_title(title, wrap=True)

    plt.show(block=False)
