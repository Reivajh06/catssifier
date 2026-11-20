from reivajh06.layers.layer import Layer
import torch.nn as nn

class MaxPool(Layer):

    def __init__(self, dimension, kernel_size, stride, padding):
        if dimension == 1:
            self._pool = nn.MaxPool1d(
                kernel_size,
                stride,
                padding
            )
        elif dimension == 2:
            self._pool = nn.MaxPool2d(
                kernel_size,
                stride,
                padding
            )

        elif dimension == 3:
            self._pool = nn.MaxPool3d(
                kernel_size,
                stride,
                padding
            )

        else:
            raise RuntimeError

    def apply(self, x):
        return self._pool(x)