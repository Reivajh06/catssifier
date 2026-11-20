import torch.nn as nn
import torch.nn.functional as F

from reivajh06.layers.layer import Layer

class Conv(Layer):

    def __init__(self, dimension, in_channels, out_channels, kernel_size, stride, padding, activation_function=F.relu):
        if dimension == 1:
            self._conv = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding
            )

        elif dimension == 2:
            self._conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding
            )

        elif dimension == 3:
            self._conv = nn.Conv3d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding
            )

        else:
            raise RuntimeError

        self._activation_function = activation_function

    def apply(self, x):
        return self._activation_function(self._self._conv(x))
