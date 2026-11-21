import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Conv1d
from torch.nn.modules.conv import _ConvNd

from reivajh06.layers.layer import Layer

class ConvND(Layer):

    def as_1d(cls, in_channels, out_channels, kernel_size, stride, padding, activation_function=F.relu):
        return ConvND(
            Conv1d,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            activation_function
        )

    def as_2d(cls, in_channels, out_channels, kernel_size, stride, padding, activation_function=F.relu):
        return ConvND(
            Conv1d,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            activation_function
        )

    def as_3d(cls, in_channels, out_channels, kernel_size, stride, padding, activation_function=F.relu):
        return ConvND(
            Conv1d,
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            activation_function
        )

    def __init__(self, conv_nd:type[_ConvNd], in_channels, out_channels, kernel_size, stride, padding, activation_function=F.relu):
        self._conv = conv_nd(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding
        )

        self._activation_function = activation_function

    def apply(self, x):
        return self._activation_function(self._conv(x))
