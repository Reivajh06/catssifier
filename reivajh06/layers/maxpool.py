from torch.nn.modules.pooling import _MaxPoolNd

from reivajh06.layers.layer import Layer
import torch.nn as nn

class MaxPoolND(Layer):

    def as_1d(cls, kernel_size, stride, padding):
        return MaxPoolND(
            nn.MaxPool1d,
            kernel_size,
            stride,
            padding
        )

    def as_2d(cls, kernel_size, stride, padding):
        return MaxPoolND(
            nn.MaxPool2d,
            kernel_size,
            stride,
            padding
        )

    def as_3d(cls, kernel_size, stride, padding):
        return MaxPoolND(
            nn.MaxPool3d,
            kernel_size,
            stride,
            padding
        )

    def __init__(self, max_pool_nd:type[_MaxPoolNd], kernel_size, stride, padding):
        self._pool = max_pool_nd(
            kernel_size,
            stride,
            padding
        )

    def apply(self, x):
        return self._pool(x)