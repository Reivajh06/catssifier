from multiprocessing.pool import Pool

import torch
from torch import nn

from reivajh06.conv import Conv
from reivajh06.pool import Pool


class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()

    def conv(self, type:Conv, in_channels, out_channels, kernel_size, stride, padding):
        if not isinstance(type, Conv):
            raise TypeError("Type parameter must be an instance of Conv class")

        self._net.append(
            type.value(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding
            )
        )

        return self

    def maxpool(self, type:Pool, kernel_size, stride, padding):
        if not isinstance(type, Pool):
            raise TypeError("Type parameter must be an instance of Pool class")

        self._net.append(
            type.value(
                kernel_size,
                stride,
                padding
            )
        )

        return self

    def linear(self, in_features, out_features):
        self._net.append(nn.Linear(in_features, out_features))
        return self

    def relu(self):
        self._net.append(nn.ReLU())
        return self

    def dropout(self, p=0.5):
        self._net.append(nn.Dropout(p))
        return self

    def global_avgpool(self):
        self._net.append(nn.AdaptiveAvgPool2d(1))
        return self

    def flatten(self):
        self._net.append(nn.Flatten())
        return self

    def forward(self, x):
        return self._net(x)
