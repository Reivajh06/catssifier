from enum import Enum

from torch import nn


class ConvType(Enum):

    Conv_d1 = nn.Conv1d
    Conv_d2 = nn.Conv2d
    Conv_d3 = nn.Conv3d

class PoolType(Enum):

    Pool_d1 = nn.MaxPool1d
    Pool_d2 = nn.MaxPool2d
    Pool_d3 = nn.MaxPool3d

class ActivationFunction(Enum):

    ReLU = nn.ReLU
    ELU = nn.ELU
    Sigmoid = nn.Sigmoid