from enum import Enum

from torch import nn


class ConvType(Enum):

    D1 = nn.Conv1d
    D2 = nn.Conv2d
    D3 = nn.Conv3d

class PoolType(Enum):

    D1 = nn.MaxPool1d
    D2 = nn.MaxPool2d
    D3 = nn.MaxPool3d

class ActivationFunction(Enum):

    ReLU = nn.ReLU
    ELU = nn.ELU
    Sigmoid = nn.Sigmoid