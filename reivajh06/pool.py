from enum import Enum

from torch import nn


class Pool(Enum):

    D1 = nn.MaxPool1d
    D2 = nn.MaxPool2d
    D3 = nn.MaxPool3d