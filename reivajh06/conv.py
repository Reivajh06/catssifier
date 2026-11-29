from enum import Enum

from torch import nn


class Conv(Enum):

    D1 = nn.Conv1d
    D2 = nn.Conv2d
    D3 = nn.Conv3d
