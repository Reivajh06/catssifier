from reivajh06.layers.layer import Layer
import torch.nn as nn

class Linear(Layer):

    def __init__(self, in_features, out_features):
        self._linear = nn.Linear(in_features, out_features)

    def apply(self, x):
        return self._linear(x)
