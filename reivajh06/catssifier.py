from torch import nn
from torch import optim

class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._optimizer = None
        self._criterion = None
        self._layers = []

    def optimizer(self, optimizer=optim.Adagrad):
        self._optimizer = optimizer
        return self

    def criterion(self, criterion=nn.CrossEntropyLoss):
        self._criterion = criterion
        return self

    def add_layer(self, layer):
        self._layers.append(layer)

    def forward(self, x, verbose=False):
        for layer in self._layers:
            x = layer.apply(x)

            if verbose:
                print(x.shape)

        return x
