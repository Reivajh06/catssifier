from torch import nn
from torch import optim
from torch.nn.modules.loss import _Loss
from torch.optim import Optimizer

from reivajh06.layers.layer import Layer


class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._optimizer:type[Optimizer] = None
        self._criterion:type[_Loss] = None
        self._layers:list[Layer] = []

    def optimizer(self, optimizer:type[Optimizer]=optim.Adagrad):
        self._optimizer = optimizer
        return self

    def criterion(self, criterion:type[_Loss]=nn.CrossEntropyLoss):
        self._criterion = criterion
        return self

    def add_layer(self, layer:Layer):
        self._layers.append(layer)

    def forward(self, x, verbose=False):
        try:
            for layer in self._layers:
                x = layer.apply(x)

                if verbose:
                    print(x.shape)

        except:
            print("ERROR")

        return x

    def train(self, n_epochs, train_loader, verbose=False):
        print("[MODEL]: Training")

        for epoch in range(n_epochs):
            running_loss = 0.0

            for images, labels in train_loader:
                self._optimizer.zero_grad()
                outputs = self(images)
                loss = self._criterion(outputs, labels)
                loss.backward()
                self._optimizer.step()

                running_loss += loss.item()
            print(f'[MODEL]: Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}')

        print("[MODEL]: Finish training")