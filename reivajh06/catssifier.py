from multiprocessing.pool import Pool

from torch import nn

from reivajh06.conv import Conv
from reivajh06.pool import Pool


class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()
        self._optimizer = None
        self._criterion = None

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

    def flatten(self):
        self._net.append(nn.Flatten())
        return self

    def forward(self, x):
        return self._net(x)

    def fit(self, train_loader, criterion, optimizer, learning_rate=0.001, epochs=10):
        print("==== Beginning Training ====")
        self._criterion = criterion()
        self._optimizer = optimizer(self.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            running_loss = 0.0

            for images, labels in train_loader:
                self._optimizer.zero_grad()
                outputs = self(images)
                loss = self._criterion(outputs, labels)
                loss.backward()
                self._optimizer.step()

                running_loss += loss.item()

            print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_loader)}')

        print("==== Finished Training ==== ")