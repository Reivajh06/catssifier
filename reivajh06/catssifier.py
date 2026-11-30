from reivajh06.hyperparameters import *
from reivajh06.layer_types import *


class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()

    def conv_block(self, conv_hyperparameters:ConvHyperparameters, activation_function:ActivationFunction, maxpool_hyperparameters:MaxPoolHyperparameters):
        self.conv_hyperparameters(conv_hyperparameters)
        activation_function.value()
        self.maxpool_hyperparameters(maxpool_hyperparameters)
        return self


    def conv_hyperparameters(self, hyperparameters:ConvHyperparameters):
        if not isinstance(hyperparameters, ConvHyperparameters):
            raise TypeError("Type parameter must be an instance of ConvHyperparameters class")

        self._net.append(
            hyperparameters.type.value(
                hyperparameters.in_channels,
                hyperparameters.out_channels,
                hyperparameters.kernel_size,
                hyperparameters.stride,
                hyperparameters.padding
            )
        )

        return self

    def maxpool_hyperparameters(self, hyperparameters:MaxPoolHyperparameters):
        if not isinstance(hyperparameters, MaxPoolHyperparameters):
            raise TypeError("Type parameter must be an instance of MaxPoolHyperparameters class")

        self._net.append(
            hyperparameters.type.value(
                hyperparameters.kernel_size,
                hyperparameters.stride,
                hyperparameters.padding
            )
        )

        return self

    def conv(self, type:ConvType, in_channels, out_channels, kernel_size, stride, padding):
        if not isinstance(type, ConvType):
            raise TypeError("Type parameter must be an instance of ConvType class")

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

    def maxpool(self, type:PoolType, kernel_size, stride, padding):
        if not isinstance(type, PoolType):
            raise TypeError("Type parameter must be an instance of PoolType class")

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
