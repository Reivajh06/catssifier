from reivajh06.hyperparameters import *
from reivajh06.layer_types import *


class Catssifier(nn.Module):

    def __init__(self):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()

    def conv_block(self, conv_hyperparameters:ConvHyperparameters, function:ActivationFunction, maxpool_hyperparameters:MaxPoolHyperparameters):
        self.conv_hyperparameters(conv_hyperparameters)
        self.activation_function(function.value)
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

    def conv(self, conv_type:ConvType, in_channels, out_channels, kernel_size, stride, padding):
        if not isinstance(conv_type, ConvType):
            raise TypeError("Type parameter must be an instance of ConvType class")

        self._net.append(
            conv_type.value(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding
            )
        )

        return self

    def maxpool(self, pool_type:PoolType, kernel_size, stride, padding):
        if not isinstance(pool_type, PoolType):
            raise TypeError("Type parameter must be an instance of PoolType class")

        self._net.append(
            pool_type.value(
                kernel_size,
                stride,
                padding
            )
        )

        return self

    def linear(self, in_features, out_features):
        """
        General function to keep in mind:
        Linear takes in_features which are based on the input image shape:
        3 * 128 * 128

        which is channel * width * height. For every max pool executed the dimensions of the images are reduces and for
        every convolutional layer the channels are increased
        """
        self._net.append(nn.Linear(in_features, out_features))
        return self

    def activation_function(self, function=nn.ReLU):
        self._net.append(function())
        return self

    def flatten(self):
        self._net.append(nn.Flatten())
        return self

    def dropout(self, probability=0.2):
        self._net.append(nn.Dropout(probability))
        return self

    def forward(self, x):
        return self._net(x)
