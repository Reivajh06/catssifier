from typing import Union, Literal

import torch
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet34_Weights

from reivajh06.model.hyperparameters import *
from reivajh06.model.layer_types import *


class Catssifier(nn.Module):

    @classmethod
    def from_resnet(cls, resnet_type:Literal["resnet18", "resnet34"], out_labels, name=None, freeze=True, device:Union[str | torch.device]=torch.device("cpu")):
        if resnet_type != "resnet18" and resnet_type != "resnet34":
            raise NameError(f"Resnet model {resnet_type} is not supported. Supported models are resnet18 and resnet34")

        catssifier = cls(f"{resnet_type} catssifier" if not name else name)
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT) \
            if resnet_type == "resnet18"\
            else models.resnet34(weights=ResNet34_Weights.DEFAULT)
        in_features = resnet.fc.in_features

        for layer in list(resnet.children())[:-1]:
            catssifier.add_layer(layer)

        if freeze: catssifier.requires_grad_(False)

        catssifier.flatten()
        catssifier.linear(in_features, out_labels)
        catssifier.to(device)

        catssifier._architecture["base"] = resnet_type
        catssifier._architecture["freeze"] = freeze
        catssifier._architecture["device"] = device.type if isinstance(device, torch.device) else device
        catssifier._architecture["out_labels"] = out_labels

        return catssifier

    def __init__(self, name="Catssifier"):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()
        self._name = name
        self._architecture = dict()
        self._architecture["name"] = self._name
        self._architecture["layers"] = list()
        self._architecture["classes"] = None

    def name(self, name):
        self._name = name
        self._architecture["name"] = self._name

    def get_name(self):
        return self._name

    def classes(self, class_names):
        self._architecture["classes"] = list(class_names) if class_names is not None else None
        return self

    def get_classes(self):
        return self._architecture.get("classes")

    def conv_block(self, conv_hyperparameters:ConvHyperparameters, function:ActivationFunction, maxpool_hyperparameters:MaxPoolHyperparameters):
        self.conv_hyperparameters(conv_hyperparameters)
        self.activation_function(function)
        self.maxpool_hyperparameters(maxpool_hyperparameters)
        return self


    def conv_hyperparameters(self, hyperparameters:ConvHyperparameters):
        self.conv(
            hyperparameters.type,
            hyperparameters.in_channels,
            hyperparameters.out_channels,
            hyperparameters.kernel_size,
            hyperparameters.stride,
            hyperparameters.padding
        )

        return self

    def maxpool_hyperparameters(self, hyperparameters:MaxPoolHyperparameters):
        self.maxpool(
            hyperparameters.type,
            hyperparameters.kernel_size,
            hyperparameters.stride,
            hyperparameters.padding
        )

        return self

    def conv(self, conv_type:ConvType, in_channels, out_channels, kernel_size, stride, padding):
        self._net.append(
            conv_type.value(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding
            )
        )

        self._register_layer(
            type=conv_type.name,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        return self

    def maxpool(self, pool_type:PoolType, kernel_size, stride, padding):
        self._net.append(
            pool_type.value(
                kernel_size,
                stride,
                padding
            )
        )

        self._register_layer(
            type=pool_type.name,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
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
        self._register_layer(
            type="linear",
            in_features=in_features,
            out_features=out_features
        )
        return self

    def activation_function(self, function_type=ActivationFunction.ReLU):
        self._net.append(function_type.value())
        self._register_layer(
            type=function_type.name,
        )
        return self

    def flatten(self):
        self._net.append(nn.Flatten())
        self._register_layer(
            type="flatten"
        )
        return self

    def dropout(self, probability=0.2):
        self._net.append(nn.Dropout(probability))
        self._register_layer(
            type="dropout",
            p=probability
        )
        return self

    def add_layer(self, layer:nn.Module):
        self._net.append(layer)
        return self

    def forward(self, x):
        return self._net(x)

    def _register_layer(self, **kwargs):
        layer = dict()

        for spec, value in kwargs.items():
            layer[spec] = value

        self._architecture["layers"].append(layer)

    def architecture(self):
        return self._architecture
