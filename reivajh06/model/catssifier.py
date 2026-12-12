from typing import Union, Literal

import torch
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet34_Weights

from reivajh06.model.hyperparameters import *
from reivajh06.model.layer_types import *


class Catssifier(nn.Module):

    @classmethod
    def from_resnet(cls, resnet_type:Literal["resnet18", "resnet34"], out_labels=None, name=None, freeze=True, device:Union[str | torch.device]=torch.device("cpu")):
        if resnet_type != "resnet18" and resnet_type != "resnet34":
            raise NameError(f"Resnet model {resnet_type} is not supported. Supported models are resnet18 and resnet34")

        catssifier = cls(f"{resnet_type} catssifier" if not name else name)
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT) \
            if resnet_type == "resnet18"\
            else models.resnet34(weights=ResNet34_Weights.DEFAULT)
        in_features = resnet.fc.in_features

        for layer in list(resnet.children())[:-1]:
            catssifier.add_layer(layer)

        if freeze:
            catssifier.requires_grad_(False)

        catssifier.flatten()
        catssifier._features = in_features
        if out_labels is not None:
            catssifier.linear(in_features, out_labels)
        catssifier.to(device)

        catssifier._architecture["base"] = resnet_type
        catssifier._architecture["freeze"] = freeze
        catssifier._architecture["device"] = device.type if isinstance(device, torch.device) else device
        catssifier._architecture["out_labels"] = out_labels

        return catssifier

    def __init__(self, name="Catssifier", img_shape=(3, 224, 224)):
        super(Catssifier, self).__init__()
        self._net = nn.Sequential()
        self._name = name
        self._out_channel = img_shape[0]
        self._xdim = img_shape[1]
        self._ydim = img_shape[2]
        self._features = None

        self._architecture = dict()
        self._architecture["name"] = self._name
        self._architecture["layers"] = list()
        self._architecture["classes"] = None

    def _device(self):
        param = next(self.parameters(), None)
        return param.device if param is not None else torch.device("cpu")

    def name(self, name):
        self._name = name
        self._architecture["name"] = self._name
        return self

    def get_name(self):
        return self._name

    def classes(self, class_names):
        if class_names is None:
            self._architecture["classes"] = None
            return self

        class_names = list(class_names)
        num_classes = len(class_names)
        self._architecture["classes"] = class_names

        if len(self._net) > 0 and isinstance(self._net[-1], nn.Linear):
            if self._net[-1].out_features != num_classes:
                in_features = self._net[-1].in_features
                self._net[-1] = nn.Linear(in_features, num_classes, device=self._device())

                for layer in reversed(self._architecture["layers"]):
                    if layer.get("type") == "linear":
                        layer["out_features"] = num_classes
                        break

            self._features = num_classes

        else:
            in_features = self._features if self._features is not None else self._out_channel * self._xdim * self._ydim
            self.linear(in_features, num_classes)

        if "out_labels" in self._architecture:
            self._architecture["out_labels"] = num_classes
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
            hyperparameters.out_channels,
            hyperparameters.kernel_size,
            hyperparameters.stride,
            hyperparameters.padding,
            hyperparameters.in_channels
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

    def conv(self, conv_type:ConvType, out_channels, kernel_size, stride, padding, in_channels=None):
        if not in_channels:
            in_channels = self._out_channel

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

        self._out_channel = out_channels
        self._xdim = (self._xdim + 2 * padding - kernel_size) // stride + 1
        self._ydim = (self._ydim + 2 * padding - kernel_size) // stride + 1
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

        self._xdim = (self._xdim + 2 * padding - kernel_size) // stride + 1
        self._ydim = (self._ydim + 2 * padding - kernel_size) // stride + 1
        return self

    def linear(self, in_features, out_features=None):
        """
        Add a Linear layer. Call as `.linear(in_features, out_features)` or
        `.linear(out_features)` to infer `in_features` automatically after `.flatten()`.
        """
        if out_features is None:
            out_features = in_features
            in_features = self._features if self._features is not None else self._out_channel * self._xdim * self._ydim

        self._net.append(nn.Linear(int(in_features), int(out_features), device=self._device()))
        self._register_layer(
            type="linear",
            in_features=int(in_features),
            out_features=int(out_features)
        )
        self._features = int(out_features)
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
        self._features = self._out_channel * self._xdim * self._ydim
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
