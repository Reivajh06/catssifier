import json
import os

import torch

from reivajh06.model.catssifier import Catssifier
from reivajh06.model.layer_types import *


def _obtain_layer_type(layer_type:type[Enum], loaded_model_type):
    try:
        return layer_type[loaded_model_type]

    except Exception:
        return None

def _from_transfer_learning(model_config):
    base = model_config.get("base")
    out_labels = model_config.get("out_labels")
    name = model_config.get("name")
    freeze = model_config.get("freeze")
    device = model_config.get("device")

    return Catssifier.from_resnet18(out_labels, name, freeze, device) \
        if base == "resnet18"\
        else Catssifier.from_resnet34(out_labels, name, freeze, device)


def save_model(model:Catssifier, architecture_filename=None, parameters_filename=None, parent_directory="../temp/models"):
    if architecture_filename is None:
        architecture_filename = model.get_name()

    if parameters_filename is None:
        parameters_filename = model.get_name()

    save_model_architecture(model, architecture_filename, parent_directory + "/" + model.get_name())
    save_model_parameters(model, parameters_filename, parent_directory + "/" + model.get_name())
    print(f"[INFO]: MODEL {model.get_name()} DETAILS SAVED ON {parent_directory + "/" + model.get_name()}")

def save_model_architecture(model:Catssifier, filename=None, parent_directory="../temp/models"):
    architecture = model.architecture()
    json_model = json.dumps(architecture, indent=2)

    if not os.path.exists(parent_directory):
        os.makedirs(parent_directory)

    filename = model.get_name() if not filename else filename

    with open(parent_directory + "/" + filename + ".json", mode='w') as fw:
        fw.write(json_model)

    print(f"[INFO]: MODEL ARCHITECTURE OF {model.get_name()} SAVED TO {parent_directory + filename + ".json"}")

def save_model_parameters(model:Catssifier, filename=None, parent_directory="../temp/models"):
    filename = model.get_name() if not filename else filename

    torch.save(model.state_dict(), parent_directory + "/" + filename + ".pt")
    print(f"[INFO]: MODEL PARAMETERS OF {model.get_name()} SAVED TO {parent_directory + filename + ".pt"}")

def load_model_parameters(model:Catssifier, path, device="cpu"):
    model.to(device)
    model.load_state_dict(
        torch.load(
            path,
            map_location=device,
            weights_only=True
        )
    )

    return model

def load_model_architecture(path):
    model_config:dict = json.load(open(path))

    if model_config.get("base") is not None:
        return _from_transfer_learning(model_config)

    layers:list = model_config.get("layers")

    model = Catssifier()

    model.name(model_config.get("name"))

    for layer in layers:
        print(layer)
        layer_type = layer.get("type")

        if layer_type == "linear":
            model.linear(
                in_features=int(layer.get("in_features")),
                out_features=int(layer.get("out_features"))
            )

        elif layer_type == "flatten":
            model.flatten()

        elif layer_type == "dropout":
            model.dropout(layer.get("p"))

        elif _obtain_layer_type(ConvType, layer_type) is not None:
            model.conv(
                ConvType[layer_type],
                in_channels=int(layer.get("in_channels")),
                out_channels=int(layer.get("out_channels")),
                kernel_size=int(layer.get("kernel_size")),
                stride=int(layer.get("stride")),
                padding=int(layer.get("padding"))
            )

        elif _obtain_layer_type(PoolType, layer_type) is not None:
            model.maxpool(
                PoolType[layer_type],
                kernel_size=int(layer.get("kernel_size")),
                stride=int(layer.get("stride")),
                padding=int(layer.get("padding"))
            )

        elif _obtain_layer_type(ActivationFunction, layer_type) is not None:
            model.activation_function(ActivationFunction[layer_type])

    return model
