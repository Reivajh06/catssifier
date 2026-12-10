import json
import os

import torch

from reivajh06.model.catssifier import Catssifier
from reivajh06.model.layer_types import *

def save_model_architecture(model:Catssifier, name=None, parent_directory="../resources/models"):
    architecture = model.architecture()
    json_model = json.dumps(architecture, indent=2)

    if not os.path.exists(parent_directory):
        os.makedirs(parent_directory)

    filename = model.get_name() if not name else name

    with open(parent_directory + "/" + filename + ".json", mode='w') as fw:
        fw.write(json_model)

    print(f"[INFO]: MODEL ARCHITECTURE OF {model.get_name()} SAVED TO {parent_directory + filename + ".json"}")

def save_model_parameters(model:Catssifier, parent_directory="../resources/models/"):
    torch.save(model.state_dict(), parent_directory + model.get_name() + ".pt")
    print(f"[INFO]: MODEL PARAMETERS OF {model.get_name()} SAVED TO {parent_directory + model.get_name() + ".pt"}")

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

def load_model(path):
    model = Catssifier()
    model_config:dict = json.load(open(path))

    layers:list = model_config.get("layers")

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

def _obtain_layer_type(layer_type:type[Enum], loaded_model_type):
    try:
        return layer_type[loaded_model_type]

    except Exception:
        return None
