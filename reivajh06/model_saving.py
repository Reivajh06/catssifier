import json
import os
from pathlib import Path

import torch

from reivajh06.model.catssifier import Catssifier
from reivajh06.model.layer_types import *


def _obtain_layer_type(layer_type:type[Enum], loaded_model_type):
    try:
        return layer_type[loaded_model_type]

    except Exception:
        return None

def _from_transfer_learning(model_config, device="cpu"):
    base = model_config.get("base")
    out_labels = model_config.get("out_labels")
    name = model_config.get("name")
    freeze = model_config.get("freeze")

    model = Catssifier.from_resnet(base, out_labels, name, freeze, device)

    return model.classes(model_config.get("classes"))

def _output_labels(architecture):
    if architecture.get("out_labels") is not None:
        return architecture.get("out_labels")

    linear_layers = [layer for layer in architecture.get("layers") if layer.get("type") == "linear"]
    return linear_layers[-1].get("out_features") if linear_layers else None

def save_model(model:Catssifier, parent_directory="../temp/models"):
    parent = Path(parent_directory) / model.get_name()

    save_model_architecture(model, model.get_name(), parent)
    save_model_parameters(model, model.get_name(), parent)
    print(f"[INFO]: MODEL {model.get_name()} DETAILS SAVED ON {parent}")

def load_model(directory_name, parent_directory="../temp/models", device="cpu"):
    model = load_model_architecture(directory_name + ".json", Path(parent_directory) / directory_name, device)
    model = load_model_parameters(model, directory_name + ".pt", Path(parent_directory) / directory_name, device)

    print(f"[INFO]: MODEL {model.get_name()} LOADED FROM {Path(parent_directory) / directory_name} directory")
    return model

def save_model_architecture(model:Catssifier, filename=None, parent_directory="../temp/models"):
    architecture = model.architecture()
    classes = model.get_classes()

    if classes is not None and len(classes) != _output_labels(architecture):
        raise ValueError(f"MODEL {model.get_name()} HAS {_output_labels(architecture)} OUTPUTS BUT {len(classes)} CLASS NAMES")

    json_model = json.dumps(architecture, indent=2)

    if not os.path.exists(Path(parent_directory) / filename):
        os.makedirs(Path(parent_directory) / filename)

    filename = model.get_name() if not filename else filename

    with open(Path(parent_directory) / f"{filename}.json", mode='w') as fw:
        fw.write(json_model)

    print(f"[INFO]: MODEL ARCHITECTURE OF {model.get_name()} SAVED TO {Path(parent_directory) / f"{filename}.json"}")

def load_model_architecture(filename, parent_directory="../temp/models", device="cpu"):
    model_config: dict = json.load(open(Path(parent_directory) / filename))

    if model_config.get("base") is not None:
        return _from_transfer_learning(model_config, device)

    layers: list = model_config.get("layers")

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

    return model.classes(model_config.get("classes"))

def save_model_parameters(model:Catssifier, filename=None, parent_directory="../temp/models"):
    filename = model.get_name() if not filename else filename

    if not os.path.exists(Path(parent_directory) / filename):
        os.makedirs(Path(parent_directory) / filename)

    torch.save(model.state_dict(), Path(parent_directory) / f"{filename}.pt")
    print(f"[INFO]: MODEL PARAMETERS OF {model.get_name()} SAVED TO {Path(parent_directory) / f"{filename}.pt"}")

def load_model_parameters(model:Catssifier, filename, parent_directory="../temp/models", device="cpu"):
    model.to(device)

    model.load_state_dict(
        torch.load(
            Path(parent_directory) / filename,
            map_location=device,
            weights_only=True
        )
    )
    return model
