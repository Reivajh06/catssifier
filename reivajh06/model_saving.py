import json

import torch

from reivajh06.catssifier import Catssifier


def save_model_architecture(model:Catssifier, parent_directory="../resources/models/"):
    architecture = model.architecture()
    json_model = json.dumps(architecture, indent=2)

    with open(parent_directory + model.get_name() + ".json", mode='w') as fw:
        fw.write(json_model)

    print(f"[INFO]: MODEL ARCHITECTURE OF {model.get_name()} SAVED TO {parent_directory + model.get_name() + ".json"}")

def save_model_parameters(model:Catssifier, parent_directory="../resources/models/"):
    torch.save(model.state_dict(), parent_directory + model.get_name() + ".pt")
    print(f"[INFO]: MODEL PARAMETERS OF {model.get_name()} SAVED TO {parent_directory + model.get_name() + ".pt"}")