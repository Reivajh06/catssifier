import json

import torch

from reivajh06.catssifier import Catssifier


def save_model(model:Catssifier, parent_directory="../resources/models/", save_parameters=False):
    architecture = model.architecture()
    json_model = json.dumps(architecture, indent=2)

    with open(parent_directory + model.get_name() + ".json", mode='w') as fw:
        fw.write(json_model)

    if save_parameters:
        torch.save(model.state_dict(), parent_directory + model.get_name() + ".pt")