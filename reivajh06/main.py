import torch

from catssifier import Catssifier
from dataset import prepare_dataset
from reivajh06.layers.conv import Conv

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.device("cuda")
        print("Set pytorch to cuda\n")

    print("==== Preparing dataset ====")
    test, train = prepare_dataset()

    catssifier = Catssifier()
    catssifier.criterion()
    catssifier.optimizer()
    catssifier.add_layer(Conv())
    catssifier.add_layer(Conv())



