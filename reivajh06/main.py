import torch

from catssifier import Catssifier
from dataset import prepare_dataset
from reivajh06.conv import Conv
from reivajh06.pool import Pool

if __name__ == "__main__":

    if torch.cuda.is_available():
        torch.device("cuda")
        print("Set pytorch to cuda\n")

    print("==== Preparing dataset ====")
    test, train = prepare_dataset()

    catssifier = (
        Catssifier()
        .conv(Conv.D1, 2, 3, 16, 3, 1)
        .relu()
        .maxpool(Pool.D2, 2, 3, 1)
    )


