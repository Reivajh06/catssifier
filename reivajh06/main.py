import torch
from torch import nn

from catssifier import Catssifier
from dataset import prepare_dataset
from reivajh06.conv import Conv
from reivajh06.pool import Pool
import torch.optim as optim

if __name__ == "__main__":

    if torch.cuda.is_available():
        torch.device("cuda")
        print("Set pytorch to cuda\n")

    print("==== Preparing dataset ====")
    train, test = prepare_dataset()

    model = (
        Catssifier()
        .conv(Conv.D2, 3, 16, 3, 1, 1)
        .relu()
        .maxpool(Pool.D2, 2, 2, 0)
        .conv(Conv.D2, 16, 32, 3, 1, 1)
        .relu()
        .maxpool(Pool.D2, 2, 2, 0)
        .conv(Conv.D2, 32, 64, 3, 1, 1)
        .relu()
        .maxpool(Pool.D2, 2, 2, 0)
        .flatten()
        .linear(64 * 16 * 16, 128)
        .relu()
        .linear(128, 37)
    )

    model.fit(train, nn.CrossEntropyLoss, optim.Adam)


