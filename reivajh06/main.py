from dataset import prepare_dataset
import torch

from reivajh06.catssifier import Catssifier

if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.device("cuda")
        print("Set pytorch to cuda")

    print("==== Preparing dataset ====")
    test, train = prepare_dataset()



