from torchvision.datasets import OxfordIIITPet
from torch.utils.data import Subset

def prepare_dataset():
    dataset = OxfordIIITPet(
        root="../datasets",
        target_types=("category", "binary-category"),
        download=True
    )

    #Cat label is defined as 0
    cat_indices = [i for i in range(len(dataset)) if dataset[i][1][1] == 0]

    cats = Subset(dataset, cat_indices)

    return cats