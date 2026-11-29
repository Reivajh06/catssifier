from mpmath.identification import transforms
from torch.utils.data import Subset, DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import transforms
from torch.utils.data import Subset, DataLoader, default_collate


def prepare_dataset(training_size=64, test_size=64):
    transform = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(), transforms.Normalize((0.5,),(0.5,))])

    trainval = OxfordIIITPet(
        root="../datasets",
        split="trainval",
        target_types=("category", "binary-category"),
        download=True,
        transform=transform
    )

    test = OxfordIIITPet(
        root="../datasets",
        split="test",
        target_types=("category", "binary-category"),
        download=False,
        transform=transform
    )

    print("[DATASET]: Downloaded dataset and normalized images")

    #Cat label is defined as 0
    trainval_cat_indices = [i for i in range(len(trainval)) if trainval[i][1][1] == 0]
    test_cat_indices = [i for i in range(len(test)) if test[i][1][1] == 0]

    train_cats = Subset(trainval, trainval_cat_indices)
    test_cats = Subset(test, test_cat_indices)
    print("[DATASET]: Filtered dog images")

    train_loaded = DataLoader(train_cats, batch_size=training_size, shuffle=True, collate_fn=keep_breed)
    test_loaded = DataLoader(test_cats, batch_size=test_size, shuffle=False, collate_fn=keep_breed)

    print("[DATASET]: Prepared training and test batches")
    print(f"[DATASET]: Number of training images {training_size}")
    print(f"[DATASET]: Number of test images {test_size}")

    for images, labels in train_loaded:
        print(f"[DATASET]: Training shape {images.shape}")
        break

    print("==========================")
    return train_loaded, test_loaded

def keep_breed(batch):
    images, (breeds, _) = default_collate(batch)
    return images, breeds