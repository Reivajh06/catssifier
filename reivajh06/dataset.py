from typing import Literal

from torch.utils.data import Subset, DataLoader, default_collate
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import transforms

_train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        (128, 128),
        scale=(0.75, 1.0),
        ratio=(0.85, 1.15)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.1,
        hue=0.02
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5)),
    transforms.RandomErasing(p=0.15,scale=(0.02, 0.10))
])

_test_transform = transforms.Compose(
    [transforms.Resize((128, 128)), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

def prepare_dataset(training_size=64, test_size=64, skip_dogs=True):
    train_data = OxfordIIITPet(
        root="../datasets",
        split="trainval",
        target_types=("category", "binary-category"),
        download=True,
        transform=_train_transform
    )

    test_data = OxfordIIITPet(
        root="../datasets",
        split="test",
        target_types=("category", "binary-category"),
        download=False,
        transform=_test_transform
    )

    print("[DATASET]: Downloaded dataset and normalized images")

    if skip_dogs:
        train_val_cat_indices = [i for i in range(len(train_data)) if train_data[i][1][1] == 0]
        test_cat_indices = [i for i in range(len(test_data)) if test_data[i][1][1] == 0]

        train = Subset(train_data, train_val_cat_indices)
        test = Subset(test_data, test_cat_indices)
        print("[DATASET]: Filtered dog images")

    else:
        train, test = train_data, test_data

    train_loaded = DataLoader(train, batch_size=training_size, shuffle=True, collate_fn=keep_breed)
    test_loaded = DataLoader(test, batch_size=test_size, shuffle=False, collate_fn=keep_breed)

    print("[DATASET]: Prepared training and test_data batches")
    print(f"[DATASET]: Train batch size {training_size}")
    print(f"[DATASET]: Test batch size {test_size}")

    for images, labels in train_loaded:
        print(f"[DATASET]: Training shape {images.shape}")
        break

    print("==========================")
    return train_loaded, test_loaded

def prepare_breed_dataset(breed:Literal["cat", "dog"]="cat", training_size=64, test_size=64):
    train_data = OxfordIIITPet(
        root="../datasets",
        split="trainval",
        target_types=("category", "binary-category"),
        download=True,
        transform=_train_transform
    )

    test_data = OxfordIIITPet(
        root="../datasets",
        split="test",
        target_types=("category", "binary-category"),
        download=False,
        transform=_test_transform
    )

    train_data_indices = [i for i in range(len(train_data)) if train_data[i][1][1] == (0 if breed == "cat" else 1)]
    test_cat_indices = [i for i in range(len(test_data)) if test_data[i][1][1] == (0 if breed == "cat" else 1)]

    train = Subset(train_data, train_data_indices)
    test = Subset(test_data, test_cat_indices)
    print(f"[DATASET]: Filtered {"dog" if breed == "cat" else "cat"} images")

    train_loaded = DataLoader(train, batch_size=training_size, shuffle=True, collate_fn=keep_breed)
    test_loaded = DataLoader(test, batch_size=test_size, shuffle=False, collate_fn=keep_breed)

    print("[DATASET]: Prepared training and test_data batches")
    print(f"[DATASET]: Train batch size {training_size}")
    print(f"[DATASET]: Test batch size {test_size}")

    for images, labels in train_loaded:
        print(f"[DATASET]: Training shape {images.shape}")
        break

    print("==========================")
    return train_loaded, test_loaded


def keep_breed(batch):
    images, (breeds, _) = default_collate(batch)
    return images, breeds