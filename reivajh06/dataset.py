from typing import Literal

import torchvision
from reivajh06.visualization.dataset_images import show_images
from torch.utils.data import Subset, DataLoader, default_collate
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import transforms

_train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        (224, 224),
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
    [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

def prepare_species_dataset(training_size=64, test_size=64, messages=False):
    train_data = OxfordIIITPet(
        root="../datasets",
        split="trainval",
        target_types="binary-category",
        download=True,
        transform=_train_transform
    )

    test_data = OxfordIIITPet(
        root="../datasets",
        split="test",
        target_types="binary-category",
        download=False,
        transform=_test_transform
    )

    train_data.classes = ["cat", "dog"]
    test_data.classes = ["cat", "dog"]

    train_loaded = DataLoader(train_data, batch_size=training_size, shuffle=True)
    test_loaded = DataLoader(test_data, batch_size=test_size, shuffle=False)

    if messages:
        print("[DATASET]: Prepared training and test_data batches")
        print(f"[DATASET]: Train batch size {training_size}")
        print(f"[DATASET]: Test batch size {test_size}")

        for images, labels in train_loaded:
            print(f"[DATASET]: Training shape {images.shape}")
            break

        print("[DATASET] FINISHED DATASET PREPARATION")

    return train_loaded, test_loaded

def prepare_breed_dataset(species:Literal["cat", "dog"]= "cat", training_size=64, test_size=64, messages=False, view=False):
    if messages: print("[DATASET] PREPARING DATASET")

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

    train_data_indices = [i for i in range(len(train_data)) if train_data[i][1][1] == (0 if species == "cat" else 1)]
    test_cat_indices = [i for i in range(len(test_data)) if test_data[i][1][1] == (0 if species == "cat" else 1)]

    breed_labels = sorted({train_data._labels[i] for i in train_data_indices})
    breed_to_idx = {label: index for index, label in enumerate(breed_labels)}
    breed_names = [train_data.classes[label] for label in breed_labels]
    train_data.transforms.target_transform = lambda target: (breed_to_idx[target[0]], target[1])
    test_data.transforms.target_transform = train_data.transforms.target_transform

    for data in (train_data, test_data):
        data.classes = list(breed_names)
        data.class_to_idx = {name: index for index, name in enumerate(breed_names)}

    train = Subset(train_data, train_data_indices)
    test = Subset(test_data, test_cat_indices)

    if messages: print(f"[DATASET]: Filtered {"dog" if species == "cat" else "cat"} images")

    train_loaded = DataLoader(train, batch_size=training_size, shuffle=True, collate_fn=keep_breed)
    test_loaded = DataLoader(test, batch_size=test_size, shuffle=False, collate_fn=keep_breed)

    if messages:
        print("[DATASET]: Prepared training and test_data batches")
        print(f"[DATASET]: Train batch size {training_size}")
        print(f"[DATASET]: Test batch size {test_size}")

        for images, labels in train_loaded:
            print(f"[DATASET]: Training shape {images.shape}")
            break

        print("[DATASET] FINISHED DATASET PREPARATION")

    if view:
        inputs, classes = next(iter(train_loaded))
        out = torchvision.utils.make_grid(inputs)
        class_names = train_loaded.dataset.dataset.classes
        show_images(out, title=[class_names[label.item()] for label in classes])

    return train_loaded, test_loaded


def keep_breed(batch):
    images, (breeds, _) = default_collate(batch)
    return images, breeds
