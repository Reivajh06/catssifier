import hashlib
import json
import tarfile
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision.datasets.utils import download_url

from reivajh06.dataset import TRAIN_TRANSFORM, keep_breed, prepare_breed_dataset

CAT_REPOSITORY = "Aml-Hassan-Abd-El-hamid/datasets"
CAT_FOLDER = "cat dataset"
DOG_ARCHIVE = "https://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
DOG_FOLDERS = {
    "American Pit Bull Terrier": "n02093428-American_Staffordshire_terrier",
    "Basset Hound": "n02088238-basset",
    "Beagle": "n02088364-beagle",
    "Boxer": "n02108089-boxer",
    "Chihuahua": "n02085620-Chihuahua",
    "English Cocker Spaniel": "n02102318-cocker_spaniel",
    "English Setter": "n02100735-English_setter",
    "German Shorthaired": "n02100236-German_short-haired_pointer",
    "Great Pyrenees": "n02111500-Great_Pyrenees",
    "Japanese Chin": "n02085782-Japanese_spaniel",
    "Keeshond": "n02112350-keeshond",
    "Leonberger": "n02111129-Leonberg",
    "Miniature Pinscher": "n02107312-miniature_pinscher",
    "Newfoundland": "n02111277-Newfoundland",
    "Pomeranian": "n02112018-Pomeranian",
    "Pug": "n02110958-pug",
    "Saint Bernard": "n02109525-Saint_Bernard",
    "Samoyed": "n02111889-Samoyed",
    "Scottish Terrier": "n02097298-Scotch_terrier",
    "Staffordshire Bull Terrier": "n02093256-Staffordshire_bullterrier",
    "Wheaten Terrier": "n02098105-soft-coated_wheaten_terrier",
    "Yorkshire Terrier": "n02094433-Yorkshire_terrier",
}
SPECIES_ID = {"cat": 0, "dog": 1}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ExternalBreedImages(Dataset):

    def __init__(self, samples, species_id, transform=None):
        self.samples = samples
        self.species_id = species_id
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return (self.transform(image) if self.transform else image), (label, self.species_id)


def _is_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def _download_cats(destination, breeds, messages=False):
    marker = destination / ".complete"
    if marker.exists():
        return

    with urllib.request.urlopen(f"https://api.github.com/repos/{CAT_REPOSITORY}/git/trees/main?recursive=1") as response:
        tree = json.load(response)["tree"]

    files = []
    for entry in tree:
        parts = entry["path"].split("/")
        if (entry["type"] == "blob" and len(parts) == 4 and parts[0] == CAT_FOLDER and parts[2] in breeds
                and Path(parts[3]).suffix.lower() in IMAGE_SUFFIXES):
            files.append((entry["path"], destination / parts[2] / f"{parts[1]}_{parts[3]}"))

    def fetch(item):
        source, target = item
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        url = f"https://raw.githubusercontent.com/{CAT_REPOSITORY}/main/{urllib.parse.quote(source)}"
        urllib.request.urlretrieve(url, partial)
        if _is_image(partial):
            partial.replace(target)
        else:
            partial.unlink()

    if messages:
        print(f"[DATASET]: Downloading {len(files)} cat images from github.com/{CAT_REPOSITORY} into {destination}")
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(fetch, files))
    marker.touch()


def _download_dogs(destination, folders, messages=False):
    marker = destination / ".complete"
    if marker.exists():
        return

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "images.tar"
    if not archive.exists():
        if messages:
            print(f"[DATASET]: Downloading Stanford Dogs (about 800 MB) into {destination}")
        download_url(DOG_ARCHIVE, str(destination), "images.tar.part")
        (destination / "images.tar.part").replace(archive)

    with tarfile.open(archive) as tar:
        members = [member for member in tar.getmembers()
                   if len(parts := member.name.split("/")) == 3 and parts[1] in folders]
        tar.extractall(destination, members=members, filter="data")
    archive.unlink()
    marker.touch()


def _external_samples(species, classes, root, messages=False):
    indices = {name: index for index, name in enumerate(classes)}
    if species == "cat":
        folder = root / "merged" / "cats"
        _download_cats(folder, set(indices), messages=messages)
        sources = {name: folder / name for name in indices}
    else:
        folder = root / "merged" / "stanford-dogs"
        mapping = {name: DOG_FOLDERS[name] for name in indices if name in DOG_FOLDERS}
        _download_dogs(folder, set(mapping.values()), messages=messages)
        sources = {name: folder / "Images" / subfolder for name, subfolder in mapping.items()}

    return [(path, indices[name])
            for name, directory in sources.items() if directory.is_dir()
            for path in sorted(directory.iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES]


def _file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _dedupe_samples(samples, oxford_subsets):
    """Drop external samples that duplicate Oxford train/test images or each other."""
    seen = {
        _file_md5(subset.dataset._images[index])
        for subset in oxford_subsets
        for index in subset.indices
    }
    unique = []
    for path, label in samples:
        digest = _file_md5(path)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append((path, label))
    return unique


def prepare_merged_breed_dataset(species: Literal["cat", "dog"] = "cat", training_size=64, test_size=64, root="../datasets", messages=False):
    oxford_train_loader, test_loader = prepare_breed_dataset(species, training_size, test_size, messages=messages)
    oxford_train = oxford_train_loader.dataset
    oxford_test = test_loader.dataset
    classes = oxford_train.dataset.classes

    raw_samples = _external_samples(species, classes, Path(root), messages=messages)
    samples = _dedupe_samples(raw_samples, (oxford_train, oxford_test))
    dropped = len(raw_samples) - len(samples)
    external = ExternalBreedImages(samples, SPECIES_ID[species], TRAIN_TRANSFORM)
    merged = ConcatDataset([oxford_train, external])
    merged.classes = classes

    if messages:
        counts = Counter(label for _, label in samples)
        oxford_only = [name for index, name in enumerate(classes) if counts[index] == 0]
        print(f"[DATASET]: Dropped {dropped} duplicate external {species} images (including any Oxford test/train overlap)")
        print(f"[DATASET]: Merged {len(oxford_train)} Oxford and {len(external)} unique external {species} training images")
        print(f"[DATASET]: Breeds without external images: {', '.join(oxford_only) or 'none'}")
        print(f"[DATASET]: Test set unchanged: {len(oxford_test)} Oxford images")

    train_loader = DataLoader(merged, batch_size=training_size, shuffle=True, collate_fn=keep_breed)
    return train_loader, test_loader
