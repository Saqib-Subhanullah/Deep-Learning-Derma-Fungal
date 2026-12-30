import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

SIZE = 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def tensor(image, size=SIZE):
    image = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), (size, size))
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return (pixels - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def digits():
    source = load_digits()
    images = [Image.fromarray(np.uint8(pixels * (255 / 16))) for pixels in source.images]
    labels = source.target
    groups = [sha256(image.tobytes()).hexdigest() for image in images]
    return images, labels, groups, [str(i) for i in range(10)]


def read_manifest(path):
    path = Path(path)
    root = path.parent.resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or not {"image", "label", "group"} <= rows[0].keys():
        raise ValueError("Manifest requires image,label,group columns and at least one row.")
    images, labels, groups, hashes = [], [], [], {}
    for row in rows:
        file = (root / row["image"]).resolve()
        label, group = row["label"].strip(), row["group"].strip()
        if not file.is_relative_to(root) or not label or not group:
            raise ValueError("Use in-directory image paths and nonempty labels and groups.")
        with Image.open(file) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        digest = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if digest in hashes:
            if hashes[digest] != (group, label):
                raise ValueError("Duplicate image crosses groups or labels. Reconcile the manifest.")
            continue
        hashes[digest] = group, label
        images.append(image)
        labels.append(label)
        groups.append(group)
    names = sorted(set(labels))
    if len(names) < 2:
        raise ValueError("At least two supported classes are required.")
    return images, np.array([names.index(label) for label in labels]), groups, names


def split(labels, groups, seed):
    # Six group-disjoint folds give approximately 67/17/17 percent.
    groups = np.asarray(groups)
    folds = [test for _, test in StratifiedGroupKFold(
        n_splits=6, shuffle=True, random_state=seed
    ).split(np.zeros(len(labels)), labels, groups)]
    train, validation, test = np.concatenate(folds[:4]), folds[4], folds[5]
    for partition in (train, validation, test):
        if set(labels[partition]) != set(labels):
            raise ValueError("Every split needs examples from every class. Gather more independent groups.")
    return train, validation, test


class Images(Dataset):
    def __init__(self, images, labels, indices, size):
        self.images, self.labels, self.indices, self.size = images, labels, indices, size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        return tensor(self.images[index], self.size), int(self.labels[index])

