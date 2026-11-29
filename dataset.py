import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ("sky", "cloud", "occlusion")
PALETTE = np.asarray([[0, 0, 0], [128, 0, 0], [0, 128, 0]], dtype=np.uint8)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def decode_label(path, label_format="rgb"):
    with Image.open(path) as mask:
        if label_format == "index":
            label = np.asarray(mask)
            if label.ndim != 2 or not np.isin(label, [0, 1, 2]).all():
                raise ValueError("Index masks must be 2-D arrays with class IDs 0, 1, 2: " + str(path))
            return label.astype(np.uint8)
        rgb = np.asarray(mask.convert("RGB"))
    label = np.zeros(rgb.shape[:2], dtype=np.uint8)
    known = np.zeros(label.shape, dtype=bool)
    for class_id, color in enumerate(PALETTE):
        selected = (rgb == color).all(axis=-1)
        label[selected] = class_id
        known |= selected
    if not known.all():
        unexpected = np.unique(rgb[~known], axis=0)[:8].tolist()
        raise ValueError("Unexpected LOCDD label colors {} in {}".format(unexpected, path))
    return label


def augment_pair(image, label):
    if random.random() > 0.5:
        rotation = int(np.random.randint(2, 5))
        image, label = image.transpose(rotation), label.transpose(rotation)
        axis = int(np.random.randint(0, 2))
        image, label = image.transpose(axis), label.transpose(axis)
    elif random.random() > 0.5:
        angle = int(np.random.randint(-20, 20))
        image, label = image.rotate(angle), label.rotate(angle)
    return image, label


class LOCDD(Dataset):
    def __init__(self, root, split="train", augment=False, label_format="rgb", sort_files=False):
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.augment = augment
        self.label_format = label_format
        image_dir, label_dir = self.root / split / "images", self.root / split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError("Expected {}/{}/images and labels".format(self.root, split))
        names = [name for name in os.listdir(str(image_dir))
                 if (image_dir / name).is_file() and Path(name).suffix.lower() in IMAGE_EXTENSIONS]
        if sort_files:
            names.sort()
        if not names:
            raise ValueError("No images found in " + str(image_dir))
        label_files = {}
        for path in label_dir.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                if path.stem in label_files:
                    raise ValueError("Multiple masks share the filename stem: " + path.stem)
                label_files[path.stem] = path
        self.pairs = []
        for name in names:
            label = label_files.get(Path(name).stem)
            if label is None:
                raise FileNotFoundError("No corresponding mask for " + name)
            self.pairs.append((image_dir / name, label))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, label_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        label = Image.fromarray(decode_label(label_path, self.label_format))
        if image.size != (512, 512) or label.size != image.size:
            raise ValueError("LOCDD images and masks must both be 512x512: " + image_path.name)
        if self.augment:
            image, label = augment_pair(image, label)
        image = torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1).copy())
        label = torch.from_numpy(np.array(label, dtype=np.int64))
        return {"image": image, "label": label, "name": image_path.name}


def seed_worker(worker_id):
    value = torch.initial_seed() % (2 ** 32)
    random.seed(value)
    np.random.seed(value)
