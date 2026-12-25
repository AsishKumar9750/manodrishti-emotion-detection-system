"""
Step 4: Dataset class + image transformations.

Reads data/metadata/split.csv and returns (image_tensor, label) pairs.
Grayscale 48x48 images are converted to 3-channel RGB and resized to 224x224
because EfficientNet-B0 expects 3-channel input.

Imported by train.py and evaluate.py.
Quick self-test:  python src/dataset.py
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
    load_config,
)


def get_transforms(train: bool, img_size: int = 224, rotation_degrees: int = 10):
    """Train: augmentation. Val/test (and webcam): NO random transforms."""
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(rotation_degrees),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class FERDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["filepath"].tolist()
        self.labels = [CLASS_TO_IDX[l] for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # convert("RGB") copies the single gray channel into 3 channels
        img = Image.open(PROJECT_ROOT / self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def load_split_dataframe(split_csv) -> pd.DataFrame:
    path = PROJECT_ROOT / split_csv
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python src/split_dataset.py first.")
    return pd.read_csv(path)


def compute_class_weights(train_df: pd.DataFrame) -> torch.Tensor:
    """Inverse-frequency weights (ordered as CLASS_NAMES) for weighted cross-entropy."""
    counts = train_df["label"].value_counts()
    counts = np.array([counts[c] for c in CLASS_NAMES], dtype=np.float64)
    weights = counts.sum() / (len(CLASS_NAMES) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(cfg: dict):
    """Returns dict with 'train', 'val', 'test' loaders and the train dataframe."""
    t = cfg["train"]
    df = load_split_dataframe(cfg["data"]["split_csv"])
    dfs = {s: df[df["split"] == s].reset_index(drop=True) for s in ["train", "val", "test"]}

    loaders = {}
    for s, d in dfs.items():
        ds = FERDataset(
            d,
            transform=get_transforms(
                train=(s == "train"),
                img_size=t["img_size"],
                rotation_degrees=t["rotation_degrees"],
            ),
        )
        loaders[s] = DataLoader(
            ds,
            batch_size=t["batch_size"],
            shuffle=(s == "train"),
            num_workers=t["num_workers"],
            pin_memory=torch.cuda.is_available(),
            persistent_workers=t["num_workers"] > 0,
            drop_last=False,
        )
    return loaders, dfs["train"]


if __name__ == "__main__":
    cfg = load_config()
    loaders, train_df = get_dataloaders(cfg)
    for name, loader in loaders.items():
        print(f"{name:<5}: {len(loader.dataset)} images, {len(loader)} batches")
    x, y = next(iter(loaders["train"]))
    print("Batch images:", tuple(x.shape), "| labels:", tuple(y.shape))
    print("Pixel range after normalize:", float(x.min()), "to", float(x.max()))
    print("Class weights:", dict(zip(CLASS_NAMES, compute_class_weights(train_df).tolist())))
