"""
Shared helpers used by train.py, evaluate.py and webcam_predict.py.

IMPORTANT: CLASS_NAMES follows the label order from the project PDF
(0=angry, 1=disgust, 2=fear, 3=happy, 4=sad, 5=surprise, 6=neutral).
It is NOT alphabetical. Use this list everywhere (training, evaluation,
webcam) so that label indices always mean the same thing.
"""

import logging
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "experiments" / "efficientnet_b0" / "config.yaml"

CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}

# ImageNet statistics (required by the pretrained EfficientNet-B0)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model) -> tuple:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def setup_logger(log_file: Path, name: str = "fer") -> logging.Logger:
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def plot_curves(history, reports_dir: Path):
    """history: pandas DataFrame with epoch, phase, train/val loss and acc."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    phase2 = history.loc[history["phase"] == 2, "epoch"]
    switch_epoch = int(phase2.min()) if len(phase2) else None

    for metric, title, fname in [
        ("loss", "Loss", "loss_curve.png"),
        ("acc", "Accuracy", "accuracy_curve.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(history["epoch"], history[f"train_{metric}"], marker="o", label="train")
        ax.plot(history["epoch"], history[f"val_{metric}"], marker="o", label="validation")
        if switch_epoch is not None and switch_epoch > history["epoch"].min():
            ax.axvline(switch_epoch - 0.5, color="gray", linestyle="--", label="start fine-tuning")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"Training and validation {title.lower()}")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(reports_dir / fname, dpi=150)
        plt.close(fig)
