"""
Step 2: Analyze the FER2013 dataset.

Checks: number of images, images per class, image dimensions/modes,
corrupted files, class imbalance. Saves:
    reports/class_distribution.png
    reports/sample_images.png
    reports/dataset_summary.json

Run from the project root:
    python src/analyze_dataset.py
"""

import json
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to file, no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

# ----------------------------- Configuration -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "fer2013"
REPORTS_DIR = PROJECT_ROOT / "reports"

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
SPLITS = ["train", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 42


def list_images(folder: Path):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def check_image(path: Path):
    """Return (ok, size, mode). ok=False means the file is corrupted."""
    try:
        with Image.open(path) as img:
            img.verify()  # detects truncated/corrupted files
        with Image.open(path) as img:  # verify() invalidates the handle, reopen
            return True, img.size, img.mode
    except Exception:
        return False, None, None


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    counts = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    size_counter = Counter()
    mode_counter = Counter()
    corrupted = []

    # ---------------- Scan every image ----------------
    for split in SPLITS:
        for cls in CLASSES:
            cls_dir = DATA_DIR / split / cls
            if not cls_dir.exists():
                print(f"[WARNING] Missing folder: {cls_dir}")
                continue
            for img_path in tqdm(list_images(cls_dir), desc=f"{split}/{cls}", leave=False):
                ok, size, mode = check_image(img_path)
                if not ok:
                    corrupted.append(str(img_path.relative_to(PROJECT_ROOT).as_posix()))
                    continue
                counts[split][cls] += 1
                size_counter[f"{size[0]}x{size[1]}"] += 1
                mode_counter[mode] += 1

    # ---------------- Summary numbers ----------------
    totals = {s: sum(counts[s].values()) for s in SPLITS}
    total_images = sum(totals.values())

    train_counts = counts["train"]
    non_zero = [v for v in train_counts.values() if v > 0]
    majority_cls = max(train_counts, key=train_counts.get)
    minority_cls = min(train_counts, key=train_counts.get)
    imbalance_ratio = round(max(non_zero) / min(non_zero), 2) if non_zero else None

    summary = {
        "total_images": total_images,
        "images_per_split": totals,
        "images_per_class": counts,
        "image_sizes": dict(size_counter),
        "image_modes": dict(mode_counter),
        "num_corrupted_files": len(corrupted),
        "corrupted_files": corrupted,
        "class_imbalance": {
            "majority_class": majority_cls,
            "minority_class": minority_cls,
            "ratio_majority_to_minority": imbalance_ratio,
        },
    }

    with open(REPORTS_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # ---------------- Console report ----------------
    print("\n========== DATASET SUMMARY ==========")
    print(f"Total images : {total_images}")
    for s in SPLITS:
        print(f"  {s:<5}: {totals[s]}")
    print("\nImages per class:")
    print(f"  {'class':<10}{'train':>8}{'test':>8}")
    for cls in CLASSES:
        print(f"  {cls:<10}{counts['train'][cls]:>8}{counts['test'][cls]:>8}")
    print(f"\nImage sizes  : {dict(size_counter)}")
    print(f"Image modes  : {dict(mode_counter)}")
    print(f"Corrupted    : {len(corrupted)}")
    print(f"Imbalance    : '{majority_cls}' has {imbalance_ratio}x more images "
          f"than '{minority_cls}' (train)")

    # ---------------- Plot: class distribution ----------------
    x = np.arange(len(CLASSES))
    width = 0.4
    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, [counts["train"][c] for c in CLASSES], width, label="train")
    bars2 = ax.bar(x + width / 2, [counts["test"][c] for c in CLASSES], width, label="test")
    ax.bar_label(bars1, fontsize=8)
    ax.bar_label(bars2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("Number of images")
    ax.set_title("FER2013 class distribution")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # ---------------- Plot: sample images (random, 1 row per class) ----------------
    random.seed(SEED)
    n_samples = 6
    fig, axes = plt.subplots(len(CLASSES), n_samples, figsize=(n_samples * 1.6, len(CLASSES) * 1.7))
    for r, cls in enumerate(CLASSES):
        imgs = list_images(DATA_DIR / "train" / cls)
        picks = random.sample(imgs, min(n_samples, len(imgs)))
        for c in range(n_samples):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(picks):
                ax.imshow(Image.open(picks[c]).convert("L"), cmap="gray")
            if c == 0:
                ax.set_title(cls, fontsize=10, loc="left")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "sample_images.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved reports to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
