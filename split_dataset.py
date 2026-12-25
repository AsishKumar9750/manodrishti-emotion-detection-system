"""
Step 3: Create the train / validation split.

- Reads the ORIGINAL train folder and splits it 90% train / 10% val (stratified).
- Adds the original test folder as split = "test" (unchanged, final testing only).
- Saves everything to data/metadata/split.csv  (columns: filepath,label,split)

No files are moved or copied. The split lives only in the CSV.

Run from the project root:
    python src/split_dataset.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ----------------------------- Configuration -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "fer2013"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
OUTPUT_CSV = METADATA_DIR / "split.csv"

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VAL_SIZE = 0.10
SEED = 42


def collect(split_name: str) -> pd.DataFrame:
    """Collect all image paths + labels from data/raw/fer2013/<split_name>/<class>/."""
    rows = []
    for cls in CLASSES:
        cls_dir = DATA_DIR / split_name / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing folder: {cls_dir}")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                # path relative to project root, with forward slashes
                rows.append({"filepath": p.relative_to(PROJECT_ROOT).as_posix(), "label": cls})
    return pd.DataFrame(rows)


def main():
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    train_all = collect("train")
    test_df = collect("test")
    print(f"Original train images: {len(train_all)}")
    print(f"Original test images : {len(test_df)}")

    # Stratified split: every emotion keeps the same 90/10 proportion
    train_df, val_df = train_test_split(
        train_all,
        test_size=VAL_SIZE,
        stratify=train_all["label"],
        random_state=SEED,
        shuffle=True,
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    split_df.to_csv(OUTPUT_CSV, index=False)

    # ---------------- Sanity checks ----------------
    assert split_df["filepath"].is_unique, "Duplicate file paths found!"
    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])
    assert not (train_paths & val_paths), "Overlap between train and val!"
    assert not (train_paths & test_paths), "Overlap between train and test!"
    assert not (val_paths & test_paths), "Overlap between val and test!"

    # ---------------- Report ----------------
    print("\nImages per split:")
    print(split_df["split"].value_counts().reindex(["train", "val", "test"]).to_string())

    print("\nImages per class and split:")
    table = pd.crosstab(split_df["label"], split_df["split"])[["train", "val", "test"]]
    print(table.to_string())

    print(f"\nSaved split file to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
