"""
Step 7: Evaluate the best EfficientNet-B0 checkpoint on the FER2013 TEST set.

The test set is used here for the first and final time.

Saves:
    reports/test_metrics.json
    reports/classification_report.csv
    reports/confusion_matrix.png

Run from the project root (after training has finished):
    python src/evaluate.py
"""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FERDataset, get_transforms, load_split_dataframe
from model import create_model
from utils import (
    CLASS_NAMES,
    PROJECT_ROOT,
    count_parameters,
    get_device,
    load_config,
)


def measure_inference_time(model, device, img_size, n_runs=100):
    """Average time (ms) for ONE 224x224 image through the model (no preprocessing)."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.inference_mode():
        for _ in range(10):  # warm-up
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return elapsed / n_runs * 1000


def main():
    cfg = load_config()
    device = get_device()
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = PROJECT_ROOT / "experiments" / cfg["experiment_name"] / "checkpoints" / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found. Run python src/train.py first.")

    # ---------- Load best checkpoint ----------
    ckpt = torch.load(ckpt_path, map_location=device)
    model = create_model(cfg["model"]["num_classes"], pretrained=False,
                         dropout=ckpt.get("dropout", cfg["model"]["dropout"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} "
          f"(val acc {ckpt['val_acc']:.4f}, val macro-F1 {ckpt['val_macro_f1']:.4f})")

    # ---------- Test data (no augmentation) ----------
    df = load_split_dataframe(cfg["data"]["split_csv"])
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    img_size = cfg["train"]["img_size"]
    loader = DataLoader(
        FERDataset(test_df, transform=get_transforms(train=False, img_size=img_size)),
        batch_size=64,
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    print(f"Test images: {len(test_df)}")

    # ---------- Predict every test image ----------
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="testing"):
            outputs = model(images.to(device, non_blocking=True))
            y_pred.extend(outputs.argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    # ---------- Metrics ----------
    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(reports_dir / "classification_report.csv")

    total_params, _ = count_parameters(model)
    inference_ms = measure_inference_time(model, device, img_size)

    metrics = {
        "test_accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(w_p),
        "weighted_recall": float(w_r),
        "weighted_f1": float(w_f1),
        "best_val_accuracy": float(ckpt["val_acc"]),
        "best_val_macro_f1": float(ckpt["val_macro_f1"]),
        "best_epoch": int(ckpt["epoch"]),
        "num_parameters": int(total_params),
        "avg_inference_time_ms_per_image": round(inference_ms, 3),
        "inference_device": str(device),
        "num_test_images": int(len(y_true)),
        "per_class_f1": {c: float(report[c]["f1-score"]) for c in CLASS_NAMES},
    }
    with open(reports_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # ---------- Confusion matrix (counts + row-normalised) ----------
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=axes[0], cbar=False)
    axes[0].set_title("Confusion matrix (counts)")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=axes[1], vmin=0, vmax=1, cbar=False)
    axes[1].set_title("Confusion matrix (normalised per true class)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---------- Print results table ----------
    print("\n============ FER2013 TEST RESULTS ============")
    print(f"{'Metric':<34}{'Result':>12}")
    print(f"{'Test accuracy':<34}{acc:>12.4f}")
    print(f"{'Macro precision':<34}{macro_p:>12.4f}")
    print(f"{'Macro recall':<34}{macro_r:>12.4f}")
    print(f"{'Macro F1-score':<34}{macro_f1:>12.4f}")
    print(f"{'Best validation accuracy':<34}{ckpt['val_acc']:>12.4f}")
    print(f"{'Number of parameters':<34}{total_params:>12,}")
    print(f"{'Avg inference time (ms/image)':<34}{inference_ms:>12.2f}")
    print("\nPer-class F1:")
    for c in CLASS_NAMES:
        print(f"  {c:<10}{report[c]['f1-score']:.4f}   (support {int(report[c]['support'])})")
    print(f"\nSaved to: {reports_dir}")


if __name__ == "__main__":
    main()
