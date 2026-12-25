"""
OPTIONAL: measure accuracy on the labelled webcam images captured with
capture_webcam_images.py (data/webcam_test/<emotion>/*.png).

These crops are already faces, so no face detection is repeated here.
They get exactly the same preprocessing as the FER2013 test set.

Saves:
    reports/webcam_metrics.json
    reports/webcam_confusion_matrix.png

Run from the project root:
    python src/evaluate_webcam.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset import get_transforms
from utils import CLASS_NAMES, PROJECT_ROOT, get_device, load_config
from webcam_predict import load_model

DATA_DIR = PROJECT_ROOT / "data" / "webcam_test"


def main():
    cfg = load_config()
    device = get_device()
    ckpt_path = PROJECT_ROOT / "experiments" / cfg["experiment_name"] / "checkpoints" / "best_model.pth"
    model, _ = load_model(ckpt_path, cfg, device)
    transform = get_transforms(train=False, img_size=cfg["train"]["img_size"])

    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        for p in sorted((DATA_DIR / cls).glob("*.png")):
            paths.append(p)
            labels.append(idx)
    if not paths:
        raise FileNotFoundError(f"No images in {DATA_DIR}. Run capture_webcam_images.py first.")

    preds = []
    with torch.inference_mode():
        for i in range(0, len(paths), 64):
            batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[i:i + 64]])
            preds.extend(model(batch.to(device)).argmax(1).cpu().tolist())

    y_true, y_pred = np.array(labels), np.array(preds)
    present = sorted(set(labels))
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, labels=present,
        target_names=[CLASS_NAMES[i] for i in present], output_dict=True, zero_division=0)

    metrics = {
        "num_images": int(len(y_true)),
        "images_per_class": {CLASS_NAMES[i]: int((y_true == i).sum()) for i in present},
        "accuracy": float(acc),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class_f1": {CLASS_NAMES[i]: float(report[CLASS_NAMES[i]]["f1-score"]) for i in present},
    }
    (PROJECT_ROOT / "reports").mkdir(exist_ok=True)
    with open(PROJECT_ROOT / "reports" / "webcam_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    cm = confusion_matrix(y_true, y_pred, labels=present)
    names = [CLASS_NAMES[i] for i in present]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Webcam test set confusion matrix")
    plt.tight_layout()
    plt.savefig(PROJECT_ROOT / "reports" / "webcam_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Webcam images: {len(y_true)}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {metrics['macro_f1']:.4f}")
    for n in names:
        print(f"  {n:<10} F1 {report[n]['f1-score']:.4f}  (n={int(report[n]['support'])})")


if __name__ == "__main__":
    main()
