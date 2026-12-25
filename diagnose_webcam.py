"""
Diagnose why accuracy on the webcam test set is low.

It compares two ways of preparing the same saved webcam crops:
    A) direct      : crop -> resize to 224 -> normalize        (current pipeline)
    B) via 48x48   : crop -> shrink to 48x48 -> resize to 224 -> normalize
                     (matches how the model saw FER2013: 48x48 images upscaled)
and prints:
    - accuracy and prediction distribution for A and B
    - a per-image table (true label, prediction, confidence)
    - brightness / contrast / size statistics: webcam crops vs FER2013 test images
Saves reports/webcam_contact_sheet.png (every crop with its true and predicted labels).

Run from the project root:
    python src/diagnose_webcam.py
"""

import math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from dataset import get_transforms, load_split_dataframe
from utils import CLASS_NAMES, PROJECT_ROOT, get_device, load_config
from webcam_predict import load_model

WEBCAM_DIR = PROJECT_ROOT / "data" / "webcam_test"


def shrink_to_48(img):
    return img.resize((48, 48), Image.LANCZOS)


@torch.inference_mode()
def predict(model, imgs, transform, device):
    out = []
    for i in range(0, len(imgs), 64):
        batch = torch.stack([transform(im.convert("RGB")) for im in imgs[i:i + 64]]).to(device)
        out.append(torch.softmax(model(batch), dim=1).cpu())
    return torch.cat(out).numpy()


def image_stats(gray_imgs):
    arrs = [np.asarray(im, dtype=np.float32) for im in gray_imgs]
    return {
        "mean_brightness": float(np.mean([a.mean() for a in arrs])),
        "mean_contrast(std)": float(np.mean([a.std() for a in arrs])),
        "mean_size_px": float(np.mean([im.size[0] for im in gray_imgs])),
    }


def main():
    cfg = load_config()
    device = get_device()
    ckpt = PROJECT_ROOT / "experiments" / cfg["experiment_name"] / "checkpoints" / "best_model.pth"
    model, _ = load_model(ckpt, cfg, device)
    transform = get_transforms(train=False, img_size=cfg["train"]["img_size"])

    paths, labels, imgs = [], [], []
    for idx, cls in enumerate(CLASS_NAMES):
        for p in sorted((WEBCAM_DIR / cls).glob("*.png")):
            paths.append(p)
            labels.append(idx)
            imgs.append(Image.open(p).convert("L"))
    if not imgs:
        raise FileNotFoundError(f"No images in {WEBCAM_DIR}")
    y = np.array(labels)

    probs_a = predict(model, imgs, transform, device)
    probs_b = predict(model, [shrink_to_48(im) for im in imgs], transform, device)
    pred_a, pred_b = probs_a.argmax(1), probs_b.argmax(1)

    print(f"\nWebcam images: {len(y)}\n")
    for name, pred, probs in [("A) direct", pred_a, probs_a), ("B) via 48x48", pred_b, probs_b)]:
        acc = (pred == y).mean()
        dist = Counter(CLASS_NAMES[i] for i in pred)
        print(f"{name:<14} accuracy {acc:.3f} | mean confidence {probs.max(1).mean():.3f}")
        print(f"{'':<14} predicted classes: {dict(dist)}")

    print("\nPer-image results  (true | A: pred conf | B: pred conf)")
    for p, t, a, b, pa, pb in zip(paths, y, pred_a, pred_b, probs_a, probs_b):
        mark_a = "ok " if a == t else "XX "
        mark_b = "ok " if b == t else "XX "
        print(f"  {CLASS_NAMES[t]:<9}| {mark_a}{CLASS_NAMES[a]:<9}{pa.max():.2f} "
              f"| {mark_b}{CLASS_NAMES[b]:<9}{pb.max():.2f}")

    # ---- Domain-shift statistics vs FER2013 ----
    df = load_split_dataframe(cfg["data"]["split_csv"])
    fer = df[df["split"] == "test"].sample(500, random_state=42)
    fer_imgs = [Image.open(PROJECT_ROOT / f).convert("L") for f in fer["filepath"]]
    print("\nImage statistics (brightness 0-255, contrast = pixel std):")
    print("  webcam crops :", {k: round(v, 1) for k, v in image_stats(imgs).items()})
    print("  FER2013 test :", {k: round(v, 1) for k, v in image_stats(fer_imgs).items()})

    # ---- Contact sheet ----
    n, cols = len(imgs), 8
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.4))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for i, im in enumerate(imgs):
        axes[i].imshow(im, cmap="gray")
        axes[i].set_title(f"T:{CLASS_NAMES[y[i]]}\nA:{CLASS_NAMES[pred_a[i]]} B:{CLASS_NAMES[pred_b[i]]}",
                          fontsize=7)
    plt.tight_layout()
    out = PROJECT_ROOT / "reports" / "webcam_contact_sheet.png"
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nSaved contact sheet: {out}")


if __name__ == "__main__":
    main()
