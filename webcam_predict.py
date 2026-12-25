"""
Step 8: Real-time facial expression recognition from the webcam.

Pipeline:
    webcam frame -> grayscale -> Haar cascade face detection -> crop face
    -> RGB -> resize 224x224 -> normalize (same as test) -> EfficientNet-B0
    -> emotion + confidence -> draw rectangle and label

Run from the project root:
    python src/webcam_predict.py
Options:
    --camera 1            use another camera index
    --checkpoint PATH     use a different checkpoint
Press  q  to quit.
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import get_transforms
from model import create_model
from utils import CLASS_NAMES, PROJECT_ROOT, get_device, load_config

# BGR colours for the rectangle / label of each emotion
COLORS = {
    "angry": (0, 0, 255),
    "disgust": (0, 140, 0),
    "fear": (200, 0, 150),
    "happy": (0, 200, 255),
    "sad": (255, 100, 0),
    "surprise": (0, 165, 255),
    "neutral": (200, 200, 200),
}


def load_model(ckpt_path: Path, cfg: dict, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = create_model(cfg["model"]["num_classes"], pretrained=False,
                         dropout=ckpt.get("dropout", cfg["model"]["dropout"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, ckpt


def open_camera(index: int):
    # CAP_DSHOW opens the camera much faster on Windows
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap


def draw_label(frame, x, y, w, h, text, color):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    top = max(y - th - baseline - 6, 0)
    cv2.rectangle(frame, (x, top), (x + tw + 8, top + th + baseline + 6), color, -1)
    cv2.putText(frame, text, (x + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--min-face", type=int, default=80, help="minimum face size in pixels")
    args = parser.parse_args()

    cfg = load_config()
    device = get_device()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (
        PROJECT_ROOT / "experiments" / cfg["experiment_name"] / "checkpoints" / "best_model.pth")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model, ckpt = load_model(ckpt_path, cfg, device)
    print(f"Model loaded (epoch {ckpt['epoch']}) on {device}")

    # Same preprocessing as the test set (resize + ImageNet normalization, no augmentation)
    transform = get_transforms(train=False, img_size=cfg["train"]["img_size"])

    # OpenCV's pretrained Haar cascade face detector
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")

    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}. Try --camera 1.")
    print("Webcam started. Press 'q' in the video window to quit.")

    prev_time = time.perf_counter()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(args.min_face, args.min_face))

        if len(faces) > 0:
            # Crop every face. The crop comes from the GRAY image and is converted to
            # 3-channel RGB, which matches how FER2013 images were fed during training.
            tensors = []
            for (x, y, w, h) in faces:
                face = gray[y:y + h, x:x + w]
                pil = Image.fromarray(face).convert("RGB")
                tensors.append(transform(pil))
            batch = torch.stack(tensors).to(device)

            with torch.inference_mode():
                probs = torch.softmax(model(batch), dim=1).cpu().numpy()

            for (x, y, w, h), p in zip(faces, probs):
                idx = int(np.argmax(p))
                label = CLASS_NAMES[idx]
                text = f"{label.capitalize()}: {p[idx] * 100:.1f}%"
                draw_label(frame, x, y, w, h, text, COLORS[label])

        # FPS counter
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
        prev_time = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("Facial Expression Recognition (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
