"""
OPTIONAL: build a small labelled webcam test set.

Make an expression in front of the camera and press the matching key.
The face crop (grayscale, same crop as webcam_predict.py) is saved to:
    data/webcam_test/<emotion>/<timestamp>.png

Keys:  1 angry   2 disgust   3 fear   4 happy   5 sad   6 surprise   7 neutral
       q = quit

Run from the project root:
    python src/capture_webcam_images.py
"""

import argparse
import time

import cv2

from utils import CLASS_NAMES, PROJECT_ROOT
from webcam_predict import open_camera

OUT_DIR = PROJECT_ROOT / "data" / "webcam_test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--min-face", type=int, default=80)
    args = parser.parse_args()

    for c in CLASS_NAMES:
        (OUT_DIR / c).mkdir(parents=True, exist_ok=True)
    counts = {c: len(list((OUT_DIR / c).glob("*.png"))) for c in CLASS_NAMES}

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = open_camera(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {args.camera}.")

    print("Press 1-7 to save the current face as that emotion, q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(args.min_face, args.min_face))

        face = None
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face only
            face = gray[y:y + h, x:x + w]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # on-screen key legend with saved counts
        for i, c in enumerate(CLASS_NAMES):
            cv2.putText(frame, f"{i + 1}: {c} ({counts[c]})", (10, 25 + 24 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        if face is None:
            cv2.putText(frame, "No face detected", (10, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("Capture webcam test images (q to quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if ord("1") <= key <= ord("7") and face is not None:
            cls = CLASS_NAMES[key - ord("1")]
            cv2.imwrite(str(OUT_DIR / cls / f"{int(time.time() * 1000)}.png"), face)
            counts[cls] += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Saved counts:", counts)


if __name__ == "__main__":
    main()
