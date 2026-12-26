"""Pure-runtime ONNX emotion inference engine (no PyTorch dependency)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import Settings

logger = logging.getLogger(__name__)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax along the last axis."""
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class EmotionPredictor:
    """Detects faces with OpenCV Haar cascade and classifies emotions via ONNX Runtime."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._session: ort.InferenceSession | None = None
        self._input_name: str = "input"
        self._output_name: str = "logits"
        self._mean = np.asarray(settings.imagenet_mean, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(settings.imagenet_std, dtype=np.float32).reshape(3, 1, 1)
        self._metadata_cache: dict[str, Any] | None = None

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._detector = cv2.CascadeClassifier(cascade_path)
        if self._detector.empty():
            logger.error("Failed to load Haar cascade from %s", cascade_path)

        if settings.model_path.is_file():
            try:
                self._session = ort.InferenceSession(
                    str(settings.model_path),
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self._session.get_inputs()[0].name
                self._output_name = self._session.get_outputs()[0].name
            except Exception as exc:  # pragma: no cover - defensive startup handling
                logger.exception("Failed to load ONNX model from %s: %s", settings.model_path, exc)
                self._session = None
        else:
            logger.warning("ONNX model not found at %s; predictor not ready.", settings.model_path)

    @property
    def is_ready(self) -> bool:
        """Return True when both ONNX session and Haar cascade detector are loaded."""
        return self._session is not None and not self._detector.empty()

    def get_metadata(self) -> dict[str, Any]:
        """Load model metadata JSON if available, otherwise return safe defaults."""
        if self._metadata_cache is not None:
            return dict(self._metadata_cache)

        defaults: dict[str, Any] = {
            "model_name": "efficientnet_b0_fer2013",
            "class_names": list(self.settings.class_names),
            "img_size": self.settings.img_size,
            "mean": list(self.settings.imagenet_mean),
            "std": list(self.settings.imagenet_std),
            "ready": self.is_ready,
        }

        if self.settings.metadata_path.is_file():
            try:
                with open(self.settings.metadata_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    merged = {**defaults, **data}
                    merged["ready"] = self.is_ready
                    self._metadata_cache = merged
                    return dict(merged)
            except Exception as exc:
                logger.warning("Could not read metadata %s: %s", self.settings.metadata_path, exc)

        return defaults

    def detect_faces(
        self, bgr_image: np.ndarray, min_face: int | None = None
    ) -> list[tuple[int, int, int, int]]:
        """Detect frontal faces, sorted largest-area first and capped at max_faces."""
        if self._detector.empty() or bgr_image is None or bgr_image.size == 0:
            return []

        if bgr_image.ndim == 2:
            gray = bgr_image
        else:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

        size = self.settings.min_face_size if min_face is None else max(20, int(min_face))
        raw_faces = self._detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(size, size),
        )
        if len(raw_faces) == 0:
            return []

        height, width = gray.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        for x, y, w, h in raw_faces:
            xi = max(0, int(x))
            yi = max(0, int(y))
            wi = min(int(w), width - xi)
            hi = min(int(h), height - yi)
            if wi > 0 and hi > 0:
                boxes.append((xi, yi, wi, hi))

        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes[: self.settings.max_faces]

    def preprocess_face(self, bgr_crop: np.ndarray) -> np.ndarray:
        """Convert BGR face crop to normalized NCHW float32 tensor (1, 3, H, W)."""
        if bgr_crop.ndim == 2:
            rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb)
        size = self.settings.img_size
        if pil_img.size != (size, size):
            pil_img = pil_img.resize((size, size), Image.BILINEAR)

        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        normalized = (chw - self._mean) / self._std
        return np.ascontiguousarray(normalized[np.newaxis, ...], dtype=np.float32)

    def predict_image(
        self, bgr_image: np.ndarray, min_face: int | None = None
    ) -> dict[str, Any]:
        """Detect faces and run batched ONNX emotion classification."""
        if not self.is_ready:
            raise RuntimeError("EmotionPredictor is not ready (model or cascade unavailable).")

        assert self._session is not None
        height, width = bgr_image.shape[:2]
        start = time.perf_counter()

        faces = self.detect_faces(bgr_image, min_face=min_face)
        results: list[dict[str, Any]] = []

        if faces:
            crops = [
                self.preprocess_face(bgr_image[y : y + h, x : x + w])
                for (x, y, w, h) in faces
            ]
            batch = np.ascontiguousarray(np.concatenate(crops, axis=0), dtype=np.float32)
            logits = self._session.run([self._output_name], {self._input_name: batch})[0]
            probs_batch = softmax(logits)

            class_names = self.settings.class_names
            for (x, y, w, h), probs in zip(faces, probs_batch):
                idx = int(np.argmax(probs))
                label = class_names[idx]
                results.append(
                    {
                        "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                        "label": label,
                        "confidence": float(probs[idx]),
                        "probabilities": {
                            name: float(probs[i]) for i, name in enumerate(class_names)
                        },
                    }
                )

        inference_ms = (time.perf_counter() - start) * 1000.0
        return {
            "faces": results,
            "image_width": int(width),
            "image_height": int(height),
            "inference_ms": round(inference_ms, 2),
            "face_count": len(results),
        }
