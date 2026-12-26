"""Unit tests for the ONNX inference engine and preprocessing helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.config import DEFAULT_CLASS_NAMES, Settings, get_settings
from app.inference import EmotionPredictor, softmax


class TestSoftmax:
    def test_zeros_uniform_distribution(self) -> None:
        probs = softmax(np.zeros(7, dtype=np.float32))
        assert probs.shape == (7,)
        assert np.allclose(probs, np.full(7, 1.0 / 7.0), atol=1e-6)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-6)

    def test_large_logits_numerically_stable(self) -> None:
        logits = np.array([1000.0, 1001.0, 999.0, -1000.0], dtype=np.float32)
        probs = softmax(logits)
        assert np.all(np.isfinite(probs))
        assert np.isclose(np.sum(probs), 1.0, atol=1e-6)
        assert int(np.argmax(probs)) == 1

    def test_batched_inputs_rows_sum_to_one(self) -> None:
        logits = np.array(
            [
                [2.0, 1.0, 0.1, -1.0, 0.0, 3.0, -0.5],
                [500.0, 498.0, 499.0, 497.0, 496.0, 495.0, 494.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        probs = softmax(logits)
        assert probs.shape == (3, 7)
        assert np.all(np.isfinite(probs))
        assert np.allclose(np.sum(probs, axis=1), np.ones(3), atol=1e-6)


class TestEmotionPredictor:
    def test_preprocess_face_contract(self) -> None:
        settings = Settings(model_path=Path("nonexistent_model.onnx"))
        predictor = EmotionPredictor(settings)

        bgr_crop = np.full((96, 80, 3), 127, dtype=np.uint8)
        tensor = predictor.preprocess_face(bgr_crop)

        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == np.float32
        assert tensor.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(tensor))

    def test_missing_model_path_graceful_fallback(self, tmp_path: Path) -> None:
        missing_model = tmp_path / "does_not_exist.onnx"
        settings = Settings(model_path=missing_model)
        predictor = EmotionPredictor(settings)

        assert predictor.is_ready is False
        with pytest.raises(RuntimeError, match="not ready"):
            predictor.predict_image(np.zeros((120, 120, 3), dtype=np.uint8))

    def test_predict_image_blank_image_returns_zero_faces(self) -> None:
        settings = get_settings()
        if not settings.model_path.is_file():
            pytest.skip("ONNX model artifact not present")

        predictor = EmotionPredictor(settings)
        assert predictor.is_ready is True

        blank = np.zeros((320, 320, 3), dtype=np.uint8)
        result = predictor.predict_image(blank)

        assert result["face_count"] == 0
        assert result["faces"] == []
        assert result["image_width"] == 320
        assert result["image_height"] == 320
        assert result["inference_ms"] >= 0.0

    def test_predict_image_two_mocked_faces_batched_and_sorted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(model_path=Path("nonexistent_model.onnx"))
        predictor = EmotionPredictor(settings)

        # Mock ORT session so the test validates batching, sorting, and response shape deterministically.
        mock_session = MagicMock()
        mock_session.run.return_value = [
            np.array(
                [
                    [0.1, 0.2, 0.3, 4.0, 0.1, 0.2, 0.1],  # happy (largest box)
                    [0.2, 0.1, 0.1, 0.2, 0.3, 0.2, 3.5],  # neutral (smaller box)
                ],
                dtype=np.float32,
            )
        ]
        predictor._session = mock_session
        predictor._input_name = "input"
        predictor._output_name = "logits"

        # Return unsorted boxes: smaller (60x60) before larger (120x120).
        unsorted_boxes = np.array([[20, 20, 60, 60], [150, 80, 120, 120]], dtype=np.int32)
        mock_detector = MagicMock()
        mock_detector.empty.return_value = False
        mock_detector.detectMultiScale.return_value = unsorted_boxes
        monkeypatch.setattr(predictor, "_detector", mock_detector)

        image = np.full((300, 320, 3), 128, dtype=np.uint8)
        result = predictor.predict_image(image)

        assert result["face_count"] == 2
        assert len(result["faces"]) == 2

        # Verify ORT session was invoked once with a batch of 2 faces.
        assert mock_session.run.call_count == 1
        call_args = mock_session.run.call_args[0]
        batch_input = call_args[1]["input"]
        assert batch_input.shape == (2, 3, 224, 224)
        assert batch_input.dtype == np.float32

        first, second = result["faces"]
        # Sorted largest box area first.
        first_area = first["box"]["w"] * first["box"]["h"]
        second_area = second["box"]["w"] * second["box"]["h"]
        assert first_area > second_area
        assert first["box"] == {"x": 150, "y": 80, "w": 120, "h": 120}
        assert second["box"] == {"x": 20, "y": 20, "w": 60, "h": 60}

        for face in result["faces"]:
            assert face["label"] in DEFAULT_CLASS_NAMES
            assert 0.0 <= face["confidence"] <= 1.0
            assert set(face["probabilities"].keys()) == set(DEFAULT_CLASS_NAMES)
            assert np.isclose(sum(face["probabilities"].values()), 1.0, atol=1e-5)

        assert first["label"] == "happy"
        assert second["label"] == "neutral"
