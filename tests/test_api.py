"""Integration tests for the Manodrishti FastAPI service and security controls."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.security import SlidingWindowRateLimiter

EXPECTED_CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def _make_image_bytes(
    width: int = 128,
    height: int = 128,
    fmt: str = "PNG",
    color: tuple[int, int, int] = (40, 40, 40),
) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_index_serves_html_with_security_headers(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Manodrishti" in resp.text

    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert "Referrer-Policy" in resp.headers
    assert "Content-Security-Policy" in resp.headers


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert isinstance(data["runtime"], str) and len(data["runtime"]) > 0


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/api/model-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["classes"] == EXPECTED_CLASSES
    assert len(data["classes"]) == 7
    assert isinstance(data["metrics"], dict)
    assert "fer2013_test_accuracy" in data["metrics"]
    assert isinstance(data["notes"], list) and len(data["notes"]) >= 1
    assert any("65%" in note or "Disgust" in note for note in data["notes"])


def test_predict_valid_png_and_jpeg_no_face(client: TestClient) -> None:
    for fmt, mime, ext in (("PNG", "image/png", "png"), ("JPEG", "image/jpeg", "jpg")):
        img_bytes = _make_image_bytes(160, 160, fmt=fmt)
        resp = client.post(
            "/api/predict",
            files={"file": (f"blank.{ext}", img_bytes, mime)},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["face_count"] == 0
        assert data["faces"] == []
        assert data["image_width"] == 160
        assert data["image_height"] == 160


def test_predict_rejects_invalid_uploads(client: TestClient) -> None:
    # Empty file -> 400
    resp_empty = client.post(
        "/api/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400

    # Corrupted bytes with valid PNG signature -> 400
    corrupted = b"\x89PNG\r\n\x1a\n" + b"not-a-valid-png-body" * 4
    resp_corrupt = client.post(
        "/api/predict",
        files={"file": ("corrupt.png", corrupted, "image/png")},
    )
    assert resp_corrupt.status_code == 400

    # Fake .png containing plain text -> 400
    resp_fake = client.post(
        "/api/predict",
        files={"file": ("fake.png", b"hello this is just plain text", "image/png")},
    )
    assert resp_fake.status_code == 400

    # Oversized file (> 5 MB) -> 413
    oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (5 * 1024 * 1024 + 10))
    resp_big = client.post(
        "/api/predict",
        files={"file": ("huge.png", oversized, "image/png")},
    )
    assert resp_big.status_code == 413

    # Oversized image dimensions (> 4096 px) -> 400
    big_dim_bytes = _make_image_bytes(4200, 100, fmt="PNG")
    resp_dim = client.post(
        "/api/predict",
        files={"file": ("wide.png", big_dim_bytes, "image/png")},
    )
    assert resp_dim.status_code == 400


def test_predict_frame_valid_and_invalid_payloads(client: TestClient) -> None:
    png_bytes = _make_image_bytes(120, 120, fmt="PNG")
    raw_b64 = base64.b64encode(png_bytes).decode("ascii")
    data_url = f"data:image/png;base64,{raw_b64}"

    # Valid data URL PNG
    resp_url = client.post("/api/predict-frame", json={"image": data_url})
    assert resp_url.status_code == 200
    assert resp_url.json()["face_count"] == 0

    # Valid raw base64 PNG
    resp_raw = client.post("/api/predict-frame", json={"image": raw_b64})
    assert resp_raw.status_code == 200
    assert resp_raw.json()["face_count"] == 0

    # Invalid base64 -> 400
    resp_bad_b64 = client.post("/api/predict-frame", json={"image": "!!!not-base64!!!"})
    assert resp_bad_b64.status_code == 400

    # Invalid min_face (< 24) -> 422
    resp_bad_min = client.post("/api/predict-frame", json={"image": raw_b64, "min_face": 10})
    assert resp_bad_min.status_code == 422

    # Oversized base64 payload (> 5 MB raw equivalent) -> 413
    oversized_b64 = "A" * (((5 * 1024 * 1024 + 1024) * 4) // 3)
    resp_huge = client.post("/api/predict-frame", json={"image": oversized_b64})
    assert resp_huge.status_code == 413


def test_sliding_window_rate_limiter_allows_rejects_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_now = 100.0
    monkeypatch.setattr("app.security.time.monotonic", lambda: fake_now)

    limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=10.0)

    # First 3 requests allowed.
    for _ in range(3):
        allowed, retry_after = limiter.check("127.0.0.1")
        assert allowed is True
        assert retry_after == 0.0

    # 4th request within window rejected.
    allowed, retry_after = limiter.check("127.0.0.1")
    assert allowed is False
    assert retry_after > 0.0

    # Independent client key is unaffected.
    assert limiter.is_allowed("10.0.0.2") is True

    # After window expires, requests are allowed again.
    fake_now += 10.1
    allowed, retry_after = limiter.check("127.0.0.1")
    assert allowed is True
    assert retry_after == 0.0
