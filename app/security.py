"""Input validation, rate limiting, and HTTP security headers for Manodrishti."""

from __future__ import annotations

import base64
import binascii
import io
import re
import threading
import time
from collections import deque

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.config import Settings

ALLOWED_IMAGE_FORMATS: tuple[str, ...] = ("JPEG", "PNG", "WEBP")
DATA_URL_PREFIX_RE = re.compile(r"^data:image/(?:jpeg|jpg|png|webp);base64,", re.IGNORECASE)

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' https://fonts.googleapis.com 'unsafe-inline'; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob: mediastream:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


class ImageTooLargeError(ValueError):
    """Raised when an uploaded image or encoded payload exceeds configured limits."""


def _matches_allowed_magic_bytes(raw_bytes: bytes) -> bool:
    """Fast header check for JPEG, PNG, or WebP signatures."""
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return True
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return True
    return False


def validate_and_decode_image(raw_bytes: bytes, settings: Settings) -> np.ndarray:
    """Validate untrusted image bytes and decode into an EXIF-oriented BGR ndarray.

    Raises:
        ImageTooLargeError: If payload byte length exceeds ``settings.max_upload_bytes``.
        ValueError: If bytes are empty, unsupported, malformed, or exceed dimensions.
    """
    if not raw_bytes:
        raise ValueError("Image payload is empty.")

    if len(raw_bytes) > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageTooLargeError(f"Image exceeds maximum allowed size of {max_mb:.1f} MB.")

    if not _matches_allowed_magic_bytes(raw_bytes):
        raise ValueError("Unsupported image format. Please upload a JPEG, PNG, or WebP image.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(
                    "Unsupported image format. Please upload a JPEG, PNG, or WebP image."
                )

            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has invalid dimensions.")

            max_dim = settings.max_image_dim
            if width > max_dim or height > max_dim:
                raise ValueError(
                    f"Image dimensions ({width}x{height}) exceed the maximum of {max_dim}px."
                )

            oriented = ImageOps.exif_transpose(img)
            rgb_image = oriented.convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    except (ImageTooLargeError, ValueError):
        raise
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("Image dimensions are too large to decode safely.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc

    # Convert RGB -> contiguous BGR array for OpenCV / inference pipeline.
    return np.ascontiguousarray(rgb_array[:, :, ::-1])


def decode_base64_image(data_url_or_b64: str, settings: Settings) -> np.ndarray:
    """Decode a base64 string (or image data URL) strictly and validate the image."""
    if not isinstance(data_url_or_b64, str):
        raise ValueError("Image data must be a base64 string.")

    payload = data_url_or_b64.strip()
    if not payload:
        raise ValueError("Image payload is empty.")

    if payload.lower().startswith("data:"):
        match = DATA_URL_PREFIX_RE.match(payload)
        if not match:
            raise ValueError("Unsupported data URL format. Use JPEG, PNG, or WebP base64 data.")
        payload = payload[match.end() :]

    if not payload:
        raise ValueError("Image payload is empty.")

    max_encoded_len = ((settings.max_upload_bytes + 2) // 3) * 4
    if len(payload) > max_encoded_len:
        max_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageTooLargeError(
            f"Encoded image exceeds maximum allowed size of {max_mb:.1f} MB."
        )

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    return validate_and_decode_image(raw_bytes, settings)


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client IP.

    Periodically prunes stale client entries so memory remains bounded under churn.
    """

    def __init__(
        self,
        max_requests: int = 120,
        window_seconds: float = 60.0,
        prune_interval: int = 256,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._prune_interval = max(1, int(prune_interval))
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._calls_since_prune = 0

    def _prune_stale_locked(self, cutoff: float) -> None:
        stale_keys = [
            key
            for key, timestamps in self._hits.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for key in stale_keys:
            self._hits.pop(key, None)

    def check(self, client_key: str) -> tuple[bool, float]:
        """Record a request if allowed and return ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = client_key or "unknown"

        with self._lock:
            self._calls_since_prune += 1
            if self._calls_since_prune >= self._prune_interval:
                self._prune_stale_locked(cutoff)
                self._calls_since_prune = 0

            timestamps = self._hits.get(key)
            if timestamps is None:
                timestamps = deque()
                self._hits[key] = timestamps

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                retry_after = max(0.0, self.window_seconds - (now - timestamps[0]))
                return False, retry_after

            timestamps.append(now)
            return True, 0.0

    def is_allowed(self, client_key: str) -> bool:
        """Convenience boolean check for whether ``client_key`` is within rate limits."""
        allowed, _ = self.check(client_key)
        return allowed


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline browser security headers to every HTTP response."""

    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[override]
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(self), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response
