"""Application configuration with environment variable overrides (FER_*)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    path = Path(raw.strip())
    return path if path.is_absolute() else PROJECT_ROOT / path


def _env_origins(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or default


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the FER API and inference engine."""

    project_root: Path = PROJECT_ROOT
    model_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "efficientnet_b0_fer2013.onnx"
    )
    metadata_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "models" / "model_metadata.json"
    )
    class_names: tuple[str, ...] = DEFAULT_CLASS_NAMES
    img_size: int = 224
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    max_upload_bytes: int = 5 * 1024 * 1024
    max_image_dim: int = 4096
    max_faces: int = 10
    min_face_size: int = 60
    rate_limit_requests: int = 300
    rate_limit_window_seconds: int = 60
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS
    web_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "web")


def get_settings() -> Settings:
    """Build Settings from environment variables with safe local defaults."""
    project_root = _env_path("FER_PROJECT_ROOT", PROJECT_ROOT)
    model_path = _env_path(
        "FER_MODEL_PATH", project_root / "models" / "efficientnet_b0_fer2013.onnx"
    )
    metadata_path = _env_path(
        "FER_METADATA_PATH", project_root / "models" / "model_metadata.json"
    )
    web_dir = _env_path("FER_WEB_DIR", project_root / "web")

    return Settings(
        project_root=project_root,
        model_path=model_path,
        metadata_path=metadata_path,
        class_names=DEFAULT_CLASS_NAMES,
        img_size=_env_int("FER_IMG_SIZE", 224),
        max_upload_bytes=_env_int("FER_MAX_UPLOAD_BYTES", 5 * 1024 * 1024),
        max_image_dim=_env_int("FER_MAX_IMAGE_DIM", 4096),
        max_faces=_env_int("FER_MAX_FACES", 10),
        min_face_size=_env_int("FER_MIN_FACE_SIZE", 60),
        rate_limit_requests=_env_int("FER_RATE_LIMIT_REQUESTS", 300),
        rate_limit_window_seconds=_env_int("FER_RATE_LIMIT_WINDOW_SECONDS", 60),
        allowed_origins=_env_origins("FER_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS),
        web_dir=web_dir,
    )
