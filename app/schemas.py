"""Pydantic v2 request and response schemas for the Manodrishti FER API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned face bounding box in source image pixel coordinates."""

    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    w: int = Field(..., gt=0)
    h: int = Field(..., gt=0)


class FacePrediction(BaseModel):
    """Emotion prediction for a single detected face."""

    box: BoundingBox
    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]


class PredictionResponse(BaseModel):
    """Prediction payload returned for both uploaded images and webcam frames."""

    faces: list[FacePrediction]
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    inference_ms: float = Field(..., ge=0.0)
    face_count: int = Field(..., ge=0)


class FrameRequest(BaseModel):
    """JSON request body containing a base64-encoded image or data URL."""

    image: str = Field(..., min_length=1)
    min_face: int | None = Field(default=None, ge=24, le=512)


class HealthResponse(BaseModel):
    """Service health and model readiness summary."""

    status: str
    model_loaded: bool
    runtime: str
    version: str


class ModelInfoResponse(BaseModel):
    """Model metadata, verified benchmarks, and honest limitation notes."""

    name: str
    architecture: str
    dataset: str
    classes: list[str]
    checkpoint_epoch: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
