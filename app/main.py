"""FastAPI application entry point for the Manodrishti FER web service."""

from __future__ import annotations

import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.inference import EmotionPredictor
from app.schemas import (
    FrameRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from app.security import (
    ImageTooLargeError,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimiter,
    decode_base64_image,
    validate_and_decode_image,
)

logger = logging.getLogger(__name__)

APP_VERSION = "1.0.0"

DEFAULT_BENCHMARK_NOTES: tuple[str, ...] = (
    "Predictions run per frame without heavy smoothing, so borderline expressions may shift.",
    "Confidence values are softmax probabilities and can read high even when incorrect.",
    "Best results come from even, front-facing light positioned 50-70 cm from the camera.",
    "FER2013 human label agreement is roughly 65%, setting a practical ceiling on accuracy.",
    "Disgust is 16.5x rarer than happy in FER2013 training data, so recall is lower.",
)


def _client_ip(request: Request) -> str:
    """Resolve client IP from the active connection."""
    return request.client.host if request.client and request.client.host else "unknown"


def _enforce_rate_limit(request: Request) -> None:
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    allowed, retry_after = limiter.check(_client_ip(request))
    if not allowed:
        retry_header = str(max(1, math.ceil(retry_after)))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please wait a moment and try again.",
            headers={"Retry-After": retry_header},
        )


def _require_predictor(request: Request) -> EmotionPredictor:
    predictor: EmotionPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None or not predictor.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Emotion recognition model is not loaded yet.",
        )
    return predictor


def _merge_notes(raw_notes: Any) -> list[str]:
    notes: list[str] = []
    if isinstance(raw_notes, (list, tuple)):
        notes.extend(str(item) for item in raw_notes if str(item).strip())
    for note in DEFAULT_BENCHMARK_NOTES:
        if note not in notes:
            notes.append(note)
    return notes


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load configuration, rate limiter, and ONNX emotion predictor once at startup."""
    settings: Settings = get_settings()
    app.state.settings = settings
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=getattr(settings, "rate_limit_requests", 120),
        window_seconds=getattr(settings, "rate_limit_window_seconds", 60.0),
    )

    try:
        predictor = EmotionPredictor(settings)
    except Exception:
        logger.exception("Failed to initialize EmotionPredictor during startup.")
        predictor = None

    app.state.predictor = predictor
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="Manodrishti FER API",
        version=APP_VERSION,
        lifespan=lifespan,
    )

    # Configure CORS strictly from allowed_origins without credentials on wildcards.
    allowed_origins = list(getattr(settings, "allowed_origins", ()))
    allow_credentials = False
    if "*" in allowed_origins:
        allowed_origins = ["*"]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=allow_credentials,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
        )

    app.add_middleware(SecurityHeadersMiddleware)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while handling %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        predictor: EmotionPredictor | None = getattr(request.app.state, "predictor", None)
        model_loaded = bool(predictor is not None and predictor.is_ready)
        runtime = "onnxruntime"
        if predictor is not None:
            meta = predictor.get_metadata()
            runtime = str(meta.get("runtime") or runtime)
        return HealthResponse(
            status="ok" if model_loaded else "degraded",
            model_loaded=model_loaded,
            runtime=runtime,
            version=APP_VERSION,
        )

    @app.get("/api/model-info", response_model=ModelInfoResponse)
    async def model_info(request: Request) -> ModelInfoResponse:
        predictor: EmotionPredictor | None = getattr(request.app.state, "predictor", None)
        meta: dict[str, Any] = predictor.get_metadata() if predictor is not None else {}

        metrics = dict(meta.get("metrics") or {})
        if meta.get("test_acc") is not None:
            metrics.setdefault("fer2013_test_accuracy", float(meta["test_acc"]))
        if meta.get("val_macro_f1") is not None:
            metrics.setdefault("fer2013_val_macro_f1", float(meta["val_macro_f1"]))
        if meta.get("webcam_acc") is not None:
            metrics.setdefault("posed_webcam_accuracy", float(meta["webcam_acc"]))
        metrics.setdefault("fer2013_test_accuracy", 0.673)
        metrics.setdefault("fer2013_macro_f1", 0.663)
        metrics.setdefault("posed_webcam_accuracy", 0.500)
        metrics.setdefault("human_agreement_estimate", 0.650)

        checkpoint_epoch = meta.get("checkpoint_epoch", meta.get("epoch"))
        if checkpoint_epoch is not None:
            try:
                checkpoint_epoch = int(checkpoint_epoch)
            except (TypeError, ValueError):
                checkpoint_epoch = None

        return ModelInfoResponse(
            name=str(meta.get("name") or meta.get("model_name") or "Manodrishti EfficientNet-B0 (v1)"),
            architecture=str(meta.get("architecture") or "EfficientNet-B0 (4,016,515 params)"),
            dataset=str(meta.get("dataset") or "FER2013 (48x48 grayscale -> 224x224 RGB)"),
            classes=list(
                meta.get("classes")
                or meta.get("class_names")
                or ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
            ),
            checkpoint_epoch=checkpoint_epoch,
            metrics=metrics,
            notes=_merge_notes(meta.get("notes")),
        )

    @app.post("/api/predict", response_model=PredictionResponse)
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        min_face: int | None = Query(default=None, ge=24, le=512),
    ) -> PredictionResponse:
        _enforce_rate_limit(request)
        predictor = _require_predictor(request)
        app_settings: Settings = request.app.state.settings

        max_bytes = app_settings.max_upload_bytes
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image exceeds maximum allowed size of {max_mb:.1f} MB.",
            )

        try:
            bgr_image = validate_and_decode_image(raw_bytes, app_settings)
        except ImageTooLargeError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        result = await run_in_threadpool(predictor.predict_image, bgr_image, min_face)
        return PredictionResponse.model_validate(result)

    @app.post("/api/predict-frame", response_model=PredictionResponse)
    async def predict_frame(request: Request, payload: FrameRequest) -> PredictionResponse:
        _enforce_rate_limit(request)
        predictor = _require_predictor(request)
        app_settings: Settings = request.app.state.settings

        try:
            bgr_image = decode_base64_image(payload.image, app_settings)
        except ImageTooLargeError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=str(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        result = await run_in_threadpool(predictor.predict_image, bgr_image, payload.min_face)
        return PredictionResponse.model_validate(result)

    web_dir = Path(getattr(settings, "web_dir", Path(__file__).resolve().parent.parent / "web"))
    if web_dir.is_dir():
        index_file = web_dir / "index.html"

        @app.get("/", include_in_schema=False)
        async def serve_index() -> FileResponse:
            if not index_file.is_file():
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
            return FileResponse(index_file)

        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
