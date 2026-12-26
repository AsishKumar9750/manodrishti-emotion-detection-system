# Roadmap

## Phase 1: Model Export & Parity Verification
**Goal:** Export the v1 PyTorch checkpoint to ONNX and prove numerical equivalence.
- **Deliverables:**
  - `scripts/export_onnx.py`
  - `models/efficientnet_b0_fer2013.onnx`
  - `tests/test_onnx_parity.py`
- **Exit Criteria:** ONNX file exists, supports dynamic batch size, and matches PyTorch FP32 logits/probabilities within `< 1e-4` max absolute difference.

## Phase 2: Inference Engine
**Goal:** Build the PyTorch-free ONNX + OpenCV Haar cascade inference engine.
- **Deliverables:**
  - `app/config.py` (centralized env-backed settings, class names, ImageNet constants, benchmark metadata)
  - `app/inference.py` (`EmotionEngine` class with face detection, preprocessing, batched ONNX inference, softmax)
  - `tests/test_inference.py`
- **Exit Criteria:** Unit tests pass for preprocessing parity, zero-face/multi-face handling, probability sum ≈ 1.0, and class label order.

## Phase 3: Hardened FastAPI Backend
**Goal:** Expose the inference engine via a secure, validated REST API with static frontend serving.
- **Deliverables:**
  - `app/schemas.py` (Pydantic v2 request/response models)
  - `app/security.py` (MIME + magic-byte validation, 5 MB cap, 4096px dimension check, sliding-window rate limiter, security headers middleware)
  - `app/main.py` (FastAPI app with lifespan model loading, CORS, `/api/health`, `/api/model-info`, `/api/predict`, `/api/predict-frame`, static mount for `web/`)
  - `tests/test_api.py`
- **Exit Criteria:** All API tests pass including rejection of spoofed MIME/magic bytes, oversized files (>5 MB), oversized dimensions (>4096px), rate-limit `429`, and presence of security headers.

## Phase 4: Zero-Build Frontend (`web/`)
**Goal:** Deliver an accessible, responsive, Impeccable-styled UI for live webcam and image upload.
- **Deliverables:**
  - `web/index.html`
  - `web/styles.css`
  - `web/app.js`
  - `web/icons.js`
- **Exit Criteria:** Live webcam and drag-and-drop upload both work against the FastAPI backend; EMA smoothing slider, mirror toggle, pause/freeze frame, bounding-box canvas overlay, 7-emotion ranked bars, keyboard shortcuts, and honest benchmark/domain-gap info drawer are functional with all error/loading/empty states.

## Phase 5: DevOps, Containerization & CI
**Goal:** Package for reproducible production deployment and automated verification.
- **Deliverables:**
  - `requirements-deploy.txt`, `requirements-dev.txt`
  - `Dockerfile` (multi-stage `python:3.12-slim`, non-root user), `.dockerignore`
  - `docker-compose.yml`, `render.yaml`
  - `.github/workflows/ci.yml`
  - Updated `README.md`
- **Exit Criteria:** Docker image builds cleanly without PyTorch; container health check passes; CI workflow validates imports/tests; README accurately reflects both research scripts and web deployment.

## Phase 6: Review & Security Audit
**Goal:** Document final code quality and security posture before release.
- **Deliverables:**
  - `.planning/REVIEW.md`
  - `.planning/SECURITY.md`
- **Exit Criteria:** All findings resolved or explicitly tracked with severity and mitigation; honesty checks on FER2013 vs webcam accuracy verified across UI, API, and docs.
