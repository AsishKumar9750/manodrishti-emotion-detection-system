# Implementation Plan: FER2013 EfficientNet-B0 Web Deployment

**Date:** 2026-12-26
**Spec:** `docs/superpowers/specs/2026-12-26-web-deployment-design.md`
**Workspace:** `e:\PROJECTS\face-detection`

## Execution Order

### Task 1: Export v1 Checkpoint to ONNX & Verify Parity
- **Files:** `scripts/export_onnx.py`, `models/efficientnet_b0_fer2013.onnx`, `tests/test_onnx_parity.py`
- **Steps:**
  1. Write `scripts/export_onnx.py` loading `experiments/efficientnet_b0/checkpoints/best_model.pth` via `scripts/model.py` (`create_model(num_classes=7, pretrained=False, dropout=ckpt.get("dropout", 0.2))`).
  2. Export to `models/efficientnet_b0_fer2013.onnx` with dynamic `batch_size` axis on input (`[batch_size, 3, 224, 224]`) and output (`[batch_size, 7]`).
  3. Run export script and verify PyTorch FP32 vs `onnxruntime` CPU max absolute difference `< 1e-4`.
  4. Write `tests/test_onnx_parity.py` asserting file existence, dynamic batch sizes (1 and 4), output shape, and `< 1e-4` numerical parity.
- **Verify:** `pytest tests/test_onnx_parity.py -v`

### Task 2: Build Standalone Inference Engine
- **Files:** `app/__init__.py`, `app/config.py`, `app/inference.py`, `tests/test_inference.py`
- **Steps:**
  1. Create `app/config.py` with env-backed settings (`MODEL_PATH`, `MAX_UPLOAD_BYTES=5*1024*1024`, `MAX_IMAGE_DIMENSION=4096`, `MIN_FACE_SIZE=80`, `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS`, `CORS_ORIGINS`), canonical `CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]`, `IMAGENET_MEAN`, `IMAGENET_STD`, and honest benchmark metadata (v1 `67.3%`, v2 reference `67.97%` TTA, webcam `50.0%`).
  2. Create `app/inference.py` with `EmotionEngine`:
     - Loads `onnxruntime.InferenceSession` (`CPUExecutionProvider`) and OpenCV `haarcascade_frontalface_default.xml`.
     - Implements `detect_faces(gray)`, `preprocess_face(gray_crop)`, `softmax(logits)`, and `predict(image_bgr)`.
     - Zero PyTorch imports anywhere under `app/`.
  3. Write `tests/test_inference.py` testing preprocessing shape/dtype/normalization, softmax sum = 1.0, blank image (0 faces), synthetic/sample face image if available, and exact `CLASS_NAMES` ordering.
- **Verify:** `pytest tests/test_inference.py -v`

### Task 3: Build Hardened FastAPI Backend
- **Files:** `app/schemas.py`, `app/security.py`, `app/main.py`, `tests/test_api.py`
- **Steps:**
  1. Create `app/schemas.py` with Pydantic v2 models for health, model info, base64 frame request, bounding box, face prediction, prediction response, and error responses.
  2. Create `app/security.py`:
     - Magic-byte inspector supporting JPEG, PNG, and WebP.
     - Upload/base64 decoder enforcing `5 MB` cap and `4096×4096` dimension cap.
     - Thread-safe sliding-window in-memory IP rate limiter returning `429` + `Retry-After`.
     - Security headers middleware (`CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`).
  3. Create `app/main.py`:
     - FastAPI app with `lifespan` loading `EmotionEngine` once.
     - Configurable CORS middleware.
     - Endpoints: `GET /api/health`, `GET /api/model-info`, `POST /api/predict`, `POST /api/predict-frame`.
     - Mount `web/` statically at `/` after API routes.
  4. Write `tests/test_api.py` using `TestClient`/`httpx` covering all 4 endpoints, spoofed MIME/magic bytes (`400`/`415`), oversized payload (`>5 MB` → `413`), oversized dimensions (`>4096px` → `400`/`413`), rate limiter `429`, and presence of all security headers.
- **Verify:** `pytest tests/test_api.py -v`

### Task 4: Build Zero-Build Frontend (`web/`)
- **Files:** `web/index.html`, `web/styles.css`, `web/icons.js`, `web/app.js`
- **Steps:**
  1. Design and build `web/index.html` and `web/styles.css` per `DESIGN.md` with responsive desktop/mobile layout, accessible contrast, focus rings, and ARIA live regions.
  2. Add `web/icons.js` with inline SVG icons (no external icon CDNs).
  3. Build `web/app.js` (ES modules) implementing:
     - Live webcam mode (`getUserMedia`) with single in-flight request guard.
     - Drag-and-drop + file-picker image upload mode.
     - Mirror toggle, pause/freeze frame, EMA temporal smoothing toggle + alpha slider.
     - Canvas face bounding-box overlay aligned to displayed video/image geometry.
     - 7-emotion ranked probability bars.
     - Collapsible benchmark & domain-gap info drawer (disclosing 67.3% v1, 67.97% v2 ref, 50.0% webcam).
     - Keyboard shortcuts (`Space`, `M`, `I`, `Escape`, `1`/`2`).
     - Complete loading, empty, zero-face, permission-denied, rate-limited, and network/error states.
- **Verify:** Manual smoke test via `uvicorn app.main:app` against both upload and webcam flows; check browser console for zero errors and zero CSP violations.

### Task 5: DevOps, Containerization, CI & README
- **Files:** `requirements-deploy.txt`, `requirements-dev.txt`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `render.yaml`, `.github/workflows/ci.yml`, `README.md`
- **Steps:**
  1. Write `requirements-deploy.txt` (runtime only, no PyTorch) and `requirements-dev.txt`.
  2. Write multi-stage `Dockerfile` (`python:3.12-slim`, non-root user, `HEALTHCHECK` on `/api/health`) and `.dockerignore`.
  3. Write `docker-compose.yml` and `render.yaml`.
  4. Write `.github/workflows/ci.yml` running test suite on push/PR.
  5. Update `README.md` preserving training/evaluation docs while adding Web App Quickstart, API table, Docker & Render deployment, and honest benchmark/domain-gap summary.
- **Verify:** `docker build -t fer2013-web .` (if Docker available); validate YAML syntax and run full `pytest`.

### Task 6: Final Review & Security Audit
- **Files:** `.planning/REVIEW.md`, `.planning/SECURITY.md`
- **Steps:**
  1. Review code quality, preprocessing parity, error handling, accessibility, and honest benchmark disclosures; record findings and fixes in `.planning/REVIEW.md`.
  2. Audit upload validation, magic bytes, byte/dimension caps, rate limiting, CSP/security headers, CORS, non-root container, and dependency hygiene; record in `.planning/SECURITY.md`.
- **Verify:** All high/critical findings resolved; final test suite green.
