# Requirements

## Functional Requirements

### FR-1: ONNX Model Export & Parity
- Export `experiments/efficientnet_b0/checkpoints/best_model.pth` (`dropout=0.2`, 7 classes) to `models/efficientnet_b0_fer2013.onnx`.
- Dynamic batch axis (`batch_size`) supported for multi-face frames.
- Verify numerical parity between PyTorch FP32 output and `onnxruntime` CPU output with **max absolute difference `< 1e-4`** on random and deterministic inputs.
- Preserve exact non-alphabetical class order: `["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]`.

### FR-2: Standalone Inference Engine
- Load ONNX model via `onnxruntime.InferenceSession` (`CPUExecutionProvider`) with zero PyTorch dependency.
- Detect faces using OpenCV `haarcascade_frontalface_default.xml` (`scaleFactor=1.1`, `minNeighbors=5`, configurable `min_face_size`, default `80`).
- Preprocess each face crop identically to training/webcam pipeline: BGR → grayscale → crop `[y:y+h, x:x+w]` → convert to 3-channel RGB → resize `224×224` → float32 `[0,1]` → ImageNet normalize (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) → NCHW tensor.
- Return bounding boxes, top emotion label, confidence, full 7-class probability distribution, and per-request inference latency (`ms`).
- Gracefully handle zero-face frames (empty `faces` list, `200 OK`) and multi-face frames (batched ONNX forward pass).

### FR-3: FastAPI Backend API
- `GET /api/health` — liveness/readiness check returning service status, model loaded flag, and runtime info.
- `GET /api/model-info` — returns model name, version (`v1`), epoch (`29`), parameters (`4016515`), input shape, class labels, benchmark metrics (v1 test `67.3%`, v2 reference `67.97%` TTA, webcam sanity check `50.0%`), and domain-gap notes.
- `POST /api/predict` — accepts `multipart/form-data` image upload; runs face detection + emotion inference; returns structured JSON response.
- `POST /api/predict-frame` — accepts JSON payload with base64-encoded JPEG/PNG frame (data URL or raw base64) for live webcam polling.
- Serve static frontend assets from `web/` at `/`.

### FR-4: Frontend Web Application
- Built with zero-build modern ES modules (`web/index.html`, `web/styles.css`, `web/app.js`, `web/icons.js`) following `DESIGN.md`.
- **Two modes:** Live Webcam (via `getUserMedia`) and Drag-and-Drop / File Picker Image Upload.
- **Live controls:** Mirror toggle, pause/freeze frame, EMA temporal smoothing toggle + alpha slider.
- **Visualizations:** Canvas face bounding-box overlay aligned with displayed media + 7-emotion ranked probability bars.
- **Honesty & Transparency:** Collapsible info drawer presenting FER2013 v1 (`67.3%`) vs v2 reference (`67.97%`) vs live webcam (`50.0%`) benchmarks and domain-gap limitations.
- **Polish & Accessibility:** Responsive desktop/mobile layout, keyboard shortcuts (e.g., pause, mirror, mode switch, info drawer, escape), and explicit loading, empty, zero-face, permission-denied, and error states.

## Non-Functional Requirements

### NFR-1: Security & Hardening
- Strict MIME type allowlist (`image/jpeg`, `image/png`, `image/webp` as configured) + **magic-byte verification** before decoding.
- Max upload size cap: **5 MB** (`5 * 1024 * 1024` bytes), enforced on both multipart uploads and decoded base64 frames.
- Max image dimension cap: **4096 × 4096 px** to prevent decompression-bomb / OOM attacks.
- In-memory sliding-window rate limiter keyed by client IP (returns `429 Too Many Requests` with `Retry-After`).
- Security response headers on all responses: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`.
- Configurable CORS origins via environment variable (no wildcard credentials).
- Container runs as a non-root user.

### NFR-2: Performance & Footprint
- No PyTorch/torchvision in `requirements-deploy.txt` or runtime Docker image.
- Multi-stage `Dockerfile` based on `python:3.12-slim` with minimal runtime layer.
- Single ONNX session loaded once at startup via FastAPI lifespan context manager.

### NFR-3: Reliability & Verification
- `tests/test_onnx_parity.py` verifies PyTorch vs ONNX parity (`<1e-4`).
- `tests/test_inference.py` verifies preprocessing shapes/stats, softmax invariants, zero-face/multi-face behavior, and class order.
- `tests/test_api.py` verifies all 4 API endpoints, magic-byte rejection, 5 MB cap, 4096px dimension cap, rate limiting, and security headers.
- GitHub Actions CI (`.github/workflows/ci.yml`) runs lint/compile/tests cleanly.

## Deployment Requirements
- `requirements-deploy.txt` (runtime only) and `requirements-dev.txt` (export + test tools).
- `Dockerfile`, `.dockerignore`, `docker-compose.yml`, and `render.yaml`.
- Updated `README.md` with local run, Docker run, API summary, benchmarks, and deployment steps.
- `.planning/REVIEW.md` and `.planning/SECURITY.md` capturing final code and security audits.
