# Design Spec: FER2013 EfficientNet-B0 Production Web Deployment

**Date:** 2026-12-26
**Project:** `e:\PROJECTS\face-detection`
**Status:** Approved for implementation

## 1. Context & Goals

Deploy the existing FER2013 **EfficientNet-B0** v1 checkpoint (`experiments/efficientnet_b0/checkpoints/best_model.pth`, epoch 29, `dropout=0.2`, `4,016,515` parameters, val macro-F1 `0.6406`, test accuracy `67.3%`) as a self-contained, production-ready web application with:
- **Zero PyTorch dependency at runtime** (ONNX + `onnxruntime` CPU + OpenCV Haar cascade).
- **Hardened FastAPI backend** serving both REST API endpoints and static frontend assets.
- **Zero-build modern ES module frontend** supporting live webcam + drag-and-drop image upload with honest domain-gap transparency.
- **Reproducible containerized deployment** (multi-stage Docker, Compose, Render, GitHub Actions CI).

### Honest Benchmarks & Domain Gap
| Benchmark | Metric | Value | Notes |
|---|---|---|---|
| FER2013 Test (v1, **deployed**) | Accuracy | `67.3%` | 7,178 images, epoch 29, no TTA |
| FER2013 Test (v1, **deployed**) | Macro F1 | `0.663` | Best val macro-F1 `0.6406` |
| FER2013 Test (v2, reference only) | Accuracy | `67.97%` | `reports/v2/test_metrics.json`, flip TTA, checkpoint not on disk |
| FER2013 Test (v2, reference only) | Macro F1 | `0.6373` | Best val acc `67.99%`, epoch 20 |
| Live Webcam Sanity Check (v1) | Accuracy | `50.0%` | 70 self-captured images (10/class, single person, posed) |

Human agreement on FER2013 is ~65% due to noisy 48×48 grayscale labels and severe class imbalance (`happy` has 16.55× more training samples than `disgust`). `happy` and `surprise` generalize well to webcam video; `fear`, `angry`, and `disgust` are weak. This limitation must be surfaced transparently in `/api/model-info`, the UI info drawer, and `README.md`.

## 2. System Architecture

```text
Browser (web/index.html, styles.css, app.js, icons.js)
   │  GET  /api/health
   │  GET  /api/model-info
   │  POST /api/predict        (multipart image upload)
   │  POST /api/predict-frame  (base64 JPEG/PNG webcam frame)
   ▼
FastAPI + Uvicorn (app/main.py)
   ├── Security middleware & validators (app/security.py)
   │     • Sliding-window IP rate limiter (429 + Retry-After)
   │     • Strict security headers (CSP, nosniff, DENY, Referrer-Policy)
   │     • Configurable CORS origins
   │     • MIME + magic-byte check, 5 MB cap, 4096px dimension cap
   ├── Pydantic schemas (app/schemas.py)
   ├── Config & constants (app/config.py)
   └── Inference engine (app/inference.py)
         • OpenCV Haar cascade (haarcascade_frontalface_default.xml)
         • Grayscale crop → 3ch RGB → 224×224 → ImageNet normalize
         • onnxruntime CPU session (models/efficientnet_b0_fer2013.onnx)
         • Softmax → 7-emotion ranked probabilities
```

## 3. Component Designs

### 3.1 ONNX Export (`scripts/export_onnx.py` → `models/efficientnet_b0_fer2013.onnx`)
- Reuses `create_model(num_classes=7, pretrained=False, dropout=ckpt.get("dropout", 0.2))` from `scripts/model.py`.
- Loads `experiments/efficientnet_b0/checkpoints/best_model.pth`, switches to `eval()`.
- Exports with dynamic batch axis (`input`: `[batch_size, 3, 224, 224]`, `logits`: `[batch_size, 7]`).
- Verifies numerical parity against PyTorch FP32 using `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`; fails if `max(|pt - ort|) >= 1e-4`.

### 3.2 Configuration (`app/config.py`)
Centralized Pydantic Settings / dataclass configuration reading environment variables:
- `MODEL_PATH` (default: `models/efficientnet_b0_fer2013.onnx`)
- `MAX_UPLOAD_BYTES` (`5 * 1024 * 1024`, 5 MB)
- `MAX_IMAGE_DIMENSION` (`4096`)
- `ALLOWED_MIME_TYPES` (`image/jpeg`, `image/png`, `image/webp`)
- `MIN_FACE_SIZE` (`80`)
- `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` (configurable sliding window, e.g., 120 req / 60s default for live webcam polling)
- `CORS_ORIGINS` (comma-separated allowlist, empty/same-origin by default)
- Canonical constants matching training exactly:
  - `CLASS_NAMES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]`
  - `IMAGENET_MEAN = (0.485, 0.456, 0.406)`
  - `IMAGENET_STD = (0.229, 0.224, 0.225)`
  - `IMG_SIZE = 224`

### 3.3 Inference Engine (`app/inference.py`)
- `EmotionEngine` encapsulates `ort.InferenceSession` and `cv2.CascadeClassifier`.
- Input: decoded BGR `np.ndarray` image.
- Face detection: grayscale conversion → `detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_face_size, min_face_size))`.
- Preprocessing per face crop: slice `gray[y:y+h, x:x+w]` → convert grayscale to 3-channel RGB (`cv2.cvtColor(..., GRAY2RGB)`) → resize `(224, 224)` with `cv2.INTER_LINEAR` (or PIL bilinear matching `torchvision.transforms.Resize`) → scale to `[0, 1]` float32 → normalize with `IMAGENET_MEAN` / `IMAGENET_STD` → transpose HWC → CHW → stack into `[N, 3, 224, 224]`.
- Output: list of `FacePrediction` dicts (`bbox: {x, y, w, h}`, `emotion`, `confidence`, `probabilities: dict[str, float]`) + `image_size: {width, height}` + `inference_ms`.
- Thread-safe read-only session execution; zero-face images return `faces: []`.

### 3.4 Security Layer (`app/security.py`)
- **Magic-byte validation:** inspect header bytes for JPEG (`\xFF\xD8\xFF`), PNG (`\x89PNG\r\n\x1a\n`), and WebP (`RIFF....WEBP`) rather than trusting `Content-Type` or filename extension.
- **Size cap:** reject uploads or decoded base64 payloads exceeding `5 MB` with HTTP `413 Payload Too Large`.
- **Dimension cap:** verify decoded image header/dimensions satisfy `1 <= width <= 4096` and `1 <= height <= 4096` (plus Pillow `Image.MAX_IMAGE_PIXELS` safeguard) before inference; reject invalid/oversized images with `400`/`413`.
- **Rate limiter:** thread-safe in-memory sliding-window deque per client IP; returns `429 Too Many Requests` with `Retry-After` header when exceeded.
- **Security headers middleware:**
  - `Content-Security-Policy` (restrict scripts/styles/connect/img to `'self'` + `data:`/`blob:` for canvas/webcam frames, `frame-ancestors 'none'`)
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: strict-origin-when-cross-origin`
- **No stack traces or local filesystem paths leaked in error responses.**

### 3.5 Backend API (`app/main.py`, `app/schemas.py`)
| Method | Path | Request | Response |
|---|---|---|---|
| `GET` | `/api/health` | — | `{ status, model_loaded, runtime, version }` |
| `GET` | `/api/model-info` | — | Model metadata, class list, v1/v2/webcam benchmarks, domain-gap notes |
| `POST` | `/api/predict` | `multipart/form-data` (`file`) | `{ faces, face_count, image_size, inference_ms, model_version }` |
| `POST` | `/api/predict-frame` | JSON `{ image: "<base64 or data URL>" }` | Same prediction schema as `/api/predict` |
| `GET` | `/` (and static assets) | — | Serves `web/` via `StaticFiles(html=True)` |

FastAPI `lifespan` initializes `EmotionEngine` once at startup and exposes readiness on `/api/health`.

### 3.6 Frontend (`web/`)
Zero-build ES module architecture:
- `web/index.html` — semantic HTML5 shell, live webcam & upload workspace, results sidebar, benchmark/domain-gap info drawer, ARIA landmarks/live regions.
- `web/styles.css` — Impeccable design tokens & responsive layout per `DESIGN.md`.
- `web/icons.js` — crisp inline SVG icon helpers (zero external CDN dependency for CSP hygiene).
- `web/app.js` — state machine managing:
  - Mode switching (Live Webcam / Image Upload)
  - `getUserMedia` capture loop with in-flight request guard (prevents request pile-up)
  - Mirror toggle (CSS + aligned overlay coordinates)
  - Pause / freeze frame
  - EMA temporal smoothing (`p_smooth = α * p_new + (1 - α) * p_prev`) with toggle & slider
  - Canvas bounding-box overlay scaled accurately to displayed image/video rectangle
  - 7-emotion ranked probability bars
  - Keyboard shortcuts (`Space` pause/resume, `M` mirror, `I` info drawer, `Escape` close drawer, `1`/`2` switch mode)
  - Full empty, loading, zero-face, permission-denied, rate-limited, and error states.

### 3.7 Testing & CI
- `tests/test_onnx_parity.py` — PyTorch vs ONNX max abs diff `< 1e-4`, dynamic batch test.
- `tests/test_inference.py` — preprocessing tensor shape/dtype/range, class order, softmax sum, zero-face handling.
- `tests/test_api.py` — all 4 endpoints, spoofed MIME/magic-byte rejection, 5 MB cap, 4096px dimension cap, sliding-window rate limiter `429`, security headers.
- `.github/workflows/ci.yml` — install `requirements-dev.txt`, run `pytest`, optionally validate Docker build.

### 3.8 Deployment & Containerization
- `requirements-deploy.txt` — `fastapi`, `uvicorn[standard]`, `python-multipart`, `pydantic`, `onnxruntime`, `opencv-python-headless`, `numpy`, `pillow` (no PyTorch).
- `requirements-dev.txt` — includes deploy deps + `pytest`, `httpx`, `ruff` (and optional export deps documented).
- `Dockerfile` — multi-stage `python:3.12-slim` build, installs runtime wheels, copies `app/`, `web/`, `models/efficientnet_b0_fer2013.onnx`, runs as non-root user, exposes port `8000`, includes `HEALTHCHECK` against `/api/health`.
- `.dockerignore` — excludes `data/`, `experiments/`, `reports/`, `tests/`, `.git/`, `__pycache__/`, `.planning/`.
- `docker-compose.yml` — local production-like run with port mapping, env overrides, healthcheck.
- `render.yaml` — Render Docker web service definition with health check path `/api/health`.

## 4. Risks & Mitigations
- **Preprocessing drift between PyTorch and OpenCV:** Validate numerically in `test_onnx_parity.py` and `test_inference.py`; keep exact `CLASS_NAMES` and ImageNet constants in `app/config.py`.
- **Decompression bombs / malformed images:** Enforce magic bytes + 5 MB byte cap + 4096×4096 dimension cap prior to inference.
- **CPU latency under rapid webcam polling:** Client waits for prior `/api/predict-frame` response before sending the next frame; server limits concurrent abuse with sliding-window rate limiter.
- **Overclaiming accuracy:** Explicitly disclose 67.3% (v1) vs 67.97% (v2 reference) vs 50.0% (live webcam) in API, UI drawer, and README.
