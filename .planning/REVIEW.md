---
phase: deployment-review
reviewed: 2026-12-26T16:22:13Z
depth: deep
files_reviewed: 17
files_reviewed_list:
  - app/__init__.py
  - app/config.py
  - app/inference.py
  - app/main.py
  - app/schemas.py
  - app/security.py
  - scripts/export_onnx.py
  - web/app.js
  - web/icons.js
  - web/index.html
  - web/styles.css
  - Dockerfile
  - docker-compose.yml
  - render.yaml
  - .github/workflows/ci.yml
  - requirements-deploy.txt
  - requirements-dev.txt
findings:
  critical: 1
  warning: 5
  info: 7
  total: 13
  necessity: 0
status: issues_found
---

# Deployment Code Review Report

**Reviewed:** 2026-12-26T16:22:13Z
**Depth:** deep
**Files Reviewed:** 17
**Status:** issues_found

## Summary

Reviewed the FastAPI ONNX service (`app/`), ONNX export script (`scripts/export_onnx.py`), zero-build frontend (`web/`), container/deployment configs (`Dockerfile`, `docker-compose.yml`, `render.yaml`), CI workflow (`.github/workflows/ci.yml`), and requirements files (`requirements-deploy.txt`, `requirements-dev.txt`).

**Verdict: Do not ship as-is.** One **Critical** schema contract mismatch between `web/app.js` and `app/schemas.py` breaks all face detection rendering and telemetry in the UI (`box` vs `bbox`, `label` vs `emotion`, `image_width`/`image_height` vs `image_size`). Five **Warning** issues cover `/api/model-info` metadata drift across `export_onnx.py` → `app/main.py` → `web/app.js`, webcam polling exceeding the backend rate limit, event-loop blocking on CPU inference, shared proxy IP rate limiting on Render, and missing CI job timeouts.

### Verified Good Patterns
- **Mirrored webcam coordinate math** (`web/app.js:312-317`, `1110-1112`): `offsetX + drawW - (x + w) * scaleX` correctly inverts unmirrored server boxes onto CSS `scaleX(-1)` video and snapshot canvases.
- **Image validation & security** (`app/security.py`): Magic-byte checks, strict base64 validation, `ImageOps.exif_transpose` for EXIF orientation, decompression bomb handling (`413`), CSP/security headers, and `file.read(max_bytes + 1)` streaming cap.
- **Non-ASCII filenames & path traversal**: `app/main.py` reads uploaded bytes directly in memory and never persists or references `file.filename` on disk.
- **Container hardening** (`Dockerfile`, `docker-compose.yml`): Non-root user (`appuser`, UID 10001), multi-stage slim build without PyTorch, `read_only: true` with `tmpfs: [/tmp]`, and `no-new-privileges:true`.
- **Impeccable `craft-floor.md` compliance** (`web/`): Consistent 1.5px inline SVG icons (zero emojis), high-contrast palette, full-border notices (no one-sided accent bars), themed scrollbars/selection/focus rings, tabular numerals, and `prefers-reduced-motion` support.

## Narrative Findings (AI reviewer)

## Critical Issues

### CR-01: Frontend–Backend Prediction Response Contract Mismatch (`box`/`label`/`image_width` vs `bbox`/`emotion`/`image_size`)

**File:** `web/app.js:310-317`, `452-454`, `480`, `647`, `659-665`, `840`, `1032`, `1107-1122` (vs `app/schemas.py:10-36`, `app/inference.py:173-189`)
**Issue:** `POST /api/predict` and `POST /api/predict-frame` return `PredictionResponse` with fields:
- `face.box` (`{ x, y, w, h }`) — `web/app.js` reads `face.bbox`
- `face.label` (`string`) — `web/app.js` reads `face.emotion`
- `image_width` and `image_height` (`int`) — `web/app.js` reads `data.image_size`

Because `normalizeFaces()` (`web/app.js:659-665`) checks `face && face.bbox && Math.min(face.bbox.w, face.bbox.h) >= state.minFaceSize`, **every detected face from the backend is silently filtered out**, so the UI always displays **"No face"** and draws zero bounding boxes. Even if bypassed, overlay pills, dominant label, telemetry coordinates, and snapshots would read `undefined`.
**Fix:** Align `web/app.js` to the canonical `PredictionResponse` schema (normalizing once in `normalizeFaces`):
```js
function normalizeFaces(data) {
  const raw = Array.isArray(data.faces) ? data.faces : [];
  return raw
    .filter((face) => face && face.box && Math.min(face.box.w, face.box.h) >= state.minFaceSize)
    .map((face) => ({
      bbox: face.box,
      emotion: face.label,
      confidence: face.confidence,
      probabilities: face.probabilities || {},
    }));
}

// And for image dimensions in captureAndPredictFrame / predictUploadedFile:
const imageSize =
  data.image_width && data.image_height
    ? { width: data.image_width, height: data.image_height }
    : fallbackSize;
```
Alternatively, update `app/schemas.py` and `app/inference.py` if `bbox`/`emotion`/`image_size` is preferred, and add a contract test asserting the exact JSON shape.

## Warnings

### WR-01: `min_face` Parameter Is Never Sent to the Backend (and Default Mismatches)

**File:** `web/app.js:809`, `1004`, `1265-1270`, `web/index.html:271` (vs `app/main.py:187`, `app/schemas.py:42`, `app/config.py:67`)
**Issue:** The backend supports `min_face` on both `POST /api/predict?min_face=<int>` and `POST /api/predict-frame` JSON body `{ image, min_face }`. The frontend never sends `min_face` in either call, even when the user changes `#min-face-select` (which re-triggers `predictUploadedFile(state.uploadedFile)`). Additionally, `app/config.py:67` defaults `min_face_size` to `60`, while `web/index.html:271` defaults the dropdown to `80` (`selected`).
**Fix:** Pass `min_face` in both requests:
```js
// In captureAndPredictFrame:
body: JSON.stringify({ image: dataUrl, min_face: state.minFaceSize }),

// In predictUploadedFile:
const res = await fetch(`/api/predict?min_face=${encodeURIComponent(state.minFaceSize)}`, {
  method: "POST",
  body: form,
});
```

### WR-02: `export_onnx.py` Metadata Schema Drifts from `/api/model-info` and `populateModelDrawer`

**File:** `scripts/export_onnx.py:182-199`, `app/main.py:157-180`, `web/app.js:711-764`
**Issue:** Three different schemas exist for model metadata:
- `scripts/export_onnx.py` writes `model_name`, `epoch`, `class_names`, `img_size`, `test_acc`, `val_acc`, `val_macro_f1`, `webcam_acc`, `avg_cpu_latency_ms`.
- `app/main.py` `/api/model-info` reads `name`, `checkpoint_epoch`, `classes`, `metrics` — so it ignores real values from `models/model_metadata.json` (returning `checkpoint_epoch: null` and hardcoded fallback defaults).
- `web/app.js` `populateModelDrawer()` reads `model_version`/`version`, `parameters`, `runtime`, `input_size`, `benchmarks`, and `limitations`/`notes` — so only `notes` matches and the drawer keeps static HTML text.
**Fix:** Standardize metadata keys in `app/main.py` (map `epoch` → `checkpoint_epoch`, `class_names` → `classes`, `test_acc`/`val_macro_f1`/`webcam_acc` → `metrics`, and expose `runtime`/`img_size`), and update `populateModelDrawer()` to read the exact `ModelInfoResponse` fields.

### WR-03: Webcam Polling Interval Triggers Default Rate Limit (429) in ~15–20 Seconds

**File:** `web/app.js:35`, `812-826` and `app/config.py:68`
**Issue:** `FRAME_INTERVAL_MS = 120` polls up to ~8 frames/sec (~480 req/min) when inference takes ~28 ms, while `app/config.py:68` sets `rate_limit_requests = 120` per `60` seconds (2 req/sec). A single live webcam user will reliably hit HTTP `429` during normal use. Additionally, the `setTimeout` inside the `429` branch (`web/app.js:818-824`) is never cancelled if the user dismisses the error or switches modes, so it can later call `clearError()` on an unrelated error.
**Fix:** Align `FRAME_INTERVAL_MS` with the rate limit (or raise `FER_RATE_LIMIT_REQUESTS` for `/api/predict-frame` while keeping strict limits on `/api/predict`), and store/cancel the retry timer in `stopLoop()`.

### WR-04: CPU-Bound Inference Blocks the FastAPI Async Event Loop

**File:** `app/main.py:184`, `212`, `219`, `236`
**Issue:** Both `predict` and `predict_frame` are declared `async def`, yet call synchronous CPU-bound `predictor.predict_image(...)` (OpenCV Haar cascade + ONNX Runtime) directly on the event loop thread. Concurrent requests, `/api/health` checks, and static asset responses stall for the full inference duration.
**Fix:** Offload inference to a worker thread using `starlette.concurrency.run_in_threadpool` (or `asyncio.to_thread`):
```python
from starlette.concurrency import run_in_threadpool

result = await run_in_threadpool(predictor.predict_image, bgr_image, min_face)
```

### WR-05: Missing `timeout-minutes` on CI Jobs

**File:** `.github/workflows/ci.yml:14`, `51`
**Issue:** Neither the `test` nor `docker` job defines `timeout-minutes`, leaving both at the 360-minute GitHub Actions default if a step hangs.
**Fix:** Add `timeout-minutes: 15` (for `test`) and `timeout-minutes: 20` (for `docker`).

## Info

### IN-01: Shared Proxy IP Rate Limiting Behind Reverse Proxy

**File:** `app/main.py:48-50`, `render.yaml:1-13`
**Issue:** `_client_ip()` reads `request.client.host`. Behind Render's reverse proxy, all users share the proxy IP and consume a single global rate-limit bucket. Consider documenting a trusted-proxy configuration (e.g., reading `X-Forwarded-For` only when configured behind a trusted proxy count/header).

### IN-02: Unpinned GitHub Actions Tags

**File:** `.github/workflows/ci.yml:19`, `22`, `66`, `69`
**Issue:** Actions use mutable major version tags (`@v4`, `@v5`, `@v3`, `@v6`) rather than immutable commit SHAs. Pin to full SHAs with version comments for supply-chain hardening.

### IN-03: `Dockerfile` Fails Without a `models/` Directory

**File:** `Dockerfile:44`
**Issue:** `COPY --chown=appuser:appuser models/ ./models/` fails if a fresh clone runs `docker build` without first creating `models/` (CI works around this with `mkdir -p models`). Document this prerequisite or note it in the build instructions.

### IN-04: Google Fonts Not Self-Hosted (`craft-floor.md`)

**File:** `web/index.html:12-16`
**Issue:** `Instrument Sans` and `IBM Plex Mono` are loaded from `fonts.googleapis.com`. In offline/air-gapped deployments, the app falls back to system fonts. Self-hosting the font files (per `craft-floor.md`) ensures consistent typography everywhere.

### IN-05: Empty `file.type` Check Rejects Valid Drag-and-Dropped Images

**File:** `web/app.js:952`
**Issue:** `handleImageFile()` rejects any file where `!ALLOWED_TYPES.has(file.type)`. Some browsers/OSes supply `file.type === ""` on drag-and-drop even for valid `.jpg`/`.png`/`.webp` files, while the server validates strictly by magic bytes. Allow empty `file.type` if the extension matches `\.(jpe?g|png|webp)$/i`.

### IN-06: Focus Restoration Hardcoded to `#btn-model-notes`

**File:** `web/app.js:1148-1155`
**Issue:** `setDrawerOpen(false)` always returns focus to `el.btnModelNotes` even if the drawer was opened from `el.btnInlineNotes` or via keyboard shortcut `I`. Store `document.activeElement` when opening the drawer and restore it on close.

### IN-07: Rapid Image Upload Race & Stale Preview on 400 Error

**File:** `web/app.js:981-994`, `1018-1027`
**Issue:** Rapidly uploading a second image before the first finishes loading leaves the previous `onload`/`onerror` Promise unresolved or overwriting `state.imageSize`. Also, if `/api/predict` returns 400, the invalid image preview stays visible behind the error overlay once dismissed. Consider using `file.arrayBuffer()` / generation counter and clearing the preview on 400/413 errors.

---

_Reviewed: 2026-12-26T16:22:13Z_
_Reviewer: the agent (gsd-code-reviewer)_
_Depth: deep_
