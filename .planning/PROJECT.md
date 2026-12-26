# Project: FER2013 EfficientNet-B0 Web Deployment

## Vision

Deploy the existing FER2013 **EfficientNet-B0** facial expression recognition model (`experiments/efficientnet_b0/checkpoints/best_model.pth`) as a full, end-to-end, production-ready web application in `e:\PROJECTS\face-detection` with **zero PyTorch runtime dependency**.

## Core Architecture (Locked)

| Layer | Choice | Key Files |
|---|---|---|
| Model Export | PyTorch → ONNX opset export with `<1e-4` numerical parity check | `scripts/export_onnx.py`, `models/efficientnet_b0_fer2013.onnx` |
| Inference Engine | `onnxruntime` (CPU) + OpenCV Haar cascade face detector | `app/config.py`, `app/inference.py` |
| Backend API | FastAPI + Uvicorn + Pydantic, hardened security & rate limiting | `app/main.py`, `app/schemas.py`, `app/security.py` |
| Frontend UI | Zero-build ES modules (Impeccable design per `DESIGN.md`), live webcam + upload | `web/index.html`, `web/styles.css`, `web/app.js`, `web/icons.js` |
| Testing | `pytest` + `httpx`/`TestClient` (parity, inference, API) | `tests/test_onnx_parity.py`, `tests/test_inference.py`, `tests/test_api.py` |
| DevOps & Deploy | Multi-stage Docker (Python 3.12 slim, non-root), Compose, Render, GH Actions CI | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `render.yaml`, `.github/workflows/ci.yml` |
| Audits | Code review & security audit reports | `.planning/REVIEW.md`, `.planning/SECURITY.md` |

## Model Baseline & Honest Benchmarks

- **Deployed Checkpoint (v1):** `experiments/efficientnet_b0/checkpoints/best_model.pth` (epoch 29, `dropout=0.2`, `4,016,515` parameters, val macro-F1 `0.6406`, test accuracy `67.3%`, test macro-F1 `0.663`).
- **Reference Benchmark (v2, not on disk):** `reports/v2/test_metrics.json` records test accuracy `67.97%` with horizontal flip TTA, macro-F1 `0.6373`, best val accuracy `67.99%` (epoch 20). The v2 checkpoint is not present locally; v1 is the shipped model.
- **Label Order (Non-Alphabetical):** `["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]`.
- **Preprocessing Parity:** Grayscale face crop → 3-channel RGB → resize `224×224` → normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Known Domain Gap (Disclosed in UI):** v1 achieved **50.0% accuracy** on a 70-image self-captured webcam sanity check (10/class, single person, posed). `happy` and `surprise` perform strongly; `fear`, `angry`, and `disgust` are weak due to FER2013's 48×48 grayscale resolution, class imbalance (16.55× happy vs. disgust), and ~65% human label agreement.

## Non-Goals

- Retraining or modifying the FER2013 PyTorch training pipeline (`scripts/train.py`, `scripts/model.py`).
- Bundling PyTorch/CUDA or training datasets inside the production Docker image.
- Adding a frontend bundler (Vite/Webpack/React) or server-side database/auth accounts.
- Claiming clinical, biometric, or high-stakes emotional accuracy beyond FER2013 benchmarks.
