# Project State

**Last Updated:** 2026-12-26
**Current Phase:** Planning complete — ready to execute Phase 1 (Model Export & Parity Verification)
**Target Workspace:** `e:\PROJECTS\face-detection`

## Current Repository Snapshot
- Existing checkpoint on disk: `experiments/efficientnet_b0/checkpoints/best_model.pth` (v1 baseline, ~16.4 MB, epoch 29, `dropout=0.2`, val macro-F1 `0.6406`, test acc `67.3%`).
- Existing v2 metrics on disk: `reports/v2/test_metrics.json` (reference only: test acc `67.97%` with flip TTA, macro-F1 `0.6373`, epoch 20). `experiments/efficientnet_b0_v2/checkpoints/` is empty.
- Existing training/webcam scripts: `scripts/model.py`, `scripts/dataset.py`, `scripts/utils.py`, `scripts/webcam_predict.py`, etc.
- Existing dependencies: `requirements.txt` (training/research environment with PyTorch).

## Phase Status

| Phase | Name | Status |
|---|---|---|
| 0 | Planning, Spec & Implementation Plan | In Progress (artifacts created) |
| 1 | Model Export & Parity Verification | Pending |
| 2 | Inference Engine (`app/config.py`, `app/inference.py`) | Pending |
| 3 | Hardened FastAPI Backend (`app/main.py`, `app/schemas.py`, `app/security.py`) | Pending |
| 4 | Zero-Build Frontend (`web/*`) | Pending |
| 5 | DevOps, Containerization & CI | Pending |
| 6 | Review & Security Audit (`.planning/REVIEW.md`, `.planning/SECURITY.md`) | Pending |

## Key Decisions Locked
- Deploy v1 checkpoint exported to `models/efficientnet_b0_fer2013.onnx` (`onnxruntime` CPU runtime, zero PyTorch at runtime).
- Keep non-alphabetical FER2013 class ordering everywhere: `["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]`.
- Enforce 5 MB upload cap, 4096px dimension cap, MIME + magic-byte validation, sliding-window rate limiting, and strict security headers (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- Disclose FER2013 benchmark vs 50.0% live webcam accuracy honestly in `GET /api/model-info`, `web/` info drawer, and `README.md`.

## Blockers / Risks
- None blocking Phase 1. Note: v2 checkpoint is absent from disk, so v1 is intentionally locked as the production artifact.
- `web/` design system (`DESIGN.md`) should be consulted/created before finalizing `web/styles.css`.
