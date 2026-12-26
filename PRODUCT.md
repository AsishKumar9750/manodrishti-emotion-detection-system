# Sightline — Product Specification

## What Sightline Is

Sightline is a local, browser-based Facial Expression Recognition (FER) inspection tool. It wraps an ImageNet-pretrained **EfficientNet-B0** model exported to ONNX (trained on FER2013) in a calm, honest optical interface where visitors can test a live webcam feed or upload a portrait image to inspect per-face predictions across seven emotion classes in real time.

- **Product Mode:** **Operate** — visitors arrive to complete a task (test expressions, upload a photo, inspect probability distributions, compare confidence against model limits). Precision, scanability, and truthfulness outrank spectacle.
- **Emotion Classes (fixed model order, index 0–6):** `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`.

## Who It Serves & Physical Use Scene

- **Primary Users:** ML learners, recruiters/reviewers inspecting a portfolio computer-vision project, and curious visitors trying their own face or portraits.
- **Physical Use Scene:** Indoor desktop or laptop in mixed ambient room lighting, positioned 50–70 cm from a webcam, looking directly at a glowing video feed while making expressions. Secondary mobile use: uploading a portrait or holding a phone at arm's length.
- **Why Honest Framing Matters:** Emotion recognition from 48×48 grayscale training data is inherently ambiguous. Overpromising ("AI reads your feelings!") breaks trust within seconds when a visitor raises an eyebrow and watches the label flicker. Sightline treats the model as an **instrument with known error bars**, not an oracle.

## Honest Model Truth (Non-Negotiable Disclosures)

Every metric displayed in Sightline must reflect the measured artifacts in this repository:

| Metric | Value | Source / Context |
|---|---|---|
| Architecture | EfficientNet-B0 (`4,016,515` params) | Fine-tuned on FER2013 (48×48 grayscale → 224×224 RGB) |
| Runtime | ONNX (client/local server inference) | v1 checkpoint deployed |
| FER2013 test accuracy (v1) | `67.3%` | Official test split (`7,178` images) |
| FER2013 macro F1 (v1) | `0.663` | Official test split |
| Posed webcam check (v1) | `50.0%` | 70 self-captured images (10 per class, 1 person) |
| Human label agreement (FER2013) | `~65%` | Upper bound due to noisy source labels |
| Strongest classes | `happy`, `surprise` | Highest live reliability |
| Weakest classes | `fear`, `sad`, `disgust` | `disgust` is 16.5× rarer than `happy` in training |

**Key known behaviors to communicate clearly:**
1. Predictions run per frame without heavy smoothing by default, so borderline expressions can shift or flicker.
2. Confidence percentages are softmax probabilities — they can read high (`80%+`) even when a class is wrong.
3. Face detection uses a frontal detector (best in even, front-facing light, 50–70 cm from camera).
4. Images never need to leave the user's machine when run locally; copy clearly states whether frames are processed on the local server.

## Core Capabilities & Scope

### In Scope (v1 Web App)
1. **Live Webcam Mode:** Start/stop camera stream, mirror toggle, pause/freeze current frame for careful inspection, bounding box overlay with top emotion + confidence pill.
2. **Portrait Upload Mode:** Drag-and-drop or file picker (`JPG`, `PNG`, `WebP`) to inspect static images; replace or clear photo cleanly.
3. **Live Probability Telemetry:** Ordered or fixed-order horizontal bar breakdown for all 7 emotions with tabular percentage readouts, latency (`ms`), detected face count, and active face selection when multiple faces appear.
4. **Honest Model Drawer / Reference Sheet:** On-demand compact disclosure panel (not a distracting marketing banner) showing the exact v1 accuracy table (`67.3%` FER2013, `50.0%` webcam check, `~65%` human agreement) and practical framing tips.
5. **Graceful Error & Edge States:** Idle/empty viewfinder, camera permission denied, no face detected, multiple faces detected, server/network error, paused/frozen frame.

### Out of Scope
- User accounts, login, cloud photo storage, or history sync.
- Multi-page marketing site, pricing, testimonials, or fake usage counters.
- Claims of psychological diagnosis, mood tracking, lie detection, or sentiment certainty.
- Model training UI or hyperparameter tuning controls.

## Success Criteria

- First-time visitor understands how to test a face (Start camera or Upload image) within 3 seconds.
- Skin tones render naturally against the matte warm-charcoal frame with crisp bounding-box legibility.
- All 7 emotion probabilities remain readable simultaneously without scrolling on standard desktop viewports (`1280×720` and above).
- Visitors can immediately verify the model's real accuracy (`67.3%` / `50.0%`) and limitations without digging through documentation.
- Zero layout jump as probability bars animate, latency numbers tick, or labels change length.
