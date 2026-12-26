# Real-Time Facial Expression Recognition (FER2013, EfficientNet-B0)

A real-time facial expression recognition application. An ImageNet-pretrained **EfficientNet-B0** is fine-tuned on the
**FER2013** dataset, evaluated on the official FER2013 test set, and served through the **Sightline** web app (ONNX
Runtime + FastAPI) as well as a local OpenCV webcam script.

Emotions: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`

```
FER2013 -> train one CNN (EfficientNet-B0) -> evaluate on the test set
        -> export to ONNX -> Sightline web app / Docker / Render (or local OpenCV demo)
```

## Sightline Web App & Deployment Pipeline

**Sightline** wraps the exported EfficientNet-B0 ONNX model (`requirements-deploy.txt`, no PyTorch at runtime) in a
lightweight FastAPI service with a live webcam and portrait upload UI.

### Quick Start

```bash
# 1. Activate environment
conda activate venv

# 2. Export the trained PyTorch checkpoint to ONNX (one-time)
python scripts/export_onnx.py

# 3. Run locally with auto-reload
uvicorn app.main:app --reload

# 4. Run the test suite
pytest
```

Open `http://127.0.0.1:8000` (health check at `GET /api/health`).

### Docker

```bash
docker compose up --build
```

Uses a multi-stage `python:3.12-slim` image running as non-root `appuser` (UID `10001`), read-only root filesystem with
`tmpfs: /tmp`, a `1g` memory limit, and a Python `HEALTHCHECK` against `/api/health`.

### One-Click Render Deployment

This repository includes a [`render.yaml`](render.yaml) blueprint (`env: docker`, `plan: free`,
`healthCheckPath: /api/health`, `autoDeploy: true`). Connect the repo in Render to deploy automatically.
Make sure `models/efficientnet_b0_fer2013.onnx` is available in your deployment source (see `.gitignore`).

### Honest Model Accuracy

| Evaluation | Accuracy | Notes |
|---|---|---|
| FER2013 test set (v1, deployed baseline) | `67.3%` | 7,178 official test images; Macro F1 `0.663` |
| FER2013 reference (v2, flip-TTA) | `67.97%` | Lower overfitting; disgust over-predicted vs v1 |
| Posed webcam check (v1) | `50.0%` | 70 self-captured images (10/class, 1 person) |

FER2013 labels are noisy (~65% human agreement), so Sightline presents predictions as probability estimates with known
error bars rather than certainties.

---

## Results

Two training recipes were run on the same data split and the same model.

| FER2013 test set (7,178 images) | v1 (baseline) | v2 (improved recipe) |
|---|---|---|
| Accuracy | 0.673 | 0.680 (with flip averaging) |
| Macro F1 | 0.663 | 0.637 |
| Best validation accuracy | 0.662 | 0.680 |
| Best validation macro-F1 | 0.641 | 0.628 |
| Train / validation accuracy gap | about 20 points | about 10 points |

- **Accuracy:** the difference between v1 and v2 is within noise (about +/-1.1 points at 95% for 7,178 images).
- **Overfitting:** clearly reduced in v2.
- **Disgust:** v2's lower macro-F1 comes almost entirely from this rare class. It predicts disgust about twice as often as v1,
  so its precision drops, while the other six classes stay the same or improve.
- **Webcam sanity check:** v1 reached 50.0% accuracy on 70 self-captured, one-person, posed images (10 per class). Happy and
  surprise work well; fear, angry and disgust are weak. v2 looked better in the live demo but was not scored numerically.
- **Why not higher?** FER2013 labels are noisy (human agreement is only around 65%), and the images are 48x48 grayscale.

The webcam score is only a rough indication. Details, figures and the full discussion are in the project report.

## Project structure

```
face_emotion_detection/
├── data/
│   ├── raw/fer2013/
│   │   ├── train/            angry, disgust, fear, happy, neutral, sad, surprise
│   │   └── test/             (same 7 folders)
│   ├── metadata/split.csv    created by split_dataset.py
│   └── webcam_test/          optional, created by capture_webcam_images.py
├── scripts/                  all Python scripts (see table below)
├── experiments/
│   ├── efficientnet_b0/      v1: config.yaml, checkpoints/best_model.pth, logs/
│   └── efficientnet_b0_v2/   v2: config.yaml, checkpoints/best_model.pth, logs/
├── reports/                  v1 results (metrics, curves, confusion matrix)
│   └── v2/                   v2 results
├── requirements.txt
└── README.md
```

## Setup

**1. Create an environment** (conda shown; any virtual environment works):

```
conda create -n virenv python=3.11
conda activate virenv
```

**2. Install PyTorch with CUDA first.** Pick the command for your GPU and CUDA version from <https://pytorch.org>.
Newer GPUs (for example the RTX 50-series) need a recent CUDA build of PyTorch. Training also runs on CPU, but it is very slow.

**3. Install the other packages:**

```
pip install -r requirements.txt
```

**4. Check that the GPU is visible:**

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Dataset

Download FER2013 from Kaggle: <https://www.kaggle.com/datasets/msambare/fer2013>, unzip it, and place the `train` and
`test` folders in `data/raw/fer2013/` so that, for example, `data/raw/fer2013/train/happy/` contains the happy images.
Check the dataset's page on Kaggle for its license terms.

Dataset facts: 35,887 grayscale images of 48x48 pixels (28,709 train, 7,178 test), strong class imbalance
(happy has 16.55 times more training images than disgust), and noisy labels.

## Usage

Run every command **from the project root** with the environment active.

### 1. Analyze the dataset and create the split

```
python scripts/analyze_dataset.py
python scripts/split_dataset.py
```

`analyze_dataset.py` writes `reports/dataset_summary.json`, `reports/class_distribution.png` and `reports/sample_images.png`.
`split_dataset.py` splits the train folder 90% train / 10% validation (stratified, seed 42), adds the test folder unchanged,
and saves `data/metadata/split.csv`. No image files are moved.

### 2. Train and evaluate (v1, baseline)

```
python scripts/train.py
python scripts/evaluate.py
```

### 3. Train and evaluate (v2, improved recipe)

```
python scripts/train.py    --config experiments/efficientnet_b0_v2/config.yaml
python scripts/evaluate.py --config experiments/efficientnet_b0_v2/config.yaml --tta
```

`--tta` averages each test image's prediction with its horizontally flipped copy. v2 writes everything to
`experiments/efficientnet_b0_v2/` and `reports/v2/`, so v1 files are never overwritten.

### 4. Live webcam demo

```
python scripts/webcam_predict.py --checkpoint experiments/efficientnet_b0_v2/checkpoints/best_model.pth
```

Press `q` in the video window to quit. Without `--checkpoint` the v1 model is used.

| Option | Meaning |
|---|---|
| `--checkpoint PATH` | model checkpoint to load |
| `--camera N` | camera index (try `1` if the default camera does not open) |
| `--min-face N` | smallest face size in pixels to detect (default 80; try 60 for smaller faces) |

For best results, face the camera in good, front-facing light, sit about 50 to 70 cm away, and use clear expressions.

### 5. Optional: measure accuracy on your own webcam images

```
python scripts/capture_webcam_images.py
python scripts/evaluate_webcam.py --checkpoint experiments/efficientnet_b0_v2/checkpoints/best_model.pth --tag _v2
python scripts/diagnose_webcam.py
```

In `capture_webcam_images.py`, **make and hold the expression first, then press the matching key**:
`1` angry, `2` disgust, `3` fear, `4` happy, `5` sad, `6` surprise, `7` neutral, `q` to quit. Crops are saved in
`data/webcam_test/<emotion>/`. Wrong labels at this step are the most common reason for a very low webcam score.
Never train or tune on these images; use them only for testing. `diagnose_webcam.py` prints per-image predictions
and compares brightness and contrast with FER2013.

## Scripts

| Script | What it does |
|---|---|
| `analyze_dataset.py` | counts images, checks sizes and corrupted files, plots class distribution and samples |
| `split_dataset.py` | stratified 90/10 train/validation split, writes `split.csv` |
| `utils.py` | class order, ImageNet statistics, config loading, seeding, logging, curve plots |
| `dataset.py` | dataset class, transforms (including strong augmentation for v2), dataloaders, class weights |
| `model.py` | builds EfficientNet-B0 with a 7-class head; freeze and unfreeze helpers |
| `train.py` | two-phase training, validation each epoch, best checkpoint by validation macro-F1, early stopping |
| `evaluate.py` | one-time evaluation on the FER2013 test set: metrics, classification report, confusion matrix |
| `webcam_predict.py` | live webcam application |
| `capture_webcam_images.py` | saves labelled webcam face crops |
| `evaluate_webcam.py` | accuracy and confusion matrix on the saved webcam crops |
| `diagnose_webcam.py` | debugging and comparison of preprocessing variants |

## Method

- **Model:** torchvision EfficientNet-B0 with ImageNet weights. The 1000-class classifier is replaced by
  `Dropout -> Linear(1280 -> 7)`. Total parameters: 4,016,515.
- **Preprocessing:** gray to RGB, resize to 224x224, normalize with ImageNet mean and std. The same transform is used for
  validation, testing and the webcam. Only training images get random augmentation.
- **Phase 1 (epochs 1-5):** the feature extractor is frozen; only the classifier (8,967 parameters) trains at learning rate 1e-3.
- **Phase 2 (up to 25 more epochs):** the last 3 feature blocks and the classifier are fine-tuned (3,164,707 parameters) at 1e-4.
- **Optimizer and loss:** AdamW, cross-entropy weighted by inverse class frequency (disgust gets about 9x weight).
- **Model selection:** best validation macro-F1, with early stopping. The test set is never used for training,
  validation, tuning or choosing the epoch.

| Setting | v1 | v2 |
|---|---|---|
| Augmentation | flip, rotation | crop/zoom, shifts, brightness/contrast jitter, random erasing |
| Label smoothing | none | 0.1 |
| LR schedule (phase 2) | halve on plateau | cosine decay |
| Weight decay / dropout | 0.0001 / 0.2 | 0.01 / 0.3 |
| Frozen BatchNorm in phase 2 | no | yes |
| Early stopping patience | 5 | 8 |

Changing a setting means editing the experiment's `config.yaml`; no code changes are needed.

**Label order** is fixed in `utils.py` as `angry, disgust, fear, happy, sad, surprise, neutral` (index 0 to 6). It is not
alphabetical. Always use this list when you load a checkpoint in your own code.

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` prints `False` | install a PyTorch build with CUDA support for your GPU (see Setup) |
| `import cv2` fails with a NumPy error | `pip install -U "opencv-python>=4.10,<5"` |
| Camera does not open | close other apps using the camera, try `--camera 1`, check Windows camera privacy settings |
| No box appears on your face | face the camera in good light, try `--min-face 60` |
| DataLoader or multiprocessing error on Windows | set `num_workers: 0` in `config.yaml` |
| CUDA out of memory | set `batch_size: 16` in `config.yaml` |
| `No module named 'utils'` or `'webcam_predict'` | run commands from the project root and keep all scripts in `scripts/` |
| `unrecognized arguments: --config` | `train.py` or `evaluate.py` is an old version; use the current files |
| TensorBoard import error | ignore it; TensorBoard is optional and `train.py` skips it |

## Limitations

- FER2013 labels are noisy, so accuracy around 67-68% is close to what this dataset allows for a single small model.
- Webcam images differ from FER2013 (lighting, resolution, posed expressions), so live accuracy is lower than test accuracy.
- The webcam test set is small, one person, one session; treat its score as a rough indication.
- Face detection uses OpenCV's Haar cascade, which works best on frontal, well-lit faces.
- Predictions are made per frame without smoothing, so labels can flicker, and confidence values are overconfident.
- Both models' test results have been seen, so any further tuning should be judged on the validation split only.

## Possible next steps

- Softer class weights to reduce disgust over-prediction in v2 (judge on validation).
- A larger webcam test set with several people and lighting conditions.
- Averaging predictions over the last few frames; a stronger face detector.
- Cleaner labels (FER+), mixup/cutmix, or averaging v1 and v2 probabilities.
- Optional: a small custom CNN baseline and a Streamlit interface.

## Version control note

Do not commit the dataset or large generated files. A typical `.gitignore` would exclude `data/`, `*.pth`,
`experiments/*/checkpoints/`, `experiments/*/logs/tensorboard/`, `.venv/` and `__pycache__/`.

## Acknowledgements

- FER2013 dataset, as distributed on Kaggle: <https://www.kaggle.com/datasets/msambare/fer2013>
- EfficientNet-B0 architecture and ImageNet weights via torchvision.
- OpenCV Haar cascade face detector.
