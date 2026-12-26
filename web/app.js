/**
 * Manodrishti — Frontend application (zero-build ES module).
 * Integrates with FastAPI ONNX backend:
 *   GET  /api/health
 *   GET  /api/model-info
 *   POST /api/predict        (FormData file)
 *   POST /api/predict-frame  (JSON { image: dataUrl })
 */

import { createIcon, hydrateIcons } from "./icons.js";

const CLASS_NAMES = [
  "angry",
  "disgust",
  "fear",
  "happy",
  "sad",
  "surprise",
  "neutral",
];

const EMOTION_COLORS = {
  angry: "#E0685A",
  disgust: "#84B36B",
  fear: "#B886D9",
  happy: "#E8B24B",
  sad: "#7A91D4",
  surprise: "#62B4E8",
  neutral: "#A69E94",
};

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_FRAME_WIDTH = 960;
const FRAME_INTERVAL_MS = 250;
const JPEG_QUALITY = 0.82;

const state = {
  mode: "webcam", // "webcam" | "upload"
  stream: null,
  cameraActive: false,
  paused: false,
  mirror: true,
  permissionDenied: false,
  hasUploadedImage: false,
  uploadedFile: null,
  objectUrl: null,
  minFaceSize: 60,
  smoothingEnabled: true,
  smoothingAlpha: 0.45,
  emaProbs: null,
  missedFrames: 0,
  inFlight: false,
  loopTimer: null,
  retryTimer: null,
  faces: [],
  renderedBoxes: [], // screen-space boxes for hit testing
  selectedFaceIndex: 0,
  imageSize: null,
  inferenceMs: null,
  apiHealthy: false,
  lastError: null,
  modelInfo: null,
  drawerOpen: false,
};

// Offscreen canvas for frame capture
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

// DOM references
const el = {
  modeWebcam: document.getElementById("mode-webcam"),
  modeUpload: document.getElementById("mode-upload"),
  btnModelNotes: document.getElementById("btn-model-notes"),
  btnInlineNotes: document.getElementById("btn-inline-notes"),
  modelVersionTag: document.getElementById("model-version-tag"),

  viewfinder: document.getElementById("viewfinder"),
  video: document.getElementById("video-feed"),
  uploadedImage: document.getElementById("uploaded-image"),
  overlayCanvas: document.getElementById("overlay-canvas"),
  stageBadge: document.getElementById("stage-badge"),
  stageBadgeDot: document.getElementById("stage-badge-dot"),
  stageBadgeText: document.getElementById("stage-badge-text"),
  noFaceHint: document.getElementById("no-face-hint"),
  dropVeil: document.getElementById("drop-veil"),

  overlayIdleWebcam: document.getElementById("overlay-idle-webcam"),
  overlayIdleUpload: document.getElementById("overlay-idle-upload"),
  overlayPermissionDenied: document.getElementById("overlay-permission-denied"),
  overlayError: document.getElementById("overlay-error"),
  errorTitle: document.getElementById("error-title"),
  errorBody: document.getElementById("error-body"),

  btnIdleStart: document.getElementById("btn-idle-start"),
  btnIdleUpload: document.getElementById("btn-idle-upload"),
  btnIdleBrowse: document.getElementById("btn-idle-browse"),
  btnDeniedRetry: document.getElementById("btn-denied-retry"),
  btnDeniedUpload: document.getElementById("btn-denied-upload"),
  btnErrorRetry: document.getElementById("btn-error-retry"),
  btnErrorDismiss: document.getElementById("btn-error-dismiss"),

  fileInput: document.getElementById("file-input"),
  webcamControls: document.getElementById("webcam-controls"),
  uploadControls: document.getElementById("upload-controls"),

  btnToggleCamera: document.getElementById("btn-toggle-camera"),
  cameraBtnIcon: document.getElementById("camera-btn-icon"),
  cameraBtnLabel: document.getElementById("camera-btn-label"),
  btnPause: document.getElementById("btn-pause"),
  pauseBtnIcon: document.getElementById("pause-btn-icon"),
  pauseBtnLabel: document.getElementById("pause-btn-label"),
  btnMirror: document.getElementById("btn-mirror"),
  btnSnapshotWebcam: document.getElementById("btn-snapshot-webcam"),
  snapshotWebcamIcon: document.getElementById("snapshot-webcam-icon"),
  snapshotWebcamLabel: document.getElementById("snapshot-webcam-label"),

  btnUploadTrigger: document.getElementById("btn-upload-trigger"),
  uploadBtnLabel: document.getElementById("upload-btn-label"),
  btnClearImage: document.getElementById("btn-clear-image"),
  btnSnapshotUpload: document.getElementById("btn-snapshot-upload"),
  snapshotUploadIcon: document.getElementById("snapshot-upload-icon"),
  snapshotUploadLabel: document.getElementById("snapshot-upload-label"),

  minFaceSelect: document.getElementById("min-face-select"),
  emaControl: document.getElementById("ema-control"),
  btnEmaToggle: document.getElementById("btn-ema-toggle"),
  emaAlpha: document.getElementById("ema-alpha"),
  emaAlphaValue: document.getElementById("ema-alpha-value"),

  telemetryStateLabel: document.getElementById("telemetry-state-label"),
  dominantSwatch: document.getElementById("dominant-swatch"),
  dominantLabel: document.getElementById("dominant-label"),
  dominantScore: document.getElementById("dominant-score"),

  faceSelectorSection: document.getElementById("face-selector-section"),
  multiFaceSummary: document.getElementById("multi-face-summary"),
  faceSelectorRow: document.getElementById("face-selector-row"),

  smoothingCaption: document.getElementById("smoothing-caption"),
  probList: document.getElementById("prob-list"),

  metricFaces: document.getElementById("metric-faces"),
  metricLatency: document.getElementById("metric-latency"),
  metricFrame: document.getElementById("metric-frame"),
  metricCoords: document.getElementById("metric-coords"),

  apiStatusDot: document.getElementById("api-status-dot"),
  apiStatusText: document.getElementById("api-status-text"),

  drawerBackdrop: document.getElementById("drawer-backdrop"),
  modelDrawer: document.getElementById("model-drawer"),
  btnDrawerClose: document.getElementById("btn-drawer-close"),
  drawerDescription: document.getElementById("drawer-description"),
  benchTbody: document.getElementById("bench-tbody"),
  specArch: document.getElementById("spec-arch"),
  specRuntime: document.getElementById("spec-runtime"),
  specInput: document.getElementById("spec-input"),
  specVersion: document.getElementById("spec-version"),
  limitsList: document.getElementById("limits-list"),
};

// Map of emotion -> row DOM elements for smooth width transitions without re-creating nodes
const probRowNodes = new Map();

function buildProbList() {
  el.probList.replaceChildren();
  probRowNodes.clear();

  for (const emotion of CLASS_NAMES) {
    const li = document.createElement("li");
    li.className = "prob-row";
    li.dataset.emotion = emotion;

    const top = document.createElement("div");
    top.className = "prob-row-top";

    const nameWrap = document.createElement("span");
    nameWrap.className = "prob-name-wrap";

    const swatch = document.createElement("span");
    swatch.className = "swatch-sm";
    swatch.style.backgroundColor = EMOTION_COLORS[emotion];
    swatch.setAttribute("aria-hidden", "true");

    const name = document.createElement("span");
    name.className = "prob-name";
    name.textContent = emotion;

    nameWrap.append(swatch, name);

    const pct = document.createElement("span");
    pct.className = "prob-pct";
    pct.textContent = "0.0%";

    top.append(nameWrap, pct);

    const track = document.createElement("div");
    track.className = "prob-track";

    const fill = document.createElement("div");
    fill.className = "prob-fill";
    fill.style.backgroundColor = EMOTION_COLORS[emotion];
    track.appendChild(fill);

    li.append(top, track);
    el.probList.appendChild(li);

    probRowNodes.set(emotion, { li, pct, fill });
  }
}

function setIconSlot(container, iconName, size = 15) {
  container.replaceChildren(createIcon(iconName, { size }));
}

function formatPct(value) {
  const num = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  return `${(num * 100).toFixed(1)}%`;
}

function resetEma() {
  state.emaProbs = null;
  state.missedFrames = 0;
}

function clearCanvas() {
  const ctx = el.overlayCanvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, el.overlayCanvas.width, el.overlayCanvas.height);
  state.renderedBoxes = [];
  el.overlayCanvas.classList.remove("is-interactive");
}

function computeContainedRect(containerW, containerH, mediaW, mediaH) {
  if (!mediaW || !mediaH || !containerW || !containerH) {
    return { offsetX: 0, offsetY: 0, drawW: containerW, drawH: containerH };
  }
  const mediaAspect = mediaW / mediaH;
  const containerAspect = containerW / containerH;
  let drawW = containerW;
  let drawH = containerH;
  let offsetX = 0;
  let offsetY = 0;

  if (mediaAspect > containerAspect) {
    drawH = containerW / mediaAspect;
    offsetY = (containerH - drawH) / 2;
  } else {
    drawW = containerH * mediaAspect;
    offsetX = (containerW - drawW) / 2;
  }
  return { offsetX, offsetY, drawW, drawH };
}

function getActiveMediaDimensions() {
  if (state.mode === "webcam" && state.cameraActive && el.video.videoWidth > 0) {
    return { width: el.video.videoWidth, height: el.video.videoHeight };
  }
  if (state.mode === "upload" && state.hasUploadedImage && el.uploadedImage.naturalWidth > 0) {
    return { width: el.uploadedImage.naturalWidth, height: el.uploadedImage.naturalHeight };
  }
  if (state.imageSize && state.imageSize.width > 0) {
    return { width: state.imageSize.width, height: state.imageSize.height };
  }
  return null;
}

function drawOverlay() {
  const canvas = el.overlayCanvas;
  const rect = el.viewfinder.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const targetW = Math.max(1, Math.round(rect.width * dpr));
  const targetH = Math.max(1, Math.round(rect.height * dpr));

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  state.renderedBoxes = [];
  const mediaDims = getActiveMediaDimensions();
  const hasMedia =
    (state.mode === "webcam" && state.cameraActive) ||
    (state.mode === "upload" && state.hasUploadedImage);

  if (!hasMedia || !mediaDims || state.faces.length === 0) {
    canvas.classList.remove("is-interactive");
    return;
  }

  const sourceW = state.imageSize?.width || mediaDims.width;
  const sourceH = state.imageSize?.height || mediaDims.height;
  const { offsetX, offsetY, drawW, drawH } = computeContainedRect(
    rect.width,
    rect.height,
    mediaDims.width,
    mediaDims.height
  );

  const scaleX = drawW / sourceW;
  const scaleY = drawH / sourceH;
  const mirrorActive = state.mode === "webcam" && state.mirror;
  const multi = state.faces.length > 1;

  state.faces.forEach((face, idx) => {
    const isSelected = idx === state.selectedFaceIndex;
    const color = EMOTION_COLORS[face.emotion] || EMOTION_COLORS.neutral;

    const w = face.bbox.w * scaleX;
    const h = face.bbox.h * scaleY;
    const x = mirrorActive
      ? offsetX + drawW - (face.bbox.x + face.bbox.w) * scaleX
      : offsetX + face.bbox.x * scaleX;
    const y = offsetY + face.bbox.y * scaleY;

    state.renderedBoxes.push({ x, y, w, h, index: idx });

    ctx.save();
    ctx.globalAlpha = isSelected || !multi ? 1 : 0.7;
    ctx.strokeStyle = color;
    ctx.lineWidth = multi ? (isSelected ? 2.5 : 1.5) : 2;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 2);
    ctx.stroke();

    // Emotion label pill with #121110 dark ink
    const pillText = `${face.emotion}  ${formatPct(face.confidence)}`;
    ctx.font = '500 12px "Instrument Sans", "Segoe UI", system-ui, sans-serif';
    const textMetrics = ctx.measureText(pillText);
    const padX = 8;
    const pillH = 22;
    const pillW = Math.ceil(textMetrics.width) + padX * 2;
    const pillX = Math.max(offsetX, Math.min(offsetX + drawW - pillW, x));
    const pillY = y >= offsetY + pillH + 4 ? y - pillH - 4 : y + 4;

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, pillH, 4);
    ctx.fill();

    ctx.fillStyle = "#121110";
    ctx.textBaseline = "middle";
    ctx.fillText(pillText, pillX + padX, pillY + pillH / 2 + 0.5);

    // Numeric index badge (#1, #2) when multiple faces are detected
    if (multi) {
      const idxText = `#${idx + 1}`;
      ctx.font = '500 11px "IBM Plex Mono", ui-monospace, monospace';
      const idxW = Math.ceil(ctx.measureText(idxText).width) + 10;
      const idxH = 20;
      const idxX = Math.min(offsetX + drawW - idxW, x + w - idxW);
      const idxY = y + 4;
      ctx.fillStyle = isSelected ? "#E8A855" : "#1A1816";
      ctx.beginPath();
      ctx.roundRect(idxX, idxY, idxW, idxH, 4);
      ctx.fill();
      if (!isSelected) {
        ctx.strokeStyle = "#544D46";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      ctx.fillStyle = isSelected ? "#121110" : "#F2EDE6";
      ctx.textBaseline = "middle";
      ctx.fillText(idxText, idxX + 5, idxY + idxH / 2 + 0.5);
    }

    ctx.restore();
  });

  canvas.classList.toggle("is-interactive", multi);
}

function updateTelemetry() {
  const hasMedia =
    (state.mode === "webcam" && state.cameraActive) ||
    (state.mode === "upload" && state.hasUploadedImage);

  // Smoothing caption
  if (state.mode === "webcam" && state.smoothingEnabled) {
    el.smoothingCaption.textContent = `EMA α=${state.smoothingAlpha.toFixed(2)}`;
  } else if (state.mode === "webcam") {
    el.smoothingCaption.textContent = "Raw frame";
  } else {
    el.smoothingCaption.textContent = "Single pass";
  }

  // State label
  if (state.lastError) {
    el.telemetryStateLabel.textContent = "Offline";
  } else if (state.permissionDenied && state.mode === "webcam") {
    el.telemetryStateLabel.textContent = "Camera blocked";
  } else if (state.mode === "webcam" && state.cameraActive && state.paused) {
    el.telemetryStateLabel.textContent = "Paused";
  } else if (state.mode === "webcam" && state.cameraActive) {
    el.telemetryStateLabel.textContent = "Live";
  } else if (state.mode === "upload" && state.hasUploadedImage) {
    el.telemetryStateLabel.textContent = "Static";
  } else {
    el.telemetryStateLabel.textContent = "Idle";
  }

  // Multi-face selector
  if (state.faces.length > 1) {
    el.faceSelectorSection.hidden = false;
    el.multiFaceSummary.textContent = `${state.faces.length} faces detected`;
    el.faceSelectorRow.replaceChildren();
    state.faces.forEach((face, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "face-pill";
      if (idx === state.selectedFaceIndex) {
        btn.classList.add("is-selected");
      }
      btn.setAttribute("aria-pressed", String(idx === state.selectedFaceIndex));
      btn.textContent = `Face ${idx + 1}`;
      btn.addEventListener("click", () => {
        state.selectedFaceIndex = idx;
        resetEma();
        updateTelemetry();
        drawOverlay();
      });
      el.faceSelectorRow.appendChild(btn);
    });
  } else {
    el.faceSelectorSection.hidden = true;
  }

  const activeFace =
    state.faces.length > 0
      ? state.faces[Math.min(state.selectedFaceIndex, state.faces.length - 1)]
      : null;

  if (!activeFace) {
    el.dominantSwatch.style.backgroundColor = "var(--border-strong)";
    if (state.lastError) {
      el.dominantLabel.textContent = "Offline";
    } else if (hasMedia) {
      el.dominantLabel.textContent = "No face";
    } else {
      el.dominantLabel.textContent = "Waiting for input";
    }
    el.dominantScore.textContent = "—";

    for (const emotion of CLASS_NAMES) {
      const row = probRowNodes.get(emotion);
      if (!row) continue;
      row.li.classList.remove("is-top");
      row.fill.style.width = "0%";
      row.pct.textContent = "0.0%";
      el.probList.appendChild(row.li);
    }
  } else {
    const color = EMOTION_COLORS[activeFace.emotion] || EMOTION_COLORS.neutral;
    el.dominantSwatch.style.backgroundColor = color;
    el.dominantLabel.textContent = activeFace.emotion;
    el.dominantScore.textContent = formatPct(activeFace.confidence);

    // Rank probabilities descending for scannability
    const ranked = CLASS_NAMES.slice().sort(
      (a, b) => (activeFace.probabilities[b] || 0) - (activeFace.probabilities[a] || 0)
    );

    ranked.forEach((emotion, rank) => {
      const row = probRowNodes.get(emotion);
      if (!row) return;
      const prob = activeFace.probabilities[emotion] || 0;
      row.li.classList.toggle("is-top", rank === 0);
      row.fill.style.width = `${(Math.max(0, Math.min(1, prob)) * 100).toFixed(2)}%`;
      row.pct.textContent = formatPct(prob);
      el.probList.appendChild(row.li);
    });
  }

  // Metrics grid
  el.metricFaces.textContent = String(state.faces.length);
  el.metricLatency.textContent =
    state.inferenceMs !== null ? `${Math.round(state.inferenceMs)} ms` : "—";
  el.metricFrame.textContent =
    state.imageSize && state.imageSize.width
      ? `${state.imageSize.width}×${state.imageSize.height}`
      : "—";
  el.metricCoords.textContent = activeFace
    ? `x:${activeFace.bbox.x} y:${activeFace.bbox.y}`
    : "—";
}

function updateUI() {
  const isWebcam = state.mode === "webcam";
  const isUpload = state.mode === "upload";
  const hasMedia =
    (isWebcam && state.cameraActive) || (isUpload && state.hasUploadedImage);

  // Mode toggle
  el.modeWebcam.classList.toggle("is-active", isWebcam);
  el.modeWebcam.setAttribute("aria-pressed", String(isWebcam));
  el.modeUpload.classList.toggle("is-active", isUpload);
  el.modeUpload.setAttribute("aria-pressed", String(isUpload));

  // Controls visibility
  el.webcamControls.hidden = !isWebcam;
  el.uploadControls.hidden = !isUpload;
  el.emaControl.hidden = !isWebcam;

  // Media elements
  el.video.hidden = !(isWebcam && state.cameraActive);
  el.video.classList.toggle("is-mirrored", state.mirror);
  el.uploadedImage.hidden = !(isUpload && state.hasUploadedImage);

  // Stage overlays
  el.overlayError.hidden = !state.lastError;
  el.overlayPermissionDenied.hidden = !(
    !state.lastError &&
    isWebcam &&
    state.permissionDenied &&
    !state.cameraActive
  );
  el.overlayIdleWebcam.hidden = !(
    !state.lastError &&
    isWebcam &&
    !state.permissionDenied &&
    !state.cameraActive
  );
  el.overlayIdleUpload.hidden = !(
    !state.lastError &&
    isUpload &&
    !state.hasUploadedImage
  );

  // Live / Paused badge
  if (isWebcam && state.cameraActive && !state.lastError) {
    el.stageBadge.hidden = false;
    el.stageBadgeDot.classList.toggle("is-live", !state.paused);
    el.stageBadgeDot.classList.toggle("is-paused", state.paused);
    el.stageBadgeText.textContent = state.paused ? "Paused" : "Live";
  } else {
    el.stageBadge.hidden = true;
  }

  // No-face hint
  el.noFaceHint.hidden = !(
    !state.lastError &&
    hasMedia &&
    state.faces.length === 0 &&
    state.inferenceMs !== null
  );

  // Webcam buttons
  if (state.cameraActive) {
    setIconSlot(el.cameraBtnIcon, "camera-off", 15);
    el.cameraBtnLabel.textContent = "Stop camera";
    el.btnToggleCamera.classList.remove("btn-primary");
    el.btnToggleCamera.classList.add("btn-secondary");
  } else {
    setIconSlot(el.cameraBtnIcon, "camera", 15);
    el.cameraBtnLabel.textContent = "Start camera";
    el.btnToggleCamera.classList.add("btn-primary");
    el.btnToggleCamera.classList.remove("btn-secondary");
  }

  el.btnPause.disabled = !state.cameraActive;
  if (state.paused) {
    setIconSlot(el.pauseBtnIcon, "play", 15);
    el.pauseBtnLabel.textContent = "Resume live";
    el.btnPause.classList.add("btn-primary");
    el.btnPause.classList.remove("btn-secondary");
  } else {
    setIconSlot(el.pauseBtnIcon, "pause", 15);
    el.pauseBtnLabel.textContent = "Pause frame";
    el.btnPause.classList.remove("btn-primary");
    el.btnPause.classList.add("btn-secondary");
  }

  el.btnMirror.disabled = !state.cameraActive || state.paused;
  el.btnMirror.classList.toggle("is-toggled", state.mirror);
  el.btnMirror.setAttribute("aria-pressed", String(state.mirror));
  el.btnSnapshotWebcam.disabled = !state.cameraActive;

  // Upload buttons
  el.uploadBtnLabel.textContent = state.hasUploadedImage ? "Replace image" : "Upload image";
  el.btnClearImage.disabled = !state.hasUploadedImage;
  el.btnSnapshotUpload.disabled = !state.hasUploadedImage;

  // EMA controls
  el.btnEmaToggle.classList.toggle("is-toggled", state.smoothingEnabled);
  el.btnEmaToggle.setAttribute("aria-pressed", String(state.smoothingEnabled));
  el.emaAlpha.disabled = !state.smoothingEnabled;
  el.emaAlphaValue.textContent = state.smoothingAlpha.toFixed(2);

  // API status strip
  el.apiStatusDot.classList.toggle("is-live", state.apiHealthy && !state.lastError);
  el.apiStatusDot.classList.toggle("is-danger", Boolean(state.lastError));

  updateTelemetry();
  drawOverlay();
}

function showError(title, body) {
  state.lastError = { title, body };
  el.errorTitle.textContent = title;
  el.errorBody.textContent = body;
  el.apiStatusText.textContent = "Offline";
  updateUI();
}

function clearError() {
  state.lastError = null;
  if (state.apiHealthy) {
    el.apiStatusText.textContent = "Ready";
  }
  updateUI();
}

function applyEma(rawFaces) {
  if (!state.smoothingEnabled || state.mode !== "webcam" || rawFaces.length === 0) {
    if (rawFaces.length === 0) {
      state.missedFrames += 1;
      if (state.missedFrames >= 3) {
        state.emaProbs = null;
      }
    } else {
      state.missedFrames = 0;
    }
    return rawFaces;
  }

  state.missedFrames = 0;
  const idx = Math.min(state.selectedFaceIndex, rawFaces.length - 1);
  const target = rawFaces[idx];
  const alpha = state.smoothingAlpha;

  if (!state.emaProbs) {
    state.emaProbs = { ...target.probabilities };
  } else {
    let sum = 0;
    for (const c of CLASS_NAMES) {
      const nextVal = alpha * (target.probabilities[c] || 0) + (1 - alpha) * (state.emaProbs[c] || 0);
      state.emaProbs[c] = nextVal;
      sum += nextVal;
    }
    if (sum > 0) {
      for (const c of CLASS_NAMES) {
        state.emaProbs[c] /= sum;
      }
    }
  }

  let bestClass = CLASS_NAMES[0];
  let bestProb = -1;
  for (const c of CLASS_NAMES) {
    if (state.emaProbs[c] > bestProb) {
      bestProb = state.emaProbs[c];
      bestClass = c;
    }
  }

  return rawFaces.map((face, i) => {
    if (i !== idx) return face;
    return {
      ...face,
      emotion: bestClass,
      confidence: bestProb,
      probabilities: { ...state.emaProbs },
    };
  });
}

function normalizeFaces(data) {
  const raw = Array.isArray(data.faces) ? data.faces : [];
  return raw
    .map((face) => {
      if (!face || typeof face !== "object") return null;
      const rawBox = face.box || face.bbox;
      if (!rawBox || typeof rawBox !== "object") return null;
      const emotion = face.label || face.emotion || "neutral";
      return {
        bbox: {
          x: Number(rawBox.x) || 0,
          y: Number(rawBox.y) || 0,
          w: Number(rawBox.w) || 0,
          h: Number(rawBox.h) || 0,
        },
        emotion: String(emotion),
        confidence: Number(face.confidence) || 0,
        probabilities: face.probabilities && typeof face.probabilities === "object"
          ? face.probabilities
          : {},
      };
    })
    .filter(
      (face) => face && Math.min(face.bbox.w, face.bbox.h) >= state.minFaceSize
    );
}

function extractImageSize(data, fallback) {
  if (data && typeof data.image_width === "number" && typeof data.image_height === "number") {
    return { width: data.image_width, height: data.image_height };
  }
  if (data && data.image_size && typeof data.image_size.width === "number") {
    return data.image_size;
  }
  return fallback;
}

async function fetchHealthAndModelInfo() {
  try {
    const [healthRes, infoRes] = await Promise.all([
      fetch("/api/health", { cache: "no-store" }),
      fetch("/api/model-info", { cache: "no-store" }),
    ]);

    if (!healthRes.ok) {
      throw new Error(`Health check failed (${healthRes.status})`);
    }

    const health = await healthRes.json();
    state.apiHealthy = Boolean(health.model_loaded !== false);
    el.apiStatusText.textContent = state.apiHealthy ? "Ready" : "Model unavailable";

    if (health.version) {
      el.modelVersionTag.textContent = String(health.version);
      el.specVersion.textContent = String(health.version);
    }

    if (infoRes.ok) {
      const info = await infoRes.json();
      state.modelInfo = info;
      populateModelDrawer(info);
    }
  } catch {
    state.apiHealthy = false;
    el.apiStatusText.textContent = "Server offline";
  }
  updateUI();
}

function populateModelDrawer(info) {
  if (!info || typeof info !== "object") return;

  if (info.checkpoint_epoch !== undefined && info.checkpoint_epoch !== null) {
    const v = `v1 · ep ${info.checkpoint_epoch}`;
    el.modelVersionTag.textContent = v;
    el.specVersion.textContent = v;
  } else if (info.model_version || info.version) {
    const v = String(info.model_version || info.version);
    el.modelVersionTag.textContent = v;
    el.specVersion.textContent = v;
  }
  if (info.architecture) {
    el.specArch.textContent = String(info.architecture);
  }
  if (info.runtime) {
    el.specRuntime.textContent = String(info.runtime);
  }
  if (info.dataset) {
    el.specInput.textContent = String(info.dataset);
  }

  // Safely rebuild benchmark rows from backend metrics dict when present
  const metrics = info.metrics;
  if (metrics && typeof metrics === "object" && !Array.isArray(metrics)) {
    const rows = [
      ["FER2013 Test Accuracy", metrics.fer2013_test_accuracy, "Official 7,178-image test split (v1)"],
      ["FER2013 Macro F1", metrics.fer2013_macro_f1, "Unweighted average across 7 classes"],
      ["Posed Webcam Check", metrics.posed_webcam_accuracy, "70 self-captured images (10/class)"],
      ["Human Agreement (Ref.)", metrics.human_agreement_estimate, "Approximate ceiling on noisy FER2013 labels"],
    ].filter(([, val]) => typeof val === "number");

    if (rows.length > 0) {
      el.benchTbody.replaceChildren();
      for (const [label, val, note] of rows) {
        const tr = document.createElement("tr");
        const tdName = document.createElement("td");
        tdName.textContent = label;
        const tdScore = document.createElement("td");
        tdScore.className = "mono-cell";
        tdScore.textContent = `${(val * 100).toFixed(1)}%`;
        const tdNotes = document.createElement("td");
        tdNotes.textContent = note;
        tr.append(tdName, tdScore, tdNotes);
        el.benchTbody.appendChild(tr);
      }
    }
  }

  const notes = info.limitations || info.notes;
  if (Array.isArray(notes) && notes.length > 0) {
    el.limitsList.replaceChildren();
    for (const note of notes) {
      const li = document.createElement("li");
      li.textContent = String(note);
      el.limitsList.appendChild(li);
    }
  }
}

function stopLoop() {
  if (state.loopTimer !== null) {
    window.clearTimeout(state.loopTimer);
    state.loopTimer = null;
  }
  if (state.retryTimer !== null) {
    window.clearTimeout(state.retryTimer);
    state.retryTimer = null;
  }
}

function scheduleNextFrame(delayMs = FRAME_INTERVAL_MS) {
  stopLoop();
  if (state.mode !== "webcam" || !state.cameraActive || state.paused || state.lastError) {
    return;
  }
  state.loopTimer = window.setTimeout(() => {
    void captureAndPredictFrame();
  }, delayMs);
}

async function captureAndPredictFrame() {
  if (
    state.inFlight ||
    state.mode !== "webcam" ||
    !state.cameraActive ||
    state.paused ||
    el.video.readyState < 2 ||
    el.video.videoWidth === 0
  ) {
    return;
  }

  const srcW = el.video.videoWidth;
  const srcH = el.video.videoHeight;
  const scale = srcW > MAX_FRAME_WIDTH ? MAX_FRAME_WIDTH / srcW : 1;
  const dstW = Math.round(srcW * scale);
  const dstH = Math.round(srcH * scale);

  captureCanvas.width = dstW;
  captureCanvas.height = dstH;
  captureCtx.drawImage(el.video, 0, 0, dstW, dstH);

  const dataUrl = captureCanvas.toDataURL("image/jpeg", JPEG_QUALITY);
  state.inFlight = true;
  const t0 = performance.now();

  try {
    const res = await fetch("/api/predict-frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl, min_face: state.minFaceSize }),
    });

    if (res.status === 429) {
      const retryAfter = Number(res.headers.get("Retry-After")) || 2;
      showError(
        "Rate limit reached",
        `Too many frames sent in a short window. Waiting ${retryAfter}s before retrying.`
      );
      stopLoop();
      state.retryTimer = window.setTimeout(() => {
        state.retryTimer = null;
        if (state.mode === "webcam" && state.cameraActive && !state.paused) {
          clearError();
          scheduleNextFrame(FRAME_INTERVAL_MS);
        }
      }, retryAfter * 1000);
      return;
    }

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const data = await res.json();
    state.apiHealthy = true;
    el.apiStatusText.textContent = "Ready";

    // Discard result if user paused or stopped while request was in flight
    if (!state.cameraActive || state.paused || state.mode !== "webcam") {
      return;
    }

    const filtered = normalizeFaces(data);
    state.imageSize = extractImageSize(data, { width: dstW, height: dstH });
    state.inferenceMs =
      typeof data.inference_ms === "number" ? data.inference_ms : performance.now() - t0;

    if (state.selectedFaceIndex >= filtered.length) {
      state.selectedFaceIndex = 0;
    }
    state.faces = applyEma(filtered);
    updateUI();
  } catch {
    showError(
      "Could not reach the inference server",
      "Make sure the local API is running, then retry. Your image is not stored."
    );
  } finally {
    state.inFlight = false;
    scheduleNextFrame(FRAME_INTERVAL_MS);
  }
}

async function startCamera() {
  clearError();
  state.permissionDenied = false;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    state.permissionDenied = true;
    updateUI();
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    stopCameraTracks();
    state.stream = stream;
    state.cameraActive = true;
    state.paused = false;
    state.faces = [];
    state.selectedFaceIndex = 0;
    state.inferenceMs = null;
    resetEma();

    el.video.srcObject = stream;
    await el.video.play();

    updateUI();
    scheduleNextFrame(80);
  } catch (err) {
    stopCameraTracks();
    state.cameraActive = false;
    if (
      err &&
      (err.name === "NotAllowedError" ||
        err.name === "PermissionDeniedError" ||
        err.name === "SecurityError")
    ) {
      state.permissionDenied = true;
      updateUI();
    } else {
      showError(
        "Could not start camera",
        "Check that a webcam is connected and not used by another application, then retry."
      );
    }
  }
}

function stopCameraTracks() {
  stopLoop();
  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }
  el.video.srcObject = null;
}

function stopCamera() {
  stopCameraTracks();
  state.cameraActive = false;
  state.paused = false;
  state.faces = [];
  state.imageSize = null;
  state.inferenceMs = null;
  state.selectedFaceIndex = 0;
  resetEma();
  clearCanvas();
  updateUI();
}

function togglePause() {
  if (state.mode !== "webcam" || !state.cameraActive) return;
  state.paused = !state.paused;
  if (state.paused) {
    stopLoop();
    el.video.pause();
  } else {
    void el.video.play();
    scheduleNextFrame(60);
  }
  updateUI();
}

function toggleMirror() {
  if (state.mode !== "webcam" || state.paused) return;
  state.mirror = !state.mirror;
  updateUI();
}

async function handleImageFile(file) {
  if (!file) return;
  if (!ALLOWED_TYPES.has(file.type)) {
    showError(
      "Unsupported file format",
      "Please choose a JPG, PNG, or WebP portrait image."
    );
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    showError(
      "Image exceeds 5 MB limit",
      "Resize or compress the image below 5 MB and try again."
    );
    return;
  }

  clearError();
  if (state.mode !== "upload") {
    switchMode("upload");
  }

  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
  }
  state.objectUrl = URL.createObjectURL(file);
  state.uploadedFile = file;
  state.hasUploadedImage = true;
  state.faces = [];
  state.selectedFaceIndex = 0;
  state.inferenceMs = null;
  resetEma();

  el.uploadedImage.src = state.objectUrl;
  await new Promise((resolve) => {
    if (el.uploadedImage.complete) {
      resolve();
    } else {
      el.uploadedImage.onload = () => resolve();
      el.uploadedImage.onerror = () => resolve();
    }
  });

  state.imageSize = {
    width: el.uploadedImage.naturalWidth,
    height: el.uploadedImage.naturalHeight,
  };
  updateUI();

  await predictUploadedFile(file);
}

async function predictUploadedFile(file) {
  const form = new FormData();
  form.append("file", file);
  const t0 = performance.now();

  try {
    const res = await fetch(`/api/predict?min_face=${encodeURIComponent(state.minFaceSize)}`, {
      method: "POST",
      body: form,
    });

    if (res.status === 429) {
      const retryAfter = Number(res.headers.get("Retry-After")) || 2;
      showError(
        "Rate limit reached",
        `Please wait ${retryAfter}s before uploading another image.`
      );
      return;
    }

    if (!res.ok) {
      let msg = "Make sure the local API is running and the image is valid, then retry.";
      try {
        const errData = await res.json();
        if (errData && typeof errData.detail === "string") {
          msg = errData.detail;
        }
      } catch {
        // Keep safe fallback message
      }
      showError("Could not analyze image", msg);
      return;
    }

    const data = await res.json();
    state.apiHealthy = true;
    el.apiStatusText.textContent = "Ready";
    state.imageSize = extractImageSize(data, state.imageSize);
    state.inferenceMs =
      typeof data.inference_ms === "number" ? data.inference_ms : performance.now() - t0;
    state.faces = normalizeFaces(data);
    state.selectedFaceIndex = 0;
    updateUI();
  } catch {
    showError(
      "Could not reach the inference server",
      "Make sure the local API is running, then retry. Your image is not stored."
    );
  }
}

function clearUploadedImage() {
  if (state.objectUrl) {
    URL.revokeObjectURL(state.objectUrl);
    state.objectUrl = null;
  }
  state.uploadedFile = null;
  state.hasUploadedImage = false;
  state.faces = [];
  state.imageSize = null;
  state.inferenceMs = null;
  state.selectedFaceIndex = 0;
  el.uploadedImage.removeAttribute("src");
  el.fileInput.value = "";
  clearCanvas();
  clearError();
  updateUI();
}

function switchMode(targetMode) {
  if (targetMode === state.mode) return;
  clearError();
  state.permissionDenied = false;

  if (state.mode === "webcam" && state.cameraActive) {
    stopCameraTracks();
    state.cameraActive = false;
    state.paused = false;
  }

  state.mode = targetMode;
  state.faces = [];
  state.imageSize = null;
  state.inferenceMs = null;
  state.selectedFaceIndex = 0;
  resetEma();
  clearCanvas();
  updateUI();
}

function flashSnapshotFeedback(iconSlot, labelEl) {
  setIconSlot(iconSlot, "check", 15);
  labelEl.textContent = "Saved";
  window.setTimeout(() => {
    setIconSlot(iconSlot, "snapshot", 15);
    labelEl.textContent = "Save frame";
  }, 1400);
}

function saveSnapshot() {
  const isWebcam = state.mode === "webcam" && state.cameraActive;
  const isUpload = state.mode === "upload" && state.hasUploadedImage;
  if (!isWebcam && !isUpload) return;

  const mediaEl = isWebcam ? el.video : el.uploadedImage;
  const mediaW = isWebcam ? el.video.videoWidth : el.uploadedImage.naturalWidth;
  const mediaH = isWebcam ? el.video.videoHeight : el.uploadedImage.naturalHeight;
  if (!mediaW || !mediaH) return;

  const out = document.createElement("canvas");
  out.width = mediaW;
  out.height = mediaH;
  const ctx = out.getContext("2d");
  if (!ctx) return;

  const mirrorActive = isWebcam && state.mirror;
  ctx.save();
  if (mirrorActive) {
    ctx.translate(mediaW, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(mediaEl, 0, 0, mediaW, mediaH);
  ctx.restore();

  const sourceW = state.imageSize?.width || mediaW;
  const sourceH = state.imageSize?.height || mediaH;
  const sx = mediaW / sourceW;
  const sy = mediaH / sourceH;

  state.faces.forEach((face, idx) => {
    const color = EMOTION_COLORS[face.emotion] || EMOTION_COLORS.neutral;
    const w = face.bbox.w * sx;
    const h = face.bbox.h * sy;
    const x = mirrorActive
      ? mediaW - (face.bbox.x + face.bbox.w) * sx
      : face.bbox.x * sx;
    const y = face.bbox.y * sy;

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, Math.round(mediaW / 320));
    ctx.strokeRect(x, y, w, h);

    const text =
      state.faces.length > 1
        ? `#${idx + 1} ${face.emotion} ${formatPct(face.confidence)}`
        : `${face.emotion}  ${formatPct(face.confidence)}`;
    const fontSize = Math.max(13, Math.round(mediaW / 48));
    ctx.font = `500 ${fontSize}px "Instrument Sans", system-ui, sans-serif`;
    const padX = Math.round(fontSize * 0.6);
    const pillH = Math.round(fontSize * 1.75);
    const pillW = Math.ceil(ctx.measureText(text).width) + padX * 2;
    const pillX = Math.max(0, Math.min(mediaW - pillW, x));
    const pillY = y >= pillH + 6 ? y - pillH - 6 : y + 6;

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(pillX, pillY, pillW, pillH, 4);
    ctx.fill();

    ctx.fillStyle = "#121110";
    ctx.textBaseline = "middle";
    ctx.fillText(text, pillX + padX, pillY + pillH / 2 + 0.5);
  });

  const ts = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const a = document.createElement("a");
  a.href = out.toDataURL("image/png");
  a.download = `manodrishti-snapshot-${ts}.png`;
  document.body.appendChild(a);
  a.click();
  a.remove();

  if (isWebcam) {
    flashSnapshotFeedback(el.snapshotWebcamIcon, el.snapshotWebcamLabel);
  } else {
    flashSnapshotFeedback(el.snapshotUploadIcon, el.snapshotUploadLabel);
  }
}

function setDrawerOpen(open) {
  state.drawerOpen = open;
  el.drawerBackdrop.hidden = !open;
  el.btnModelNotes.setAttribute("aria-expanded", String(open));
  if (open) {
    el.modelDrawer.focus();
  } else {
    el.btnModelNotes.focus();
  }
}

function bindEvents() {
  // Mode switching
  el.modeWebcam.addEventListener("click", () => switchMode("webcam"));
  el.modeUpload.addEventListener("click", () => switchMode("upload"));
  el.btnIdleUpload.addEventListener("click", () => switchMode("upload"));
  el.btnDeniedUpload.addEventListener("click", () => switchMode("upload"));

  // Camera controls
  el.btnIdleStart.addEventListener("click", () => void startCamera());
  el.btnDeniedRetry.addEventListener("click", () => void startCamera());
  el.btnToggleCamera.addEventListener("click", () => {
    if (state.cameraActive) {
      stopCamera();
    } else {
      void startCamera();
    }
  });
  el.btnPause.addEventListener("click", togglePause);
  el.btnMirror.addEventListener("click", toggleMirror);
  el.btnSnapshotWebcam.addEventListener("click", saveSnapshot);

  // Upload controls
  el.btnIdleBrowse.addEventListener("click", () => el.fileInput.click());
  el.btnUploadTrigger.addEventListener("click", () => el.fileInput.click());
  el.btnClearImage.addEventListener("click", clearUploadedImage);
  el.btnSnapshotUpload.addEventListener("click", saveSnapshot);
  el.fileInput.addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (file) {
      void handleImageFile(file);
    }
  });

  // Error recovery
  el.btnErrorDismiss.addEventListener("click", () => {
    stopLoop();
    clearError();
  });
  el.btnErrorRetry.addEventListener("click", () => {
    clearError();
    if (state.mode === "webcam" && state.cameraActive) {
      scheduleNextFrame(60);
    } else if (state.mode === "upload" && state.uploadedFile) {
      void predictUploadedFile(state.uploadedFile);
    } else {
      void fetchHealthAndModelInfo();
    }
  });

  // Drag and drop on viewfinder
  let dragDepth = 0;
  el.viewfinder.addEventListener("dragenter", (ev) => {
    ev.preventDefault();
    dragDepth += 1;
    el.viewfinder.classList.add("is-dragover");
    el.dropVeil.hidden = false;
  });
  el.viewfinder.addEventListener("dragover", (ev) => {
    ev.preventDefault();
  });
  el.viewfinder.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) {
      el.viewfinder.classList.remove("is-dragover");
      el.dropVeil.hidden = true;
    }
  });
  el.viewfinder.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dragDepth = 0;
    el.viewfinder.classList.remove("is-dragover");
    el.dropVeil.hidden = true;
    const file = ev.dataTransfer?.files?.[0];
    if (file) {
      void handleImageFile(file);
    }
  });

  // Click bounding box to select face
  el.overlayCanvas.addEventListener("click", (ev) => {
    if (state.renderedBoxes.length <= 1) return;
    const rect = el.overlayCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const hit = state.renderedBoxes.find(
      (b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h
    );
    if (hit) {
      state.selectedFaceIndex = hit.index;
      resetEma();
      updateTelemetry();
      drawOverlay();
    }
  });

  // Tuning controls
  el.minFaceSelect.addEventListener("change", () => {
    state.minFaceSize = Number(el.minFaceSelect.value) || 80;
    if (state.mode === "upload" && state.uploadedFile) {
      void predictUploadedFile(state.uploadedFile);
    }
  });

  el.btnEmaToggle.addEventListener("click", () => {
    state.smoothingEnabled = !state.smoothingEnabled;
    if (!state.smoothingEnabled) resetEma();
    updateUI();
  });

  el.emaAlpha.addEventListener("input", () => {
    state.smoothingAlpha = Number(el.emaAlpha.value) || 0.45;
    el.emaAlphaValue.textContent = state.smoothingAlpha.toFixed(2);
    updateTelemetry();
  });

  // Model Notes drawer
  el.btnModelNotes.addEventListener("click", () => setDrawerOpen(!state.drawerOpen));
  el.btnInlineNotes.addEventListener("click", () => setDrawerOpen(true));
  el.btnDrawerClose.addEventListener("click", () => setDrawerOpen(false));
  el.drawerBackdrop.addEventListener("click", (ev) => {
    if (ev.target === el.drawerBackdrop) {
      setDrawerOpen(false);
    }
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (ev) => {
    const tag = ev.target?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

    if (ev.key === "Escape" && state.drawerOpen) {
      ev.preventDefault();
      setDrawerOpen(false);
      return;
    }

    if (ev.key === "i" || ev.key === "I") {
      ev.preventDefault();
      setDrawerOpen(!state.drawerOpen);
      return;
    }

    if (ev.code === "Space" && state.mode === "webcam" && state.cameraActive) {
      ev.preventDefault();
      togglePause();
      return;
    }

    if ((ev.key === "m" || ev.key === "M") && state.mode === "webcam" && state.cameraActive) {
      ev.preventDefault();
      toggleMirror();
      return;
    }

    if (ev.key === "s" || ev.key === "S") {
      ev.preventDefault();
      saveSnapshot();
      return;
    }

    if (ev.key === "1") {
      switchMode("webcam");
      return;
    }

    if (ev.key === "2") {
      switchMode("upload");
    }
  });

  // Keep overlay aligned on resize
  window.addEventListener("resize", () => {
    drawOverlay();
  });

  // Clean up webcam tracks when leaving page
  window.addEventListener("beforeunload", () => {
    stopCameraTracks();
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
    }
  });
}

function init() {
  hydrateIcons(document);
  buildProbList();
  bindEvents();
  updateUI();
  void fetchHealthAndModelInfo();
}

init();
