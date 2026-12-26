# Sightline — Design System & UI Specification

## Visual World: Warm-Charcoal Optical Viewfinder

Sightline commits to a **matte warm-charcoal optical viewfinder** aesthetic — inspired by field production monitors, rangefinder cameras, and color-grading scopes.

- **Why dark warm-charcoal (not stark black or clinical white):** A live webcam feed emits light. A neutral warm-charcoal surround eliminates bright edge glare, keeps skin tones natural and un-tinted (no blue-black sci-fi cast), and gives the seven emotion pigments clean contrast without neon glow.
- **Tactile restraint:** Flat matte surfaces, crisp `1px` hairline dividers, high-contrast warm parchment typography, and zero decorative glassmorphism, halos, or gradient text.

---

## Craft Floor Rules (Non-Negotiable)

1. **NO eyebrow / kicker labels** above headings.
2. **NO gradient text** anywhere — establish hierarchy with size, weight, and spacing.
3. **NO emoji or Unicode glyphs as icons** — use authored inline SVGs (or Lucide icons) with uniform `1.5px` stroke width, `stroke-linecap="round"`, `stroke-linejoin="round"`.
4. **NO decorative glowing halos** or glassmorphism blur-for-blur's-sake. Shadows only on elevated floating surfaces (if any), with real offset and soft blur.
5. **NO one-sided colored border accent bars** on rounded boxes (no `border-left: 3px solid`). Use a full `1px` hairline border, subtle surface tint, or leading SVG icon.
6. **NO hero-metric template card grids** and **NO nested cards**.
7. **NO monospace as costume** — reserve `IBM Plex Mono` strictly for numeric readouts, probabilities, latency (`ms`), bounding-box coordinates, model IDs (`v1`), and code snippets.
8. **Contrast:** Body and secondary text `>= 4.5:1` against its background; large text `>= 3:1`.
9. **Tabular numerals:** Apply `font-variant-numeric: tabular-nums` on every percentage, latency readout, face count, and dimension.
10. **Motion:** Single authored easing curve (`cubic-bezier(0.16, 1, 0.3, 1)`). Smooth probability bar width transitions; zero scattered fade-in gimmicks.

---

## Color Tokens

### Surfaces & Ink

| Token | Hex | Role | Contrast Notes |
|---|---|---|---|
| `--bg-canvas` | `#121110` | Deepest viewport & viewfinder well | Base matte ground |
| `--bg-surface` | `#1A1816` | Top bar, telemetry panel, footer bar | Hairline separated from canvas |
| `--bg-raised` | `#24211E` | Secondary buttons, inactive segmented controls, inputs | Subtle elevation without shadows |
| `--bg-hover` | `#2E2A26` | Interactive hover / pressed surface | Clean tactile shift |
| `--bg-track` | `#2A2622` | Unfilled probability bar track | Distinct from `--bg-surface` |
| `--border-subtle` | `#332F2B` | `1px` structural hairline dividers | Low-noise framing |
| `--border-strong` | `#544D46` | Active focus border, viewfinder corner reticles | Clear affordance |
| `--text-primary` | `#F2EDE6` | Primary headings, active labels, key copy | `16.1:1` on canvas, `14.9:1` on surface |
| `--text-secondary` | `#B5ABA0` | Descriptions, table headers, secondary controls | `8.2:1` on canvas, `7.6:1` on surface |
| `--text-muted` | `#8E8479` | Footnotes, inactive labels, empty-state hints | `5.1:1` on canvas, `4.7:1` on surface |
| `--accent-primary` | `#E8A855` | Primary CTA button fill (`Start camera`), focus ring | `#121110` ink on fill (`9.2:1`) |
| `--accent-primary-hover` | `#F0B76C` | Primary CTA hover fill | `#121110` ink on fill (`10.5:1`) |
| `--status-live` | `#5BB87A` | Subtle active camera indicator dot | Paired with text `"Live"` |
| `--status-danger` | `#E06B60` | Error state borders/icons, stop/destructive text | `5.6:1` on surface |
| `--status-danger-bg` | `#2A1917` | Error notice surface fill | Full `1px` border `#6B342F` |

### 7-Emotion Color Palette (Optical Filter Pigments)

Calibrated for luminance parity and legibility across both **bounding-box label pills** (using `#121110` dark ink on solid fill) and **probability bar fills** (against `--bg-track` `#2A2622`).

| Emotion (Index) | Token | Hex | Ink on Pill | Contrast vs `#1A1816` | Contrast vs `#121110` |
|---|---|---|---|---|---|
| `angry` (0) | `--emo-angry` | `#E0685A` | `#121110` | `5.6:1` | `6.0:1` |
| `disgust` (1) | `--emo-disgust` | `#84B36B` | `#121110` | `7.4:1` | `8.0:1` |
| `fear` (2) | `--emo-fear` | `#B886D9` | `#121110` | `6.4:1` | `6.9:1` |
| `happy` (3) | `--emo-happy` | `#E8B24B` | `#121110` | `9.4:1` | `10.2:1` |
| `sad` (4) | `--emo-sad` | `#7A91D4` | `#121110` | `5.7:1` | `6.1:1` |
| `surprise` (5) | `--emo-surprise` | `#62B4E8` | `#121110` | `7.9:1` | `8.5:1` |
| `neutral` (6) | `--emo-neutral` | `#A69E94` | `#121110` | `6.6:1` | `7.1:1` |

**Usage rule:** Apply the active emotion's color strictly to (1) its probability bar fill, (2) its small leading square swatch (`8px × 8px`, `border-radius: 2px`), and (3) its bounding box stroke (`2px`) + label pill on the viewfinder. Never tint entire cards or page backgrounds with an emotion color.

---

## Typography

### Google Fonts Pairing

```html
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link
  href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap"
  rel="stylesheet"
/>
```

```css
--font-sans: "Instrument Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
--font-mono: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
```

- **`Instrument Sans`:** Brand wordmark, headings, navigation, buttons, emotion labels, descriptions, error messages, tooltips.
- **`IBM Plex Mono`:** **Only** numeric readouts (`72.4%`, `38 ms`, `67.3%`), bounding-box coordinates (`x:184 y:92`), frame dimensions (`640×480`), model version tag (`v1`), and code snippets.

### Type Scale

| Role | Size | Weight | Line-Height | Tracking | Font |
|---|---|---|---|---|---|
| Dominant emotion readout (top predicted class) | `1.75rem` (`28px`) | `600` | `1.15` | `-0.02em` | Sans |
| Brand wordmark / Panel title | `1.125rem` (`18px`) | `600` | `1.2` | `-0.015em` | Sans |
| Section label / Primary button | `0.875rem` (`14px`) | `500` | `1.3` | `0` | Sans |
| Body copy / Helper text | `0.875rem` (`14px`) | `400` | `1.5` | `0` | Sans |
| Secondary metadata / Status caption | `0.75rem` (`12px`) | `400` | `1.4` | `0.01em` | Sans |
| Numeric probability / Telemetry value | `0.8125rem` (`13px`) | `500` | `1.2` | `0` | Mono (`tabular-nums`) |
| Dominant confidence percentage | `1.75rem` (`28px`) | `500` | `1.15` | `-0.02em` | Mono (`tabular-nums`) |

---

## Spacing, Radii & Browser Surfaces

- **Spacing scale (4px base):** `4 / 8 / 12 / 16 / 24 / 32 / 48px`.
- **Radii:**
  - Controls & buttons: `6px`
  - Viewfinder frame & panel containers: `8px`
  - Bounding box corner brackets: `2px`
  - Probability bars: `3px` (height `8px`)
  - Status dot: `9999px`
- **Browser surface theming:**
  - `::selection`: background `#E8A855`, color `#121110`.
  - Focus rings: `2px solid #E8A855` with `2px` offset (`:focus-visible` only).
  - Scrollbars: thin matte `#332F2B` thumb on `#1A1816` track.
  - `caret-color: #E8A855`.

---

## Layout Architecture

### Desktop (`>= 1024px`)

Full-viewport application shell (`min-height: 100dvh`, background `--bg-canvas`) with zero marketing fluff and instant utility:

```
┌──────────────────────────────────────────────────────────────────────┐
│ Header (56px) — Sightline  [Webcam | Upload]     Model notes  [v1]  │
├───────────────────────────────────────────────┬──────────────────────┤
│                                               │                      │
│  Viewfinder Stage (flex: 1, min 0)            │  Telemetry Rail      │
│  - Aspect 4:3 / 16:9 contained stage          │  (width: 360px)      │
│  - Subtle hairline corner reticles            │  - Top Prediction    │
│  - Video / Uploaded image + SVG/Canvas boxes  │    (label + %)       │
│  - Bottom-centered control bar (in-flow):     │  - 7 Probability Bars│
│    [Start/Stop] [Pause] [Mirror] [Capture]    │    (ordered or fixed)│
│                                               │  - Session Readout   │
│                                               │    (Faces, ms, size) │
│                                               │  - Honest Model Note │
├───────────────────────────────────────────────┴──────────────────────┤
│ Status Strip (32px, subtle hairline top) — Local ONNX · 67.3% FER   │
└──────────────────────────────────────────────────────────────────────┘
```

- **No nested cards:** The telemetry rail is a single vertical surface (`--bg-surface`) divided internally by `1px solid --border-subtle` horizontal hairlines and generous vertical spacing (`20px–24px`), not boxed sub-cards.
- **No horizontal scroll, no vertical scroll at `1280×720`:** All 7 probability bars, dominant prediction, and controls fit comfortably above the fold.
- **Multi-face selection:** When 2+ faces are detected, each face box gets a numeric tag (`#1`, `#2`, etc.) in the top-right corner of the box; clicking a box or the compact face selector row (`Face 1`, `Face 2`) swaps the telemetry rail to inspect that face.

### Mobile (`< 1024px`)

Single-column stacked layout, respecting thumb reach and safe areas:
1. **Compact Header (`52px`):** `Sightline` wordmark + `[Webcam | Upload]` segmented switch + Model Notes icon button.
2. **Viewfinder Stage (`100%` width, `4:3` or `3:4` matching stream orientation).**
3. **Inline Action Bar:** Primary action (`Start camera` / `Pause` / `Upload image`) with minimum `44px` touch target height.
4. **Telemetry Section:** Dominant emotion + confidence row, followed by all 7 horizontal probability bars directly underneath.
5. **Footer / Honest Note:** Collapsed toggle (`Model accuracy & limits`) expanding smoothly in-flow.

---

## Motion Rules

- **Single easing curve:** `--ease-out-expo: cubic-bezier(0.16, 1, 0.3, 1)`.
- **Probability bar fills:** Transition `width` over `180ms var(--ease-out-expo)`. Crisp enough to track live expression changes, damped enough to avoid visual jitter.
- **Active bounding box:** Position/size update smoothly via transform or direct `requestAnimationFrame` canvas render; label color swaps cleanly over `120ms`.
- **State transitions (drawer / mode switch / notice):** `220ms var(--ease-out-expo)` height/opacity transition.
- **Zero scattered animations:** No floating particles, no pulsing neon dots, no staggered entrance fade-ins on load.
- **Reduced motion:** Respect `@media (prefers-reduced-motion: reduce)` by disabling width/opacity transitions while preserving instant state feedback.

---

## Interactive States Specification

| State | Viewfinder Display | Primary Controls | Telemetry Rail |
|---|---|---|---|
| **Idle / Empty (Webcam mode)** | Matte `#121110` frame with hairline corner reticles, centered camera SVG icon (`32px`, stroke `1.5px`), concise prompt, and `Start camera` primary button + `Upload image instead` link. | Mode switch enabled; Pause/Mirror disabled. | All 7 bars at `0.0%` (`--bg-track`), top readout shows `Waiting for input`, model note visible. |
| **Webcam Active (Face detected)** | Live mirrored (default on webcam) video feed with `2px` bounding box in top emotion color and crisp top-left pill (`happy  84.2%`, `#121110` ink). | `Stop camera`, `Pause frame`, `Mirror` toggle active. | Dominant emotion + `%` update live; all 7 bars animate smoothly; latency (`ms`), face count (`1`), and input size (`224×224`) tick in tabular mono. |
| **Paused / Frozen Frame** | Video paused on exact captured frame; subtle non-intrusive badge in top-right corner (`Paused`). Bounding box remains visible for inspection. | `Resume` (primary), `Save frame` / `Clear`, `Mirror` disabled. | Probability distribution frozen at that exact frame's values so users can inspect weak classes calmly. |
| **Webcam Permission Denied** | Full-bordered danger notice inside viewfinder (`--status-danger-bg`, `1px solid #6B342F`), camera-off SVG icon, clear recovery message, and `Upload a photo` fallback CTA + `Retry camera`. | Mode switch works; camera controls disabled. | All 7 bars neutral `0.0%`; status shows `Camera blocked`. |
| **Image Uploaded (Static Mode)** | Uploaded portrait contained (`object-fit: contain`) on `#121110` matte ground (never cropped). Bounding boxes overlaid accurately. | `Replace image`, `Clear image`. Dropzone stays active for drag-and-drop replacement. | Shows exact probabilities for the selected face; latency shows single-pass inference time. |
| **No Face Detected** | Live video or uploaded image remains fully visible (never covered by a heavy modal). Subtle bottom-left status pill inside stage: `No face detected — face the light or step closer`. | All active controls remain usable. | Top readout shows `No face`; bars settle to `0.0%` (muted). |
| **Multiple Faces Detected** | Each face framed with its own emotion-colored box and numeric index (`#1`, `#2`…). Selected face uses `2.5px` stroke; unselected faces use `1.5px` stroke at `70%` opacity. | Compact face switcher row (`Face 1`, `Face 2`, …) appears above the probability bars. | Rail displays telemetry for the currently selected face. |
| **Server / Network Error** | Notice banner inside viewfinder (`--status-danger-bg`, full `1px` border `#6B342F`) naming the failure and recovery (`Retry connection`). No raw stack traces. | `Retry` button; mode switch stays available. | Top readout shows `Offline`; bars dimmed at `0.0%`. |

---

## UX Copy Guidelines

Voice: **Direct, calm, honest, human.** No hype, no exclamation marks, no "AI magic", no blaming the user.

| Surface / Action | Copy |
|---|---|
| Primary CTA (idle webcam) | `Start camera` |
| Active stop action | `Stop camera` |
| Freeze frame action | `Pause frame` / `Resume live` |
| Upload trigger | `Upload image` |
| Replace / clear uploaded photo | `Replace` / `Clear` |
| Idle viewfinder prompt | `Allow camera access to run real-time expression detection, or upload a portrait.` |
| Dropzone active hover | `Drop image to inspect` |
| Permission denied heading | `Camera access is blocked` |
| Permission denied body | `Allow camera permission in your browser settings and retry, or inspect a saved portrait instead.` |
| No face detected hint | `No face detected. Try even front-facing light and sit about 50–70 cm from the lens.` |
| Multiple faces helper | `{N} faces detected. Select a box to inspect its scores.` |
| Server / network error heading | `Could not reach the inference server` |
| Server / network error body | `Make sure the local API is running, then retry. Your image is not stored.` |
| Honest model note (compact) | `EfficientNet-B0 (v1) trained on FER2013. Test accuracy: 67.3%. Posed webcam check: 50.0%. Human agreement on these labels is ~65%, so scores are most reliable on happy and surprise.` |
| Footer / Privacy note | `Frames are analyzed locally for this session and are not saved.` |
| Model drawer title | `Model accuracy and limits` |

### Microcopy Rules
- Name the exact action on buttons (`Start camera`, `Pause frame`, `Replace image`), never vague labels (`Go`, `OK`, `Submit`).
- Always pair numeric metrics with plain context (`67.3% FER2013 test`, not just `67.3%`).
- Never claim the app knows how someone *feels* — use `predicted expression` or `model score`.
