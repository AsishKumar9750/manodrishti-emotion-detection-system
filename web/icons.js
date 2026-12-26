/**
 * Manodrishti — Authored inline SVG icon module.
 * Unified 1.5px stroke, round caps/joins, zero emojis or external icon CDNs.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const ICON_PATHS = {
  camera: [
    ["path", { d: "M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z" }],
    ["circle", { cx: "12", cy: "13", r: "3.25" }],
  ],
  "camera-off": [
    ["path", { d: "M2 2l20 20" }],
    ["path", { d: "M7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 1.41-.59" }],
    ["path", { d: "M14.5 4h-5l-.94 1.13" }],
    ["path", { d: "M22 15.5V9a2 2 0 0 0-2-2h-3l-2.5-3" }],
    ["path", { d: "M9.88 9.88A3.25 3.25 0 0 0 14.12 14.12" }],
  ],
  upload: [
    ["path", { d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }],
    ["polyline", { points: "17 8 12 3 7 8" }],
    ["line", { x1: "12", y1: "3", x2: "12", y2: "15" }],
  ],
  image: [
    ["rect", { x: "3", y: "3", width: "18", height: "18", rx: "2", ry: "2" }],
    ["circle", { cx: "8.5", cy: "8.5", r: "1.5" }],
    ["path", { d: "M21 15l-5-5L5 21" }],
  ],
  pause: [
    ["rect", { x: "6", y: "4", width: "4", height: "16", rx: "1" }],
    ["rect", { x: "14", y: "4", width: "4", height: "16", rx: "1" }],
  ],
  play: [
    ["polygon", { points: "6 4 20 12 6 20 6 4" }],
  ],
  mirror: [
    ["path", { d: "M12 3v18" }],
    ["path", { d: "M8 7l-5 5 5 5V7z" }],
    ["path", { d: "M16 7l5 5-5 5V7z" }],
  ],
  info: [
    ["circle", { cx: "12", cy: "12", r: "9.5" }],
    ["line", { x1: "12", y1: "16", x2: "12", y2: "11.5" }],
    ["line", { x1: "12", y1: "8", x2: "12.01", y2: "8" }],
  ],
  close: [
    ["line", { x1: "18", y1: "6", x2: "6", y2: "18" }],
    ["line", { x1: "6", y1: "6", x2: "18", y2: "18" }],
  ],
  refresh: [
    ["path", { d: "M21 12a9 9 0 0 1-15.3 6.4L3 16" }],
    ["path", { d: "M3 12a9 9 0 0 1 15.3-6.4L21 8" }],
    ["polyline", { points: "21 3 21 8 16 8" }],
    ["polyline", { points: "3 21 3 16 8 16" }],
  ],
  sliders: [
    ["line", { x1: "4", y1: "21", x2: "4", y2: "14" }],
    ["line", { x1: "4", y1: "10", x2: "4", y2: "3" }],
    ["line", { x1: "12", y1: "21", x2: "12", y2: "12" }],
    ["line", { x1: "12", y1: "8", x2: "12", y2: "3" }],
    ["line", { x1: "20", y1: "21", x2: "20", y2: "16" }],
    ["line", { x1: "20", y1: "12", x2: "20", y2: "3" }],
    ["line", { x1: "1.5", y1: "14", x2: "6.5", y2: "14" }],
    ["line", { x1: "9.5", y1: "8", x2: "14.5", y2: "8" }],
    ["line", { x1: "17.5", y1: "16", x2: "22.5", y2: "16" }],
  ],
  warning: [
    ["path", { d: "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" }],
    ["line", { x1: "12", y1: "9", x2: "12", y2: "13" }],
    ["line", { x1: "12", y1: "17", x2: "12.01", y2: "17" }],
  ],
  eye: [
    ["path", { d: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7z" }],
    ["circle", { cx: "12", cy: "12", r: "3" }],
  ],
  snapshot: [
    ["path", { d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }],
    ["polyline", { points: "7 10 12 15 17 10" }],
    ["line", { x1: "12", y1: "15", x2: "12", y2: "3" }],
  ],
  check: [
    ["polyline", { points: "20 6 9 17 4 12" }],
  ],
  trash: [
    ["polyline", { points: "3 6 5 6 21 6" }],
    ["path", { d: "M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" }],
    ["path", { d: "M10 11v6" }],
    ["path", { d: "M14 11v6" }],
    ["path", { d: "M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" }],
  ],
};

// Convenience aliases
ICON_PATHS.flip = ICON_PATHS.mirror;
ICON_PATHS.copy = ICON_PATHS.snapshot;

/**
 * Creates an inline SVG DOM element without innerHTML.
 * @param {string} name
 * @param {object} [options]
 * @param {number} [options.size=16]
 * @param {string} [options.className=""]
 * @returns {SVGSVGElement}
 */
export function createIcon(name, { size = 16, className = "" } = {}) {
  const shapes = ICON_PATHS[name] || ICON_PATHS.info;
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.5");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  if (className) {
    svg.setAttribute("class", className);
  }

  for (const [tag, attrs] of shapes) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) {
      el.setAttribute(key, value);
    }
    svg.appendChild(el);
  }

  return svg;
}

/**
 * Hydrates all `[data-icon]` placeholder elements inside a root node.
 * @param {ParentNode} [root=document]
 */
export function hydrateIcons(root = document) {
  const nodes = root.querySelectorAll("[data-icon]");
  for (const node of nodes) {
    const name = node.getAttribute("data-icon");
    const sizeAttr = Number(node.getAttribute("data-icon-size"));
    const size = Number.isFinite(sizeAttr) && sizeAttr > 0 ? sizeAttr : 16;
    const svg = createIcon(name, { size });
    node.replaceWith(svg);
  }
}
