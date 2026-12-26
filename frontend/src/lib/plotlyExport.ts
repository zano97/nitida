/* Client-side figure export: render the figure JSON the page already shows to a
 * PNG or SVG with the Plotly the app bundles — no server round-trip, and the result
 * matches the screen (peak colours, legend names, residual panel). On the server it
 * would take a second browser inside the program (kaleido), which did not even start
 * on the machines of customers.
 *
 * Pass the RAW figure (backend JSON + the page's cosmetic edits), NOT the themed
 * layout PlotlyChart renders with, so exports keep the publication styling.
 *
 * `plotly.js/dist/plotly` is the exact module react-plotly.js bundles (it is
 * react-plotly.js' peer dependency), so this does not add a second Plotly copy.
 */
import type { PlotlyJSON } from "@/types/api";

export type FigureImageFormat = "png" | "svg";

export interface FigureExportOptions {
  /** Layout width in CSS px (default: layout.width, else 1200). */
  width?: number;
  /** Layout height in CSS px (default: layout.height, else 800). */
  height?: number;
  /** Device-pixel multiplier, PNG only (default 2). Clamped to MAX_RASTER_PIXELS. */
  scale?: number;
  /** "opaque" (default): a transparent `paper_bgcolor` is exported as white.
   *  "transparent": keep the figure's own paper colour (may be see-through). */
  background?: "opaque" | "transparent";
}

export const EXPORT_PRESETS = {
  /** 2400×1600 px */
  fit: { width: 1200, height: 800, scale: 2 },
  /** 2400×1800 px — a little taller so the residual strip stays readable */
  fitWithResiduals: { width: 1200, height: 900, scale: 2 },
  // The map figures keep roughly their ON-SCREEN layout size and get their pixels
  // from `scale`: the label/tick font sizes the user tuned in the panel then look
  // the same in the file as on screen (a 1600-px-wide layout made them tiny).
  /** 3000×2400 px */
  heatmap: { width: 1000, height: 800, scale: 3 },
  /** 2500×1800 px — WebGL scene, kept smaller for weak GPUs */
  surface: { width: 1000, height: 720, scale: 2.5 },
} as const satisfies Record<string, FigureExportOptions>;

/**
 * Upper bound for the rasterised canvas. WebKit (macOS WKWebView, Linux
 * WebKitGTK) has a canvas memory budget and hands back an EMPTY image instead of
 * throwing when it is exceeded; customers' laptops are far weaker than a dev
 * machine. 16 MP ≈ 4096² is safe on all three webviews.
 */
export const MAX_RASTER_PIXELS = 16_000_000;

/** Largest scale ≤ `scale` that keeps width·height·scale² within the budget (never < 1). */
export function clampScale(width: number, height: number, scale: number): number {
  const area = Math.max(1, width * height);
  const maxScale = Math.sqrt(MAX_RASTER_PIXELS / area);
  return Math.max(1, Math.min(scale, maxScale));
}

/**
 * base64 → bytes without `fetch(dataUrl)`: the Tauri CSP's connect-src has no
 * data:/blob:, so fetching a data URL is blocked inside the desktop app.
 * (Return type left inferred: TS ≥ 5.7 needs Uint8Array<ArrayBuffer> for BlobPart.)
 */
export function base64ToBytes(b64: string) {
  const binary = atob(b64.replace(/\s+/g, ""));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** Deep copy of plain figure JSON (structuredClone, JSON round-trip as a fallback). */
export function cloneJson<T>(value: T): T {
  try {
    return structuredClone(value);
  } catch {
    return JSON.parse(JSON.stringify(value)) as T;
  }
}

/** "transparent", or an rgba()/hsla() colour whose alpha is 0. */
export function isFullyTransparent(color: unknown): boolean {
  if (typeof color !== "string") return false;
  const c = color.trim().toLowerCase();
  if (c === "transparent") return true;
  const m = c.match(/^(?:rgba|hsla)\(([^)]*)\)$/);
  if (!m) return false;
  const parts = m[1].split(/[\s,/]+/).filter(Boolean);
  return parts.length === 4 && parseFloat(parts[3]) === 0;
}

/** Layout copy without the display-only keys (toImage sets its own size). */
export function stripDisplayOnlyLayout(layout: Record<string, unknown> | undefined): Record<string, unknown> {
  const copy = cloneJson(layout ?? {});
  delete copy.autosize;
  delete copy.datarevision;
  delete copy.width;
  delete copy.height;
  return copy;
}

/** What we read from a live Plotly graph div (react-plotly hands it to onInitialized/onUpdate). */
export interface PlotlyGraphDivLike {
  /** The layout Plotly was given — Plotly writes the user's zoom back into it. For a camera see `liveLayout`. */
  layout?: Record<string, unknown>;
  /** The traces Plotly was given — a legend click writes `visible` back into them. */
  data?: unknown[];
  /** Plotly's own layout, with the 3D scenes it draws. */
  _fullLayout?: { width?: number; height?: number; [scene: string]: any };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** `xaxis`, `yaxis`, `xaxis2`, `yaxis2`, … — every 2D cartesian axis of a layout. */
const CARTESIAN_AXIS_KEY = /^[xy]axis\d*$/;
const SCENE_KEY = /^scene\d*$/;

function isRangePair(value: unknown): value is [unknown, unknown] {
  return Array.isArray(value) && value.length === 2 && value[0] != null && value[1] != null;
}

function sameJson(a: unknown, b: unknown): boolean {
  try {
    return JSON.stringify(a) === JSON.stringify(b);
  } catch {
    return false;
  }
}

/** Does the axis itself fix what is shown (so that "autoscale" on screen is a change)? */
function pinsView(axis: Record<string, unknown>): boolean {
  if (axis.autorange === false) return true;
  return isRangePair(axis.range) && !axis.autorange;
}

/**
 * The layout of a live chart with every 3D camera as it is on screen. The layout alone does not tell:
 * Plotly writes a camera moved with the mouse into the layout the scene was first drawn with (another
 * one as soon as the page has a new figure), and one step of the wheel late.
 */
export function liveLayout(graphDiv: PlotlyGraphDivLike): Record<string, unknown> {
  const layout = { ...graphDiv.layout };
  for (const [key, scene] of Object.entries(graphDiv._fullLayout ?? {})) {
    const camera = SCENE_KEY.test(key) && scene?._scene?.getCamera();
    if (camera) layout[key] = { ...(layout[key] as object), camera };
  }
  return layout;
}

/** Said under every 3D figure (the wheel alone scrolls the page, see `PlotlyChart`). */
export const TURN_AND_ZOOM = "Drag to turn it. To zoom, use the wheel with Ctrl/Cmd held down, or in full screen.";

/** Plotly draws a chart from its layout again when it gets another size or another tool: with the cameras on screen. */
export function keepLiveCameras(graphDiv: PlotlyGraphDivLike): void {
  const keep = () => {
    if (graphDiv.layout) Object.assign(graphDiv.layout, liveLayout(graphDiv));
  };
  keep();
  setTimeout(keep, 100); // a step of the wheel is told before it is made, and a turn before it has come to rest
}

/**
 * Copy the VIEW the user set up on screen from a live Plotly layout into `target`
 * (mutated): for EVERY cartesian axis (`xaxis`, `yaxis`, `xaxis2`, `yaxis2`, …) its
 * `range` / `autorange`, and for every 3D scene its camera. Nothing else is taken:
 * the live layout is the themed display layout (transparent paper, UI fonts,
 * dark-mode ink), which must not leak into an export.
 *
 * Per axis:
 *  - zoomed / panned (`autorange: false` + a range) → that exact range;
 *  - autoscaled on screen (double-click) while the figure itself pins a range →
 *    autorange, so the file shows what the screen shows;
 *  - untouched → left alone (Plotly back-fills `range` + `autorange: true` on every
 *    auto-ranged axis; copying those pixel-size-dependent numbers would be wrong).
 *
 * All axes are handled alike on purpose: a fit figure with a residual strip has
 * `xaxis`/`yaxis` (top) AND `xaxis2`/`yaxis2` (bottom), and an export that carried
 * only some of them came out zoomed in x but full-range in y.
 *
 * Returns true when `target` was changed.
 */
export function copyViewState(target: Record<string, unknown>, live: unknown): boolean {
  if (!isRecord(live)) return false;
  let changed = false;
  for (const [key, value] of Object.entries(live)) {
    if (!isRecord(value)) continue;
    const base = isRecord(target[key]) ? (target[key] as Record<string, unknown>) : {};
    if (SCENE_KEY.test(key)) {
      // Plotly back-fills the camera too; only a camera the user moved is a change.
      if (isRecord(value.camera) && !sameJson(value.camera, base.camera)) {
        target[key] = { ...base, camera: cloneJson(value.camera) };
        changed = true;
      }
    } else if (CARTESIAN_AXIS_KEY.test(key)) {
      if (value.autorange === false && isRangePair(value.range)) {
        target[key] = { ...base, autorange: false, range: [...value.range] };
        changed = true;
      } else if ((value.autorange === true || value.autorange === "reversed") && pinsView(base)) {
        const { range: _pinned, ...rest } = base;
        target[key] = { ...rest, autorange: value.autorange };
        changed = true;
      }
    }
  }
  return changed;
}

/** One for every figure, see below. */
let sceneRevision = 0;

/**
 * A 3D scene that was turned with the mouse stays so on the next figure (`target`, mutated), unless
 * the page has another camera for that one. Plotly is kept out of it by a new `uirevision` each time:
 * by itself it would mix a camera of its own, that can be an old one, into the one it is given.
 */
export function keepCameras(
  target: Record<string, unknown>, live: Record<string, unknown>,
  page: { before?: Record<string, unknown>; now?: Record<string, unknown> },
): void {
  const camera = (layout: Record<string, unknown> | undefined, key: string) =>
    (layout?.[key] as Record<string, unknown> | undefined)?.camera;
  for (const key of Object.keys(target).filter((name) => SCENE_KEY.test(name))) {
    const kept = sameJson(camera(page.before, key), camera(page.now, key)) && camera(live, key);
    target[key] = {
      ...(target[key] as Record<string, unknown>),
      uirevision: ++sceneRevision,
      ...(kept ? { camera: cloneJson(kept) } : {}),
    };
  }
}

/**
 * Traces with the legend state of the live chart (`visible: "legendonly"` after a
 * legend click). Only when the live traces are recognisably the same ones (same
 * count, name and type); returns `data` itself when there is nothing to carry.
 */
export function withTraceVisibility(data: unknown[] | undefined, live: unknown): unknown[] | undefined {
  if (!Array.isArray(data) || !Array.isArray(live) || live.length !== data.length) return data;
  const same = data.every((trace, i) => {
    const other = live[i];
    return isRecord(trace) && isRecord(other) && trace.name === other.name && trace.type === other.type;
  });
  if (!same) return data;
  let changed = false;
  const out = data.map((trace, i) => {
    const t = trace as Record<string, unknown>;
    const visible = (live[i] as Record<string, unknown>).visible;
    if (visible === undefined || visible === t.visible) return trace;
    changed = true;
    return { ...t, visible };
  });
  return changed ? out : data;
}

/**
 * Copy of the RAW `figure` that also carries what the user did to the chart on
 * screen — WYSIWYG exports: zoomed/panned ranges of every 2D axis, the 3D camera
 * after a mouse rotation, and traces hidden from the legend (see `copyViewState`).
 * Never mutates `figure`; without a graph div, or when the user has not touched the
 * chart, it returns `figure` itself — i.e. the export is the full figure.
 */
export function withViewState<T extends Pick<PlotlyJSON, "data" | "layout" | "config">>(
  figure: T,
  graphDiv: PlotlyGraphDivLike | null | undefined,
): T {
  if (!graphDiv) return figure;
  const layout: Record<string, unknown> = { ...(figure.layout ?? {}) };
  const layoutChanged = copyViewState(layout, liveLayout(graphDiv));
  const data = withTraceVisibility(figure.data as unknown[] | undefined, graphDiv.data);
  const dataChanged = data !== figure.data;
  if (!layoutChanged && !dataChanged) return figure;
  return {
    ...figure,
    ...(layoutChanged ? { layout } : {}),
    ...(dataChanged ? { data } : {}),
  };
}

interface PlotlyModule {
  Plots: { resize(graphDiv: unknown): Promise<unknown> };
  Fx: { unhover(graphDiv: unknown): void };
  toImage(
    figure: { data: unknown[]; layout: Record<string, unknown>; config: Record<string, unknown> },
    opts: {
      format: FigureImageFormat;
      width: number;
      height: number;
      scale: number;
      imageDataOnly: boolean;
      setBackground: "opaque" | "transparent";
    },
  ): Promise<string>;
}

async function loadPlotly(): Promise<PlotlyModule> {
  const mod = (await import("plotly.js/dist/plotly")) as unknown as { default?: PlotlyModule } & PlotlyModule;
  return mod.default ?? mod;
}

/** Draw a live chart again in the size its container has now. Plotly refuses for a hidden one: nothing to do. */
export async function fitToContainer(graphDiv: PlotlyGraphDivLike): Promise<void> {
  await (await loadPlotly()).Plots.resize(graphDiv).catch(() => {});
}

/** Take the label of the point under the mouse away; the next move of the mouse brings it back. */
export async function hideHoverLabel(graphDiv: unknown): Promise<void> {
  (await loadPlotly()).Fx.unhover(graphDiv);
}

function positive(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

/**
 * Render `figure` to an image Blob. Never mutates `figure`.
 * Rejects with a readable Error when the webview produced nothing.
 */
export async function figureToBlob(
  figure: Pick<PlotlyJSON, "data" | "layout" | "config">,
  format: FigureImageFormat,
  opts: FigureExportOptions = {},
): Promise<Blob> {
  const width = Math.round(positive(opts.width) ?? positive(figure.layout?.width) ?? 1200);
  const height = Math.round(positive(opts.height) ?? positive(figure.layout?.height) ?? 800);
  const scale = format === "png" ? clampScale(width, height, positive(opts.scale) ?? 2) : 1;

  const layout = stripDisplayOnlyLayout(figure.layout);
  // Plotly's `setBackground: "opaque"` only styles the on-page <svg>; the snapshot
  // (snapshot/tosvg.js) paints its background rect with `paper_bgcolor` and drops
  // that style. The map/spectrum figures use a transparent paper (they sit on the
  // app's themed card), which exported as dark-grey text on a TRANSPARENT image —
  // unreadable in any dark viewer. So make the paper itself white.
  if ((opts.background ?? "opaque") === "opaque" && isFullyTransparent(layout.paper_bgcolor)) {
    layout.paper_bgcolor = "#ffffff";
  }

  const Plotly = await loadPlotly();
  const result = await Plotly.toImage(
    {
      data: cloneJson(figure.data ?? []),
      layout,
      config: { ...(figure.config ?? {}), staticPlot: true, responsive: false },
    },
    {
      format,
      width,
      height,
      scale,
      // Raw payload instead of a data URL: base64 for PNG, markup for SVG.
      imageDataOnly: true,
      setBackground: opts.background ?? "opaque",
    },
  );

  if (format === "svg") {
    if (typeof result !== "string" || !result.includes("<svg")) {
      throw new Error("The figure could not be rendered to SVG.");
    }
    return new Blob([result], { type: "image/svg+xml" });
  }

  // An exhausted canvas yields "data:," rather than an exception. (The smallest
  // valid PNG is 67 bytes ≈ 92 base64 chars, so anything under 64 is not an image.)
  if (typeof result !== "string" || result.length < 64 || result.startsWith("data:,")) {
    throw new Error("The rendered image is empty — try SVG, or a smaller figure.");
  }
  const b64 = result.startsWith("data:") ? result.slice(result.indexOf(",") + 1) : result;
  return new Blob([base64ToBytes(b64)], { type: "image/png" });
}
