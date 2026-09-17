import React from "react";
import { createPortal } from "react-dom";
import Plot from "react-plotly.js";
import { Loader2, Maximize2, X } from "lucide-react";
import { toast } from "sonner";
import type { PlotlyJSON } from "@/types/api";
import { cn } from "@/lib/utils";
import { mergeSpectraLayout } from "@/lib/plotly-theme";
import {
  cloneJson,
  copyViewState,
  figureToBlob,
  withTraceVisibility,
  withViewState,
  type PlotlyGraphDivLike,
} from "@/lib/plotlyExport";
import { saveBlob } from "@/lib/saveFile";

export interface PlotlyPointEvent {
  x: number;
  y: number;
  z?: number;
  /** Index of the clicked point within its trace (marker scatter plots). */
  pointIndex?: number;
  /** `customdata[i]` for the clicked point, if the trace defines customdata. */
  customdata?: unknown;
  /** Name of the clicked trace, if set. */
  traceName?: string;
}

interface PlotlyChartProps {
  figure: PlotlyJSON | null | undefined;
  loading?: boolean;
  height?: number | string;
  className?: string;
  onPointClick?: (point: PlotlyPointEvent) => void;
  /** Receives the live Plotly graph div (null after unmount) — lets an export
   *  button carry the on-screen view (zoom of every axis, 3D camera, legend state)
   *  into the image: `figureToBlob(withViewState(figure, graphDivRef.current), …)`. */
  graphDivRef?: React.MutableRefObject<PlotlyGraphDivLike | null>;
}

const DEFAULT_CONFIG = {
  displaylogo: false,
  responsive: true,
  modeBarButtonsToRemove: ["sendDataToCloud"],
  toImageButtonOptions: { format: "png", scale: 2 },
};

// Plotly's own camera glyph (src/fonts/ploticon.js), so the button looks unchanged.
const CAMERA_ICON = {
  width: 1000,
  height: 1000,
  path: "m500 450c-83 0-150-67-150-150 0-83 67-150 150-150 83 0 150 67 150 150 0 83-67 150-150 150z m400 150h-120c-16 0-34 13-39 29l-31 93c-6 15-23 28-40 28h-340c-16 0-34-13-39-28l-31-94c-6-15-23-28-40-28h-120c-55 0-100-45-100-100v-450c0-55 45-100 100-100h800c55 0 100 45 100 100v450c0 55-45 100-100 100z m-400-550c-138 0-250 112-250 250 0 138 112 250 250 250 138 0 250-112 250-250 0-138-112-250-250-250z m365 380c-19 0-35 16-35 35 0 19 16 35 35 35 19 0 35-16 35-35 0-19-16-35-35-35z",
  transform: "matrix(1 0 0 -1 0 850)",
};

interface LiveGraphDiv extends PlotlyGraphDivLike {
  _fullLayout?: { width?: number; height?: number };
}

// RAW figure behind each live graph div, refreshed on every Plotly update, so the
// (module-level, hence referentially stable) modebar button can find it.
const RAW_FIGURES = new WeakMap<object, PlotlyJSON>();

/**
 * Our replacement for Plotly's built-in "Download plot as a png".
 * The built-in one ends in an `<a download>` click, which the Tauri webview
 * silently drops on macOS (WKWebView) and Linux (WebKitGTK). This one renders the
 * RAW figure at the on-screen size (×2) — so the image is legible in dark mode
 * too — keeps the user's zoom / 3D camera, and saves through the native dialog.
 *
 * It MUST stay a module constant: Plotly.react compares configs by value but
 * functions by reference, so a per-render `click` closure would make every React
 * re-render a full Plotly.newPlot (zoom reset, WebGL scene rebuilt).
 */
const SAVE_PNG_BUTTON = {
  name: "nitidaSavePng",
  title: "Save plot as PNG",
  icon: CAMERA_ICON,
  click: (gd: LiveGraphDiv) => {
    const figure = gd ? RAW_FIGURES.get(gd) : undefined;
    if (!figure) return;
    const width = gd._fullLayout?.width;
    const height = gd._fullLayout?.height;
    figureToBlob(withViewState(figure, gd), "png", { width, height, scale: 2 })
      .then((blob) => saveBlob(blob, "nitida_plot.png"))
      .then((result) => {
        if (result === "saved") toast.success("Figure saved (PNG)");
      })
      .catch((e: unknown) => {
        toast.error(`Figure export failed: ${e instanceof Error ? e.message : String(e)}`);
      });
  },
};

/**
 * The objects handed to Plotly for one figure: a themed DEEP COPY of the layout and
 * per-trace copies of the data.
 *
 * Plotly writes UI state back into whatever it is given, in place: a zoom sets
 * `layout.<axis>.range` / `autorange`, a 3D rotation `scene.camera`, a legend click
 * `trace.visible`. `figure` is shared — it is the react-query cache entry or a page
 * memo, and the page exports from it — so it must never reach Plotly directly. A
 * shallow `{...figure.layout}` is not enough: it copied `xaxis`/`yaxis` (through the
 * theme merge) but shared `xaxis2`/`yaxis2`/`scene`, so a zoom on the 2-row fit
 * figure mutated half of the page's figure and the export came out zoomed in x but
 * full-range in y.
 *
 * The big numeric arrays are shared, not copied: Plotly never writes into them.
 */
function buildDisplayFigure(
  figure: PlotlyJSON,
  datarevision: number,
  /** A fixed pixel height, "fill" (autosize to the container), or the figure's own. */
  size: number | "fill" | undefined,
) {
  const layout = cloneJson({
    ...mergeSpectraLayout(figure.layout as any),
    autosize: true,
    datarevision,
  }) as Record<string, unknown>;
  if (typeof size === "number") {
    layout.height = size;
  } else if (size === "fill") {
    delete layout.height;
    delete layout.width;
  }
  const data = ((figure.data ?? []) as unknown[]).map((trace) =>
    trace && typeof trace === "object" && !Array.isArray(trace) ? { ...(trace as object) } : trace,
  );
  return { layout, data };
}

/**
 * Counter that ticks when the app theme flips (ThemeProvider toggles the root
 * element's class / data-theme). The display layout is memoised per figure and
 * resolves the theme's CSS variables when it is built, so it has to be rebuilt then.
 */
function useThemeEpoch(): number {
  const [epoch, setEpoch] = React.useState(0);
  React.useEffect(() => {
    if (typeof MutationObserver === "undefined" || typeof document === "undefined") return;
    const observer = new MutationObserver(() => setEpoch((n) => n + 1));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class", "data-theme"],
    });
    return () => observer.disconnect();
  }, []);
  return epoch;
}

function withSaveImageButton(config: Record<string, unknown>): Record<string, unknown> {
  const asArray = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
  return {
    ...config,
    modeBarButtonsToRemove: Array.from(new Set([...asArray(config.modeBarButtonsToRemove), "toImage"])),
    modeBarButtonsToAdd: [...asArray(config.modeBarButtonsToAdd), SAVE_PNG_BUTTON],
  };
}

export function PlotlyChart(props: PlotlyChartProps) {
  const { figure, loading, height = 480, className } = props;
  // Keep this wrapper hook-free: it returns early while there is no figure, and
  // hooks on either side of an early return break React's hook ordering. All the
  // stateful logic lives in <LivePlotlyChart>, mounted only once a figure exists.
  if (!figure) {
    return (
      <div
        className={cn(
          "relative flex items-center justify-center rounded-lg border bg-muted/10 overflow-hidden",
          className,
        )}
        style={{ height }}
      >
        {loading ? (
          <div className="flex flex-col items-center gap-3">
            <Loader2 className="h-8 w-8 animate-spin text-muted-foreground/50" />
            <span className="text-sm text-muted-foreground animate-pulse">Loading chart…</span>
          </div>
        ) : (
          <span className="text-sm text-muted-foreground">No chart data</span>
        )}
      </div>
    );
  }
  return <LivePlotlyChart {...props} figure={figure} />;
}

function LivePlotlyChart({
  figure,
  height = 480,
  className,
  onPointClick,
  graphDivRef,
}: PlotlyChartProps & { figure: PlotlyJSON }) {
  React.useEffect(() => {
    return () => {
      if (graphDivRef) graphDivRef.current = null;
    };
  }, [graphDivRef]);

  // Force Plotly to render at exactly the requested height. Without this,
  // re-renders (e.g. flipping fill opacity, entering draw-mode in Crop)
  // caused Plotly to recompute its own layout and grow the SVG beyond the
  // wrapper, which showed up as the chart spilling out of the Card.
  const numericHeight = typeof height === "number" ? height : undefined;

  // Bump `datarevision` on every new `figure` reference. Without this,
  // react-plotly.js relies on a shallow shape comparison and skips the
  // redraw when a heatmap receives a new `z` matrix of the SAME shape
  // (e.g. after a pixel refit updates one cell — the 2D array dims don't
  // change, only the inner number). That's exactly the bug reported as
  // "heatmap pixel doesn't update after refit". `datarevision` is the
  // Plotly-documented signal meaning "data changed in-place, redraw
  // traces". A monotonic counter is all we need.
  const revisionRef = React.useRef(0);
  const lastFigureRef = React.useRef<PlotlyJSON | null | undefined>(null);
  if (figure !== lastFigureRef.current) {
    revisionRef.current += 1;
    lastFigureRef.current = figure;
  }

  // Fullscreen view — fixes "squashed" charts (e.g. the Peak Fit figure at
  // narrow window proportions): any chart can be popped into a viewport-sized
  // overlay where Plotly autosizes to the full screen.
  const [expanded, setExpanded] = React.useState(false);
  React.useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = prevOverflow;
    };
  }, [expanded]);

  // Built once per figure (and per theme), NOT per render: the same objects go back
  // to Plotly on every re-render, so the zoom / rotation / legend state Plotly wrote
  // into them stays on screen, and nothing is ever written into `figure` itself.
  const themeEpoch = useThemeEpoch();
  const displayRef = React.useRef<{
    figure: PlotlyJSON;
    layout: Record<string, unknown>;
    data: unknown[];
  } | null>(null);
  const display = React.useMemo(() => {
    const next = buildDisplayFigure(figure, revisionRef.current, numericHeight);
    // Same figure rebuilt (theme flip / new height): keep the user's current view
    // (zoom, camera) and legend state.
    const prev = displayRef.current;
    if (prev && prev.figure === figure) {
      copyViewState(next.layout, prev.layout);
      next.data = withTraceVisibility(next.data, prev.data) ?? next.data;
    }
    displayRef.current = { figure, layout: next.layout, data: next.data };
    return next;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [figure, numericHeight, themeEpoch]);

  // Click-handling strategy:
  //   1. `plotly_click` (via react-plotly's `onClick`) — fires on real data
  //      points. We keep this because it carries `pointIndex` / `customdata`
  //      which MVA scatter panels use to identify the clicked row.
  //   2. DOM `click` on the graph-div — covers the common case where the
  //      user clicks on empty plot area (Background exclusion, Crop,
  //      MVA custom bins were unusable without this because the line is too
  //      thin to hit reliably).
  // A ref-guarded flag prevents the DOM handler from firing a second event
  // when `plotly_click` already did the work.
  const handlerRef = React.useRef<((ev: MouseEvent) => void) | null>(null);
  const justHandledRef = React.useRef(false);

  const attachDomClick = React.useCallback((gd: any) => {
    if (!onPointClick || !gd) return;

    // Remove any previous handler so swapping figures doesn't accumulate
    // listeners across re-renders.
    if (handlerRef.current) {
      gd.removeEventListener?.("click", handlerRef.current);
      handlerRef.current = null;
    }

    const handler = (ev: MouseEvent) => {
      // `plotly_click` already routed this click — don't double-fire.
      if (justHandledRef.current) return;

      const full = gd._fullLayout;
      if (!full?.xaxis?.p2c || !full?.yaxis?.p2c) return;

      const rect = gd.getBoundingClientRect?.() ?? { left: 0, top: 0 };
      const marginL = full.margin?.l ?? 0;
      const marginT = full.margin?.t ?? 0;
      const marginR = full.margin?.r ?? 0;
      const marginB = full.margin?.b ?? 0;
      const boxW = full.width ?? rect.width;
      const boxH = full.height ?? rect.height;

      // Position of the click relative to the plot area origin.
      const px = ev.clientX - rect.left - marginL;
      const py = ev.clientY - rect.top - marginT;

      // Ignore clicks on axes / legend / modebar / margins.
      const plotW = boxW - marginL - marginR;
      const plotH = boxH - marginT - marginB;
      if (px < 0 || py < 0 || px > plotW || py > plotH) return;

      try {
        const x = full.xaxis.p2c(px);
        const y = full.yaxis.p2c(py);
        if (Number.isFinite(x) && Number.isFinite(y)) {
          onPointClick({ x: x as number, y: y as number });
        }
      } catch {
        /* internal Plotly API may shift across versions */
      }
    };

    gd.addEventListener("click", handler);
    handlerRef.current = handler;
  }, [onPointClick]);

  React.useEffect(() => {
    return () => {
      handlerRef.current = null;
    };
  }, []);

  const trackGraphDiv = (gd: any) => {
    if (gd) RAW_FIGURES.set(gd, figure);
    if (graphDivRef) graphDivRef.current = gd ?? null;
    attachDomClick(gd);
  };

  const plotConfig = withSaveImageButton({
    ...DEFAULT_CONFIG,
    ...((figure.config as Record<string, unknown> | undefined) ?? {}),
  });

  // The fullscreen copy gets its OWN layout + traces (Plotly mutates what it is
  // given, so the two Plot instances must not share them, nor touch `figure`), with
  // the fixed height/width dropped so Plotly autosizes to the overlay.
  const expandedDisplay = React.useMemo(
    () => (expanded ? buildDisplayFigure(figure, revisionRef.current, "fill") : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [expanded, figure, themeEpoch],
  );

  return (
    <div
      className={cn("group/chart relative w-full min-w-0 animate-fade-in", className)}
      // `height` is fixed (not `minHeight`) so Plotly gets a bounded box
      // to render into and can't push the surrounding Card downwards.
      // `overflow: visible` keeps the heatmap colorbar readable even when
      // high-resolution mode extends the plot area to the right.
      style={{ height, overflow: "visible" }}
    >
      {/* Fullscreen toggle — top-left so it never overlaps Plotly's modebar. */}
      <button
        type="button"
        onClick={() => setExpanded(true)}
        title="Fullscreen"
        aria-label="Open chart fullscreen"
        className="absolute left-1 top-1 z-10 rounded-md border p-1 opacity-0 transition-opacity group-hover/chart:opacity-70 hover:!opacity-100"
        style={{ background: "var(--bg-elev, #fff)", borderColor: "var(--line, #ddd)" }}
      >
        <Maximize2 className="h-3.5 w-3.5" style={{ color: "var(--ink-muted, #666)" }} />
      </button>
      {expanded &&
        expandedDisplay &&
        createPortal(
          <div
            role="dialog"
            aria-modal="true"
            style={{
              position: "fixed",
              inset: 0,
              zIndex: 1000,
              background: "rgba(15, 15, 15, 0.55)",
              backdropFilter: "blur(2px)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              padding: "2vh 2vw",
            }}
            onClick={() => setExpanded(false)}
          >
            <div
              style={{
                position: "relative",
                width: "96vw",
                height: "94vh",
                borderRadius: 12,
                background: "var(--bg, #fff)",
                border: "1px solid var(--line, #ddd)",
                boxShadow: "0 24px 80px rgba(0,0,0,0.35)",
                padding: 12,
              }}
              onClick={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                onClick={() => setExpanded(false)}
                title="Close (Esc)"
                aria-label="Close fullscreen chart"
                style={{
                  position: "absolute",
                  top: 10,
                  right: 10,
                  zIndex: 10,
                  borderRadius: 8,
                  border: "1px solid var(--line, #ddd)",
                  background: "var(--bg-elev, #fff)",
                  padding: 6,
                  cursor: "pointer",
                }}
              >
                <X className="h-4 w-4" style={{ color: "var(--ink-muted, #666)" }} />
              </button>
              <Plot
                data={expandedDisplay.data as any}
                layout={expandedDisplay.layout as any}
                revision={revisionRef.current}
                config={plotConfig as any}
                style={{ width: "100%", height: "100%" }}
                useResizeHandler
                onInitialized={(_, gd) => RAW_FIGURES.set(gd, figure)}
                onUpdate={(_, gd) => RAW_FIGURES.set(gd, figure)}
              />
            </div>
          </div>,
          document.body,
        )}
      <Plot
        data={display.data as any}
        layout={display.layout as any}
        revision={revisionRef.current}
        config={plotConfig as any}
        style={{ width: "100%", height }}
        useResizeHandler
        onInitialized={(_, gd) => trackGraphDiv(gd)}
        onUpdate={(_, gd) => trackGraphDiv(gd)}
        onClick={
          onPointClick
            ? (event: any) => {
                if (event.points?.length > 0) {
                  const pt = event.points[0];
                  // Signal the DOM handler to skip this click cycle.
                  justHandledRef.current = true;
                  setTimeout(() => { justHandledRef.current = false; }, 50);
                  onPointClick({
                    x: pt.x as number,
                    y: pt.y as number,
                    z: pt.z as number,
                    pointIndex: pt.pointIndex,
                    customdata: pt.customdata,
                    traceName: pt.data?.name,
                  });
                }
              }
            : undefined
        }
      />
    </div>
  );
}
