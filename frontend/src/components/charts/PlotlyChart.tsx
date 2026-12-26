import React from "react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import Plot from "react-plotly.js";
import { Loader2, Maximize2, X } from "lucide-react";
import { toast } from "sonner";
import type { PlotlyJSON } from "@/types/api";
import { cn } from "@/lib/utils";
import { mergeSpectraLayout, onPaper } from "@/lib/plotly-theme";
import {
  cloneJson,
  copyViewState,
  keepCameras,
  keepLiveCameras,
  figureToBlob,
  fitToContainer,
  hideHoverLabel,
  liveLayout,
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
  /** Where the mouse is on the plot, not the nearest data point: to pick a position. `reach`: 4 pixels
   *  on the x axis, as far as a hand can be off. */
  onCursorClick?: (at: { x: number; y: number; reach: number }) => void;
  /** Receives the live Plotly graph div (null after unmount) — lets an export
   *  button carry the on-screen view (zoom of every axis, 3D camera, legend state)
   *  into the image: `figureToBlob(withViewState(figure, graphDivRef.current), …)`. */
  graphDivRef?: React.MutableRefObject<PlotlyGraphDivLike | null>;
}

const DEFAULT_CONFIG = {
  displaylogo: false,
  responsive: true,
  // Nothing in the app uses a selection: the two tools only left dashed shapes on the plot.
  modeBarButtonsToRemove: ["sendDataToCloud", "lasso2d", "select2d"],
  toImageButtonOptions: { format: "png", scale: 2 },
};

// Plotly's own camera glyph (src/fonts/ploticon.js), so the button looks unchanged.
const CAMERA_ICON = {
  width: 1000,
  height: 1000,
  path: "m500 450c-83 0-150-67-150-150 0-83 67-150 150-150 83 0 150 67 150 150 0 83-67 150-150 150z m400 150h-120c-16 0-34 13-39 29l-31 93c-6 15-23 28-40 28h-340c-16 0-34-13-39-28l-31-94c-6-15-23-28-40-28h-120c-55 0-100-45-100-100v-450c0-55 45-100 100-100h800c55 0 100 45 100 100v450c0 55-45 100-100 100z m-400-550c-138 0-250 112-250 250 0 138 112 250 250 250 138 0 250-112 250-250 0-138-112-250-250-250z m365 380c-19 0-35 16-35 35 0 19 16 35 35 35 19 0 35-16 35-35 0-19-16-35-35-35z",
  transform: "matrix(1 0 0 -1 0 850)",
};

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
  click: (gd: PlotlyGraphDivLike) => {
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
  /** A fixed pixel height, or "fill" to take the size of the container. */
  size: number | "fill",
) {
  const layout = cloneJson({
    ...mergeSpectraLayout(figure.layout as any),
    autosize: true,
    datarevision,
  }) as Record<string, unknown>;
  if (size === "fill") {
    delete layout.height;
    delete layout.width;
  } else {
    layout.height = size;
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

/** Tells the style sheet the background of a figure that brings its own. */
const paperOf = ({ layout }: PlotlyJSON) =>
  (onPaper(layout) ? { "--chart-paper": layout.paper_bgcolor } : {}) as React.CSSProperties;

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
  onCursorClick,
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
  // A CSS length (`clamp(…)`): the chart fills it.
  const size = typeof height === "number" ? height : "fill";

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
  // dialog where Plotly autosizes to the full screen. Holds the view it was opened on.
  const [expanded, setExpanded] = React.useState<{ layout: unknown; data: unknown[] } | null>(null);
  const fullRef = React.useRef<PlotlyGraphDivLike | null>(null);

  // Built once per figure (and per theme), NOT per render, like the config below. With the same
  // objects a re-render does not reach Plotly at all. It has to be so: Plotly writes the zoom into
  // them, and would take it for a range the page has set if it got them back, not for one to keep
  // on the next figure (`uirevision`).
  const themeEpoch = useThemeEpoch();
  const displayRef = React.useRef<{
    figure: PlotlyJSON;
    layout: Record<string, unknown>;
    data: unknown[];
  } | null>(null);
  const liveRef = React.useRef<PlotlyGraphDivLike | null>(null);
  /** `layout` with the view on screen, if Plotly has drawn it by now. */
  const onScreen = (layout: Record<string, unknown>) =>
    liveRef.current?.layout === layout ? liveLayout(liveRef.current) : layout;
  const display = React.useMemo(() => {
    const next = buildDisplayFigure(figure, revisionRef.current, size);
    // Same figure rebuilt (theme flip / new height): keep the user's current view
    // (zoom, camera) and legend state. With a `uirevision` Plotly does that.
    const prev = displayRef.current;
    if (prev && prev.figure === figure && !next.layout.uirevision) {
      copyViewState(next.layout, onScreen(prev.layout));
      next.data = withTraceVisibility(next.data, prev.data) ?? next.data;
    } else if (prev && next.layout.uirevision && next.layout.uirevision === prev.layout.uirevision) {
      keepCameras(next.layout, onScreen(prev.layout), { before: prev.figure.layout, now: figure.layout });
    }
    displayRef.current = { figure, layout: next.layout, data: next.data };
    return next;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [figure, size, themeEpoch]);

  const page = useChartClicks(onPointClick, onCursorClick);
  const full = useChartClicks(onPointClick, onCursorClick);
  const boxRef = React.useRef<HTMLDivElement>(null);
  const track = (gd: any) => {
    if (!gd) return;
    RAW_FIGURES.set(gd, figure);
    keepLiveCameras(gd);
  };
  const trackPage = (gd: any) => {
    track(gd);
    if (graphDivRef) graphDivRef.current = gd ?? null;
    liveRef.current = gd ?? null;
    page.listen(gd);
  };
  const trackFull = (gd: any) => {
    track(gd);
    fullRef.current = gd ?? null;
    full.listen(gd);
  };

  const is3D = ({ target }: React.MouseEvent) => !!(target as Element).closest(".gl-container");
  // Plotly takes every turn of the wheel over a 3D figure and zooms: who scrolls the page would lose the
  // surface out of sight. In full screen, which is no part of the box, there is nothing to scroll.
  const scrollThePage = (e: React.WheelEvent) => {
    if (is3D(e) && e.currentTarget.contains(e.target as Element) && !e.ctrlKey && !e.metaKey) e.stopPropagation();
  };
  // Then, or when it is drawn under the mouse, Plotly does not know where the mouse is and would take the next
  // press for a turn. Without its window WebKit leaves out how far the page has scrolled.
  const tellPlace = (e: React.MouseEvent) => {
    const { clientX, clientY, view } = e.nativeEvent;
    if (is3D(e)) e.target.dispatchEvent(new MouseEvent("mousemove", { clientX, clientY, view, bubbles: true }));
  };

  // Plotly follows the window only. The place for a chart also changes with the sidebar.
  React.useEffect(() => {
    if (typeof ResizeObserver === "undefined") return;
    let drawn = false;
    const observer = new ResizeObserver(() => {
      if (drawn && liveRef.current) void fitToContainer(liveRef.current);
      drawn = true; // the first call tells the size it is being drawn in
    });
    observer.observe(boxRef.current!);
    return () => observer.disconnect();
  }, []);

  const plotConfig = React.useMemo(() => withSaveImageButton({
    ...DEFAULT_CONFIG,
    ...((figure.config as Record<string, unknown> | undefined) ?? {}),
  }), [figure.config]);

  // The fullscreen copy gets its OWN layout + traces (Plotly mutates what it is
  // given, so the two Plot instances must not share them, nor touch `figure`), with
  // the fixed height/width dropped so Plotly autosizes to the dialog. It opens on what
  // is on the page: the same zoom, the same hidden traces. A surface stays as it is turned there.
  const expandedDisplay = React.useMemo(() => {
    if (!expanded) return (fullRef.current = null);
    const next = buildDisplayFigure(figure, revisionRef.current, "fill");
    copyViewState(next.layout, expanded.layout);
    if (fullRef.current) keepCameras(next.layout, liveLayout(fullRef.current), {});
    return { ...next, data: withTraceVisibility(next.data, expanded.data) ?? next.data };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [expanded, figure, themeEpoch]);

  return (
    <div
      ref={boxRef}
      className={cn("group/chart relative w-full min-w-0 animate-fade-in", className)}
      // `height` is fixed (not `minHeight`) so Plotly gets a bounded box
      // to render into and can't push the surrounding Card downwards.
      // `overflow: visible` keeps the heatmap colorbar readable even when
      // high-resolution mode extends the plot area to the right.
      style={{ height, overflow: "visible", ...paperOf(figure) }}
      onWheelCapture={scrollThePage}
      onMouseDownCapture={tellPlace}
    >
      {/* Fullscreen toggle — top-left so it never overlaps Plotly's modebar. */}
      <button
        type="button"
        onClick={() => setExpanded({ layout: onScreen(display.layout), data: display.data })}
        title="Fullscreen"
        aria-label="Open chart fullscreen"
        className="absolute left-1 top-1 z-10 rounded-md border p-1 opacity-0 transition-opacity group-hover/chart:opacity-70 hover:!opacity-100"
        style={{ background: "var(--bg-elev, #fff)", borderColor: "var(--line, #ddd)" }}
      >
        <Maximize2 className="h-3.5 w-3.5" style={{ color: "var(--ink-muted, #666)" }} />
      </button>
      {/* A dialog like the others: Escape closes only the one on top, and a window that opens on a
          click here (a pixel of the map) lies above it. */}
      <DialogPrimitive.Root open={!!expanded} onOpenChange={(open) => !open && setExpanded(null)}>
        <DialogPrimitive.Portal>
          <DialogPrimitive.Overlay className="fixed inset-0 z-50"
            style={{ background: "rgba(15, 15, 15, 0.55)", backdropFilter: "blur(2px)" }} />
          <DialogPrimitive.Content
            aria-describedby={undefined}
            className="fixed z-50"
            style={{
              inset: "3vh 2vw",
              borderRadius: 12,
              background: "var(--bg, #fff)",
              border: "1px solid var(--line, #ddd)",
              boxShadow: "0 24px 80px rgba(0,0,0,0.35)",
              padding: "12px 44px 12px 12px", // the tools of the chart end where the close button begins
              ...paperOf(figure),
            }}
          >
            <DialogPrimitive.Title className="sr-only">Chart in full screen</DialogPrimitive.Title>
            <DialogPrimitive.Close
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
            </DialogPrimitive.Close>
            {expandedDisplay && (
              <Plot
                data={expandedDisplay.data as any}
                layout={expandedDisplay.layout as any}
                revision={revisionRef.current}
                config={plotConfig as any}
                style={{ width: "100%", height: "100%" }}
                useResizeHandler
                onInitialized={(_, gd) => trackFull(gd)}
                onUpdate={(_, gd) => trackFull(gd)}
                onClick={full.onClick}
              />
            )}
          </DialogPrimitive.Content>
        </DialogPrimitive.Portal>
      </DialogPrimitive.Root>
      <Plot
        data={display.data as any}
        layout={display.layout as any}
        revision={revisionRef.current}
        config={plotConfig as any}
        style={{ width: "100%", height }}
        onInitialized={(_, gd) => trackPage(gd)}
        onUpdate={(_, gd) => trackPage(gd)}
        onClick={page.onClick}
      />
    </div>
  );
}

/**
 * The clicks on one live chart, on its data or beside it:
 *   1. `plotly_click` (react-plotly's `onClick`) fires on real data points. It carries
 *      `pointIndex` / `customdata`, which the Multivariate scatter plots use to know the row.
 *   2. The DOM `click` on the graph div covers the empty plot area (Background exclusion, Crop
 *      and the custom bins were unusable without it: the line is too thin to hit).
 * A flag keeps the second one quiet when the first already did the work.
 * Both read the CURRENT callback: a page that stops listening (it sets `onPointClick` to
 * undefined) must not keep getting clicks.
 * `onCursorClick` only uses the second one: `plotly_click` carries the last point hovered, and
 * hovering is throttled, so a quick click gets the previous position.
 */
function useChartClicks(
  onPointClick: PlotlyChartProps["onPointClick"],
  onCursorClick: PlotlyChartProps["onCursorClick"],
) {
  const onPointClickRef = React.useRef(onPointClick);
  onPointClickRef.current = onPointClick;
  const onCursorClickRef = React.useRef(onCursorClick);
  onCursorClickRef.current = onCursorClick;
  const listeningRef = React.useRef<EventTarget | null>(null);
  const justHandledRef = React.useRef(false);

  const listen = React.useCallback((gd: any) => {
    if (!gd || listeningRef.current === gd) return;
    listeningRef.current = gd;

    gd.addEventListener("click", (ev: MouseEvent) => {
      // `plotly_click` already routed this click — don't double-fire. The second
      // click of a double click (Plotly: reset the zoom) is not a click either.
      const notify = onCursorClickRef.current ?? (justHandledRef.current ? undefined : onPointClickRef.current);
      if (!notify || ev.detail > 1) return;

      const { xaxis, yaxis } = gd._fullLayout ?? {};
      if (!xaxis?.p2c || !yaxis?.p2c) return;

      // Position of the click in the plot area. Where that starts is up to the axes and not to the
      // margins asked for: Plotly widens those when the numbers of an axis need the room.
      const rect = gd.getBoundingClientRect();
      const px = ev.clientX - rect.left - xaxis._offset;
      const py = ev.clientY - rect.top - yaxis._offset;

      // Ignore clicks on axes / legend / modebar / margins.
      if (px < 0 || py < 0 || px > xaxis._length || py > yaxis._length) return;

      try {
        const x = xaxis.p2c(px);
        const y = yaxis.p2c(py);
        if (Number.isFinite(x) && Number.isFinite(y)) {
          notify({ x: x as number, y: y as number, reach: Math.abs(xaxis.p2c(px + 4) - x) });
        }
      } catch {
        /* internal Plotly API may shift across versions */
      }
    });
  }, []);

  // Always the same function: react-plotly takes a new one only together with a new figure.
  const onClick = React.useCallback((event: any) => {
    const notify = onPointClickRef.current;
    if (!notify || !(event.points?.length > 0)) return;
    const pt = event.points[0];
    // Signal the DOM handler to skip this click cycle.
    justHandledRef.current = true;
    setTimeout(() => { justHandledRef.current = false; }, 50);
    if (event.event?.detail > 1) return;
    // A window that opens on the click would leave the label of this point behind on the chart.
    if (listeningRef.current) void hideHoverLabel(listeningRef.current);
    notify({
      x: pt.x as number,
      y: pt.y as number,
      z: pt.z as number,
      pointIndex: pt.pointIndex,
      customdata: pt.customdata,
      traceName: pt.data?.name,
    });
  }, []);
  return { listen, onClick };
}
