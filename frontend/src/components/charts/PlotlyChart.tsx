import React from "react";
import { createPortal } from "react-dom";
import Plot from "react-plotly.js";
import { Loader2, Maximize2, X } from "lucide-react";
import type { PlotlyJSON } from "@/types/api";
import { cn } from "@/lib/utils";
import { mergeSpectraLayout } from "@/lib/plotly-theme";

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
}

const DEFAULT_CONFIG = {
  displaylogo: false,
  responsive: true,
  modeBarButtonsToRemove: ["sendDataToCloud"],
  toImageButtonOptions: { format: "png", scale: 2 },
};

export function PlotlyChart({ figure, loading, height = 480, className, onPointClick }: PlotlyChartProps) {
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

  const layout = {
    ...mergeSpectraLayout(figure.layout as any),
    autosize: true,
    datarevision: revisionRef.current,
    ...(numericHeight ? { height: numericHeight } : {}),
  };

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

  // The fullscreen copy gets its own layout object (react-plotly mutates the
  // layout it receives, so the two Plot instances must not share one) with the
  // fixed height/width dropped so Plotly autosizes to the overlay.
  const expandedLayout = React.useMemo(() => {
    if (!expanded) return null;
    const l: any = {
      ...mergeSpectraLayout(figure.layout as any),
      autosize: true,
      datarevision: revisionRef.current,
    };
    delete l.height;
    delete l.width;
    return l;
  }, [expanded, figure]);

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
        expandedLayout &&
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
                data={figure.data as any}
                layout={expandedLayout}
                revision={revisionRef.current}
                config={{ ...DEFAULT_CONFIG, ...((figure.config as any) ?? {}) }}
                style={{ width: "100%", height: "100%" }}
                useResizeHandler
              />
            </div>
          </div>,
          document.body,
        )}
      <Plot
        data={figure.data as any}
        layout={layout}
        revision={revisionRef.current}
        config={{ ...DEFAULT_CONFIG, ...((figure.config as any) ?? {}) }}
        style={{ width: "100%", height }}
        useResizeHandler
        onInitialized={(_, gd) => attachDomClick(gd)}
        onUpdate={(_, gd) => attachDomClick(gd)}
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
