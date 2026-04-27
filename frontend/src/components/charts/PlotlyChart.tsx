import React from "react";
import Plot from "react-plotly.js";
import { Loader2 } from "lucide-react";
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

  return (
    <div
      className={cn("w-full min-w-0 animate-fade-in", className)}
      // `height` is fixed (not `minHeight`) so Plotly gets a bounded box
      // to render into and can't push the surrounding Card downwards.
      // `overflow: visible` keeps the heatmap colorbar readable even when
      // high-resolution mode extends the plot area to the right.
      style={{ height, overflow: "visible" }}
    >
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
