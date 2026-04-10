import React from "react";
import Plot from "react-plotly.js";
import { Loader2 } from "lucide-react";
import type { PlotlyJSON } from "@/types/api";
import { cn } from "@/lib/utils";

interface PlotlyChartProps {
  figure: PlotlyJSON | null | undefined;
  loading?: boolean;
  height?: number | string;
  className?: string;
  onPointClick?: (point: { x: number; y: number; z?: number }) => void;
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

  const layout = {
    ...(figure.layout ?? {}),
    autosize: true,
    font: { family: "Inter, Arial, sans-serif", ...((figure.layout as any)?.font ?? {}) },
  };

  return (
    <div className={cn("w-full min-w-0 animate-fade-in", className)} style={{ minHeight: height }}>
      <Plot
        data={figure.data as any}
        layout={layout}
        config={{ ...DEFAULT_CONFIG, ...((figure.config as any) ?? {}) }}
        style={{ width: "100%", height }}
        useResizeHandler
        onClick={
          onPointClick
            ? (event: any) => {
                if (event.points?.length > 0) {
                  const pt = event.points[0];
                  onPointClick({ x: pt.x as number, y: pt.y as number, z: pt.z as number });
                }
              }
            : undefined
        }
      />
    </div>
  );
}
