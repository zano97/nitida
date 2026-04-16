import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { X, MapPin, Hash } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { getModelPoint, getModelPointByXY, getModelLayout, type ModelPointResponse } from "@/api/mva";

export type InspectorTarget =
  | { kind: "marker"; modelId: string; marker: number }
  | { kind: "xy"; modelId: string; x: number; y: number }
  | null;

/**
 * Sticky panel rendered below any result chart. When a target is set (by
 * clicking a marker or a pixel on the spatial map), it fetches the original
 * preprocessed spectrum from the backend and shows it alongside the
 * coordinates and analysis-specific info (PC scores, cluster label,
 * abundance vector).
 */
export function PointInspector({
  target,
  onClose,
}: {
  target: InspectorTarget;
  onClose: () => void;
}) {
  const modelId = target?.modelId ?? null;
  const { data, isFetching, error } = useQuery({
    queryKey: ["mva", "model-point", target],
    queryFn: () => {
      if (!target) throw new Error("no target");
      if (target.kind === "marker") {
        return getModelPoint(target.modelId, target.marker);
      }
      return getModelPointByXY(target.modelId, target.x, target.y);
    },
    enabled: !!target,
    retry: false,
  });

  // Fetch the model's spatial layout once so we can render a mini-map with
  // the clicked point highlighted. Cached per model.
  const { data: layout } = useQuery({
    queryKey: ["mva", "model-layout", modelId],
    queryFn: () => getModelLayout(modelId!),
    enabled: !!modelId,
    staleTime: 5 * 60 * 1000,
    retry: false,
  });

  const figure = useMemo(() => {
    if (!data) return null;
    return {
      data: [
        {
          x: data.shifts,
          y: data.intensities,
          type: "scattergl",
          mode: "lines",
          line: { color: "#0072B2", width: 1.4 },
          hovertemplate: "shift=%{x:.1f} cm⁻¹<br>I=%{y:.3f}<extra></extra>",
        },
      ],
      layout: {
        margin: { t: 10, b: 42, l: 52, r: 20 },
        plot_bgcolor: "white",
        paper_bgcolor: "white",
        xaxis: { title: "Raman shift (cm⁻¹)", gridcolor: "#eee", linecolor: "#ccc", mirror: true },
        yaxis: { title: "Intensity (preprocessed)", gridcolor: "#eee", linecolor: "#ccc", mirror: true },
      },
    };
  }, [data]);

  // Mini-map: fixed-range grey canvas showing every pixel of the full map,
  // with the selected point ringed in red on top. The axis ranges are pinned
  // to the map extent so the map never auto-zooms around just the red marker.
  // Even when the layout endpoint didn't return the full point cloud (e.g.
  // a PLS-DA run where only labelled rows are kept), we still render a
  // minimal mini-map with just the red marker so the user gets coordinates
  // and a visual anchor.
  const miniMap = useMemo(() => {
    if (!data?.xy) return null;
    const xys = layout?.xy ?? [];

    if (xys.length === 0) {
      // Single-point fallback: no background grid, just the red marker.
      // Keep an aspect-locked canvas so the marker has room around it.
      const [cx, cy] = data.xy;
      const halfX = 1;
      const halfY = 1;
      return {
        data: [
          {
            x: [cx], y: [cy], type: "scattergl", mode: "markers",
            marker: { size: 18, color: "#E53935", symbol: "circle-open", line: { width: 3 } },
            hovertemplate: "selected<br>x=%{x:.2f}  y=%{y:.2f}<extra></extra>",
            showlegend: false,
          },
        ],
        layout: {
          margin: { t: 8, b: 38, l: 42, r: 10 },
          plot_bgcolor: "#f1f5f9", paper_bgcolor: "white",
          annotations: [{
            text: "Map layout not available for this model",
            xref: "paper", yref: "paper", x: 0.5, y: 0.05,
            showarrow: false, font: { size: 10, color: "#64748b" },
          }],
          xaxis: {
            title: "X (µm)",
            range: [cx - halfX, cx + halfX],
            fixedrange: true, showgrid: false, zeroline: false,
            linecolor: "#ccc", mirror: true, constrain: "domain",
          },
          yaxis: {
            title: "Y (µm)",
            range: [cy - halfY, cy + halfY],
            fixedrange: true, showgrid: false, zeroline: false,
            linecolor: "#ccc", mirror: true, scaleanchor: "x", scaleratio: 1,
          },
        },
      };
    }

    const xs = xys.map((p) => p[0]);
    const ys = xys.map((p) => p[1]);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const yMin = Math.min(...ys);
    const yMax = Math.max(...ys);
    const xSpan = Math.max(xMax - xMin, 1);
    const ySpan = Math.max(yMax - yMin, 1);
    const xPad = xSpan * 0.04;
    const yPad = ySpan * 0.04;

    // Estimate pixel size from the median nearest-neighbour spacing on X so
    // grey squares actually tile the map (big enough to fill, small enough
    // not to overlap wildly).
    const uniqueXs = Array.from(new Set(xs)).sort((a, b) => a - b);
    const uniqueYs = Array.from(new Set(ys)).sort((a, b) => a - b);
    const dxs: number[] = [];
    for (let i = 1; i < uniqueXs.length; i++) dxs.push(uniqueXs[i] - uniqueXs[i - 1]);
    const dys: number[] = [];
    for (let i = 1; i < uniqueYs.length; i++) dys.push(uniqueYs[i] - uniqueYs[i - 1]);
    const medX = dxs.length ? dxs.sort((a, b) => a - b)[Math.floor(dxs.length / 2)] : xSpan / Math.sqrt(xs.length);
    const medY = dys.length ? dys.sort((a, b) => a - b)[Math.floor(dys.length / 2)] : ySpan / Math.sqrt(ys.length);
    const markerPx = Math.max(4, Math.min(22, Math.round(240 / Math.max(uniqueXs.length, uniqueYs.length))));

    void medX; void medY; // reserved for future sizing tweaks

    return {
      data: [
        {
          x: xs, y: ys, type: "scattergl", mode: "markers",
          marker: { size: markerPx, color: "#cbd5e1", symbol: "square", line: { width: 0 } },
          hoverinfo: "skip", showlegend: false,
        },
        {
          x: [data.xy[0]], y: [data.xy[1]], type: "scattergl", mode: "markers",
          marker: { size: markerPx + 6, color: "#E53935", symbol: "circle-open", line: { width: 3 } },
          hovertemplate: "selected<br>x=%{x:.2f}  y=%{y:.2f}<extra></extra>",
          showlegend: false,
        },
      ],
      layout: {
        margin: { t: 8, b: 38, l: 42, r: 10 },
        plot_bgcolor: "#f1f5f9",   // soft grey canvas, matches the squares
        paper_bgcolor: "white",
        xaxis: {
          title: "X (µm)",
          range: [xMin - xPad, xMax + xPad],
          fixedrange: true,
          showgrid: false,
          zeroline: false,
          linecolor: "#ccc",
          mirror: true,
          constrain: "domain",
        },
        yaxis: {
          title: "Y (µm)",
          range: [yMin - yPad, yMax + yPad],
          fixedrange: true,
          showgrid: false,
          zeroline: false,
          linecolor: "#ccc",
          mirror: true,
          scaleanchor: "x",
          scaleratio: 1,
        },
      },
    };
  }, [layout?.xy, data?.xy]);

  if (!target) return null;

  return (
    <Card className="border-primary/40 shadow-sm">
      <CardHeader className="py-3">
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-sm flex items-center gap-2">
              <MapPin className="h-3.5 w-3.5 text-primary" />
              Point inspector
            </CardTitle>
            <CardDescription className="text-xs">
              Click any marker above to inspect the underlying spectrum.
            </CardDescription>
          </div>
          <Button size="sm" variant="ghost" onClick={onClose}>
            <X className="h-3.5 w-3.5" />
          </Button>
        </div>
      </CardHeader>
      <CardContent className="pt-0">
        {error && (
          <p className="text-xs text-destructive">
            Failed to fetch point: {String((error as Error).message)}
          </p>
        )}
        {data && (
          <>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground mb-2">
              <span className="inline-flex items-center gap-1">
                <Hash className="h-3 w-3" /> row <span className="font-mono text-foreground">{data.row_id}</span>
              </span>
              {data.xy && (
                <span>
                  (x, y) = <span className="font-mono text-foreground">
                    {data.xy[0].toFixed(2)}, {data.xy[1].toFixed(2)}
                  </span>
                </span>
              )}
              {data.method && (
                <span>method: <span className="font-mono">{data.method}</span></span>
              )}
              {typeof data.label === "number" && (
                <span>
                  cluster: <span className="font-mono text-foreground">
                    {data.label === -1 ? "noise" : data.label}
                  </span>
                </span>
              )}
              {data.scores && (
                <span>
                  scores: <span className="font-mono text-foreground">
                    [{data.scores.slice(0, 4).map((v) => v.toFixed(2)).join(", ")}
                    {data.scores.length > 4 ? ", …" : ""}]
                  </span>
                </span>
              )}
              {data.embedding && (
                <span>
                  embedding: <span className="font-mono text-foreground">
                    [{data.embedding.map((v) => v.toFixed(2)).join(", ")}]
                  </span>
                </span>
              )}
              {data.abundance && (
                <span>
                  abundance: <span className="font-mono text-foreground">
                    [{data.abundance.map((v) => v.toFixed(2)).join(", ")}]
                  </span>
                </span>
              )}
            </div>
            <div className={miniMap ? "grid gap-3 lg:grid-cols-[1fr_280px]" : ""}>
              <PlotlyChart figure={figure as any} height={240} loading={isFetching} />
              {miniMap && (
                <div className="rounded-md border bg-card/40 p-2">
                  <p className="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">
                    Location on map
                  </p>
                  <PlotlyChart figure={miniMap as any} height={200} />
                </div>
              )}
            </div>
          </>
        )}
        {!data && isFetching && (
          <div className="h-[200px] flex items-center justify-center text-sm text-muted-foreground">
            Loading spectrum…
          </div>
        )}
      </CardContent>
    </Card>
  );
}


/** Convert a Plotly click event to an InspectorTarget. */
export function clickToTarget(
  modelId: string,
  ev: { x: number; y: number; z?: number } | null,
  kind: "scatter" | "heatmap",
): InspectorTarget {
  if (!ev || !modelId) return null;
  if (kind === "heatmap") {
    return { kind: "xy", modelId, x: ev.x, y: ev.y };
  }
  return null; // marker index is injected separately (see wiring below)
}
