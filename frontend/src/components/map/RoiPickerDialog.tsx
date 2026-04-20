import { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Target, X } from "lucide-react";

import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
  DialogFooter,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { PlotlyChart, type PlotlyPointEvent } from "@/components/charts/PlotlyChart";
import { getHeatmapPlot } from "@/api/visualization";
import type { PlotlyJSON } from "@/types/api";

interface RoiPickerDialogProps {
  open: boolean;
  onOpenChange: (v: boolean) => void;
  parameter: string;
  colorscale?: string;
  onConfirm: (range: { xMin: number; xMax: number; yMin: number; yMax: number }) => void;
}

/**
 * Opens a compact heatmap of the active parameter and lets the user click two
 * pixels to define a rectangular ROI. min/max are sorted automatically so the
 * user can click any two opposite corners.
 */
export function RoiPickerDialog({ open, onOpenChange, parameter, colorscale, onConfirm }: RoiPickerDialogProps) {
  const [pts, setPts] = useState<[number, number][]>([]);

  // Reset any previous picks each time the dialog opens.
  useEffect(() => {
    if (open) setPts([]);
  }, [open]);

  const { data: heatmap } = useQuery({
    queryKey: ["viz", "heatmap-plot", "roi-picker", parameter, colorscale],
    queryFn: () =>
      getHeatmapPlot({
        parameter,
        colorscale: colorscale ?? "viridis",
        show_grid: false,
        show_values: false,
      }),
    enabled: open && !!parameter,
  });

  // Overlay markers + ROI rectangle on top of the heatmap.
  const augmentedFigure = useMemo(() => {
    if (!heatmap) return null as PlotlyJSON | null;
    const fig = structuredClone(heatmap) as any;
    const shapes: any[] = Array.isArray(fig.layout?.shapes) ? [...fig.layout.shapes] : [];
    const annotations: any[] = Array.isArray(fig.layout?.annotations) ? [...fig.layout.annotations] : [];

    if (pts.length === 1) {
      // Show a small crosshair on the first click so the user can see where
      // the first corner landed.
      const [x, y] = pts[0];
      shapes.push({
        type: "line", xref: "x", yref: "y",
        x0: x, x1: x, y0: y, y1: y,
        line: { color: "oklch(0.78 0.16 25)", width: 0, dash: "dot" },
      });
      annotations.push({
        x, y, xref: "x", yref: "y",
        text: "①", showarrow: false,
        font: { color: "oklch(0.78 0.16 25)", size: 14, family: "IBM Plex Mono, monospace" },
        bgcolor: "rgba(255,255,255,0.85)", bordercolor: "oklch(0.78 0.16 25)", borderpad: 2,
      });
    } else if (pts.length === 2) {
      const [x0, y0] = pts[0];
      const [x1, y1] = pts[1];
      shapes.push({
        type: "rect", xref: "x", yref: "y",
        x0, x1, y0, y1,
        fillcolor: "oklch(0.78 0.16 25 / 0.18)",
        line: { color: "oklch(0.78 0.16 25)", width: 2, dash: "dash" },
      });
    }

    fig.layout = { ...(fig.layout ?? {}), shapes, annotations, height: 420 };
    return fig as PlotlyJSON;
  }, [heatmap, pts]);

  const handlePointClick = (e: PlotlyPointEvent) => {
    if (pts.length >= 2) {
      // Starting a new selection after two points already picked.
      setPts([[e.x, e.y]]);
    } else {
      setPts([...pts, [e.x, e.y]]);
    }
  };

  const canConfirm = pts.length === 2;

  const handleConfirm = () => {
    if (!canConfirm) return;
    const [a, b] = pts;
    onConfirm({
      xMin: Math.min(a[0], b[0]),
      xMax: Math.max(a[0], b[0]),
      yMin: Math.min(a[1], b[1]),
      yMax: Math.max(a[1], b[1]),
    });
    onOpenChange(false);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Target className="h-4 w-4" />
            Pick region of interest
          </DialogTitle>
          <DialogDescription>
            {pts.length === 0 && <>Click two pixels on the map to define opposite corners of the ROI.</>}
            {pts.length === 1 && <>First corner set — click a second pixel to complete the rectangle.</>}
            {pts.length === 2 && <>ROI set. Confirm to restrict the mean to this area.</>}
          </DialogDescription>
        </DialogHeader>

        <div className="mt-3">
          <PlotlyChart figure={augmentedFigure} height={420} onPointClick={handlePointClick} />
        </div>

        {pts.length > 0 && (
          <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginTop: 8, letterSpacing: "0.04em" }}>
            {pts.length >= 1 && (
              <div>
                ① X={pts[0][0].toFixed(1)} μm · Y={pts[0][1].toFixed(1)} μm
              </div>
            )}
            {pts.length >= 2 && (
              <div>
                ② X={pts[1][0].toFixed(1)} μm · Y={pts[1][1].toFixed(1)} μm
              </div>
            )}
          </div>
        )}

        <DialogFooter className="mt-4 flex gap-2">
          <Button variant="outline" size="sm" onClick={() => setPts([])} disabled={pts.length === 0}>
            <X className="mr-1.5 h-3.5 w-3.5" /> Reset
          </Button>
          <Button variant="outline" size="sm" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button variant="accent" size="sm" onClick={handleConfirm} disabled={!canConfirm}>
            Use this region
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
