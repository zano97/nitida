import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Target, X } from "lucide-react";

import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { pixelText } from "@/components/map/modelText";
import { figureLabel } from "@/components/map/parameterNames";
import { withTrace } from "@/components/map/ranges";
import { useMapResults } from "@/components/map/useMapResults";
import { getHeatmapPlot } from "@/api/visualization";
import type { HeatmapPlotRequest, PlotlyJSON } from "@/types/api";

/** A rectangle of pixels, its borders included, in μm. */
export interface Region {
  x: [number, number];
  y: [number, number];
}

/** Half of the distance between two pixels. */
const halfStep = (places: number[]) =>
  places.length > 1 ? (Math.max(...places) - Math.min(...places)) / (places.length - 1) / 2 : 0.5;

/** The heatmap of a parameter, where two clicks choose a rectangle. Mounted while it is open. */
export function RoiPickerDialog({ parameter, colorscale, onClose, onConfirm }: {
  parameter: string;
  colorscale: string;
  onClose: () => void;
  onConfirm: (region: Region) => void;
}) {
  const { results, peakNames, version } = useMapResults();
  const [corners, setCorners] = useState<{ x: number; y: number }[]>([]);
  const [first, second] = corners;

  const name = figureLabel(parameter, peakNames);
  const request: HeatmapPlotRequest = {
    parameter, colorscale, colorbar_label: name, show_values: true,
  };
  const { data: heatmap, isFetching } = useQuery({
    queryKey: ["viz", "heatmap-plot", request, version],
    queryFn: () => getHeatmapPlot(request),
  });

  const [halfX, halfY] = useMemo(() => [halfStep(results?.x_values ?? []), halfStep(results?.y_values ?? [])], [results]);
  const figure = useMemo((): PlotlyJSON | undefined => {
    if (!heatmap) return undefined;
    // Around the pixels, not through the middle of them. The first corner is a rectangle of one.
    const { x, y } = second ?? first ?? { x: 0, y: 0 };
    const around = first && {
      type: "rect", x0: Math.min(first.x, x) - halfX, x1: Math.max(first.x, x) + halfX,
      y0: Math.min(first.y, y) - halfY, y1: Math.max(first.y, y) + halfY,
    };
    return {
      // A click on a cell carries this name, a click beside the map does not.
      ...withTrace(heatmap, { name: "map" }),
      layout: {
        ...heatmap.layout,
        // Who zoomed in to choose a corner stays there for the other one.
        uirevision: "map",
        // White under black is seen on every colour scale.
        shapes: around ? [["#fff", 5], ["#111", 2]].map(([color, width]) => ({ ...around, line: { color, width } })) : [],
      },
    };
  }, [heatmap, first, second, halfX, halfY]);

  const confirm = () => {
    onConfirm({
      x: [Math.min(first.x, second.x), Math.max(first.x, second.x)],
      y: [Math.min(first.y, second.y), Math.max(first.y, second.y)],
    });
    onClose();
  };

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2 text-base">
            <Target className="h-4 w-4" /> Choose an area of the map
          </DialogTitle>
          <DialogDescription>
            {!first ? "Click two pixels: the opposite corners of the area."
              : !second ? "First corner set. Click a second pixel to complete the rectangle."
              : "Area set. Use it, or click again to choose another one."}
          </DialogDescription>
        </DialogHeader>

        <PlotlyChart figure={figure} height={420} loading={isFetching}
          onPointClick={({ x, y, traceName }) => {
            if (traceName) setCorners(second ? [{ x, y }] : [...corners, { x, y }]);
          }} />

        {/* Always there: the buttons must not move under the mouse with the second click. */}
        <p className="num min-h-4 text-xs text-muted-foreground">
          {first && `From ${pixelText(first.x, first.y)}${second ? ` to ${pixelText(second.x, second.y)}` : ""} μm`}
        </p>

        <DialogFooter className="flex gap-2">
          <Button variant="outline" size="sm" onClick={() => setCorners([])} disabled={!first}>
            <X className="h-3.5 w-3.5" /> Reset
          </Button>
          <Button variant="outline" size="sm" onClick={onClose}>Cancel</Button>
          <Button variant="accent" size="sm" onClick={confirm} disabled={!second}>Use this area</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
