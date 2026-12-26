import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Crop, RefreshCw, MousePointer2, X } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { PageHead } from "@/components/ui/PageHead";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { useTwoClickRegionDraw } from "@/components/charts/useTwoClickRegionDraw";
import { EmptyState } from "@/components/common/EmptyState";
import { plain } from "@/components/map/modelText";

import { refreshProcessed } from "@/lib/datasetQueries";
import { useAppStore } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { getSpectrumPlot } from "@/api/visualization";
import { setCrop, clearCrop } from "@/api/fitting";

export function CropPage() {
  const qc = useQueryClient();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });

  const cropRange = useAppStore((s) => s.cropRange);
  const setCropRange = useAppStore((s) => s.setCropRange);

  const shiftMin = info?.shift_range?.[0] ?? 0;
  const shiftMax = info?.shift_range?.[1] ?? 4000;

  // null = nothing typed since the last "Apply": the field shows the crop in use.
  const [typedMin, setMinInput] = useState<number | null>(null);
  const [typedMax, setMaxInput] = useState<number | null>(null);
  const minInput = typedMin ?? cropRange[0] ?? shiftMin;
  const maxInput = typedMax ?? cropRange[1] ?? shiftMax;
  const isCropped = cropRange[0] !== null && cropRange[1] !== null;
  /** Limits that are not in use yet. */
  const chosen = minInput !== (cropRange[0] ?? shiftMin) || maxInput !== (cropRange[1] ?? shiftMax);

  const [drawMode, setDrawMode] = useState(false);
  const { pendingStart, handlePointClick } = useTwoClickRegionDraw({
    enabled: drawMode,
    onComplete: (min, max) => {
      setMinInput(min);
      setMaxInput(max);
      setDrawMode(false);
    },
    onCancel: () => setDrawMode(false),
  });

  // With what the crop leaves out: to widen it one has to see what is there.
  const { data: spectrumPlot, isFetching } = useQuery({
    queryKey: ["viz", "spectrum-plot", "whole-range"],
    queryFn: () => getSpectrumPlot({ show_processed: true, whole_range: true }),
    enabled: !!info?.loaded,
  });

  const applyMut = useMutation({
    mutationFn: ([min, max]: [number, number]) => setCrop(min, max),
    onSuccess: (_, applied) => {
      setCropRange(applied);
      // What was typed while the server was answering stays.
      setMinInput((typed) => (typed === applied[0] ? null : typed));
      setMaxInput((typed) => (typed === applied[1] ? null : typed));
      refreshProcessed(qc);
    },
  });

  const clearMut = useMutation({
    mutationFn: () => clearCrop(),
    onSuccess: () => {
      setCropRange([null, null]);
      setMinInput(null);
      setMaxInput(null);
      refreshProcessed(qc);
    },
  });

  // One at a time: two requests could overtake each other.
  const busy = applyMut.isPending || clearMut.isPending;

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Crop}
        title="Load a dataset first"
        description="Cropping requires data. Go back to the Data tab to upload a file."
      />
    );
  }

  // What stays is left as it is, the rest is covered; dashed until it is applied.
  const augmentedFigure = spectrumPlot && (() => {
    const area = { type: "rect", xref: "x", yref: "y domain", y0: 0, y1: 1, layer: "above" };
    const outside = { fillcolor: "rgba(128,128,128,0.28)", line: { width: 0 } };
    const line = (x: number, style: object) =>
      ({ type: "line", xref: "x", yref: "y domain", x0: x, x1: x, y0: 0, y1: 1, line: { color: "#16a34a", width: 2, ...style } });
    const edge = { dash: chosen ? "dash" : "solid" };
    const shapes = [
      ...(minInput > shiftMin ? [{ ...area, ...outside, x0: shiftMin, x1: minInput }, line(minInput, edge)] : []),
      ...(maxInput < shiftMax ? [{ ...area, ...outside, x0: maxInput, x1: shiftMax }, line(maxInput, edge)] : []),
      ...(pendingStart !== null ? [line(pendingStart, { dash: "dot" })] : []),
    ];
    // The zoom stays while the limits are set: it is what makes a click precise.
    return { ...spectrumPlot, layout: { ...spectrumPlot.layout, shapes, uirevision: "crop" } };
  })();

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 03"
        title="Spectrum cropping"
        desc="Keep only the range of Raman shift to analyse: type its limits, or press “Select on chart” and click its two ends."
        actions={
          <>
            <Button
              size="sm"
              variant={drawMode ? "accent" : "outline"}
              onClick={() => setDrawMode(!drawMode)}
              className={!drawMode && !isCropped && !chosen ? "guide-glow" : ""}
            >
              {drawMode ? <><X className="mr-1.5 h-3.5 w-3.5" /> Cancel</> : <><MousePointer2 className="mr-1.5 h-3.5 w-3.5" /> Select on chart</>}
            </Button>
            {isCropped && (
              <Button size="sm" variant="outline" onClick={() => clearMut.mutate()} disabled={busy}>
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" /> Reset
              </Button>
            )}
            <Button
              variant="accent"
              size="sm"
              disabled={!chosen || minInput >= maxInput || busy}
              onClick={() => applyMut.mutate([minInput, maxInput])}
              className={chosen ? "guide-glow" : ""}
            >
              <Crop className="mr-1.5 h-3.5 w-3.5" /> Apply crop
            </Button>
          </>
        }
      />
      <Card>
        <CardHeader>
          <div>
            <CardTitle className="text-base">
              {isCropped
                ? `Crop: ${plain(cropRange[0]!)} – ${plain(cropRange[1]!)} cm⁻¹`
                : `Full range: ${plain(shiftMin)} – ${plain(shiftMax)} cm⁻¹`}
            </CardTitle>
            <CardDescription>
              {drawMode
                ? pendingStart === null
                  ? "Click on the spectrum to set the START of the crop range"
                  : `Start: ${plain(pendingStart)} cm⁻¹ — click to set the END`
                : chosen ? "The dashed range is not applied yet." : "The fits, the map and every chart use this range."}
            </CardDescription>
          </div>

          {/* Min/Max inputs — above the chart so they never get covered */}
          <div className="grid gap-3 md:grid-cols-2 items-end pt-2">
            <div>
              <Label className="text-xs" htmlFor="crop-min">Min (cm⁻¹)</Label>
              <NumberInput id="crop-min" value={minInput} onChange={setMinInput} min={shiftMin} max={shiftMax} step={1} />
            </div>
            <div>
              <Label className="text-xs" htmlFor="crop-max">Max (cm⁻¹)</Label>
              <NumberInput id="crop-max" value={maxInput} onChange={setMaxInput} min={shiftMin} max={shiftMax} step={1} />
            </div>
          </div>
          {minInput >= maxInput && (
            <p className="text-xs text-destructive">The minimum must be below the maximum.</p>
          )}
        </CardHeader>
        <CardContent className="px-0 pb-0 overflow-hidden">
          <PlotlyChart
            figure={augmentedFigure}
            height={450}
            loading={isFetching}
            onCursorClick={({ x }) => handlePointClick({ x: Number(plain(x)) })}
          />
        </CardContent>
      </Card>
    </div>
  );
}
