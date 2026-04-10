import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Crop, CheckCircle, RefreshCw, MousePointer2, X } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Section } from "@/components/common/Section";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { EmptyState } from "@/components/common/EmptyState";

import { useAppStore } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { getSpectrumPlot } from "@/api/visualization";
import { setCrop, clearCrop } from "@/api/fitting";
import { toast } from "sonner";

export function CropPage() {
  const qc = useQueryClient();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });

  const cropRange = useAppStore((s) => s.cropRange);
  const setCropRange = useAppStore((s) => s.setCropRange);

  const shiftMin = info?.shift_range?.[0] ?? 0;
  const shiftMax = info?.shift_range?.[1] ?? 4000;

  const [minInput, setMinInput] = useState<number>(cropRange[0] ?? shiftMin);
  const [maxInput, setMaxInput] = useState<number>(cropRange[1] ?? shiftMax);
  const isCropped = cropRange[0] !== null && cropRange[1] !== null;

  const [drawMode, setDrawMode] = useState(false);
  const [pendingStart, setPendingStart] = useState<number | null>(null);

  // Stable refs so the click handler doesn't cause Plotly re-renders
  const drawModeRef = useRef(drawMode);
  drawModeRef.current = drawMode;
  const pendingStartRef = useRef(pendingStart);
  pendingStartRef.current = pendingStart;

  const handleChartClick = useCallback((pt: { x: number; y: number }) => {
    if (!drawModeRef.current) return;
    if (pendingStartRef.current === null) {
      setPendingStart(pt.x);
    } else {
      const lo = Math.min(pendingStartRef.current, pt.x);
      const hi = Math.max(pendingStartRef.current, pt.x);
      setMinInput(lo);
      setMaxInput(hi);
      setPendingStart(null);
      setDrawMode(false);
    }
  }, []);

  useEffect(() => {
    if (cropRange[0] === null) setMinInput(shiftMin);
    if (cropRange[1] === null) setMaxInput(shiftMax);
  }, [shiftMin, shiftMax, cropRange]);

  const { data: spectrumPlot } = useQuery({
    queryKey: ["viz", "spectrum-plot", "crop-page", isCropped, cropRange[0], cropRange[1]],
    queryFn: () => getSpectrumPlot({ show_processed: true }),
    enabled: !!info?.loaded,
  });

  const applyMut = useMutation({
    mutationFn: () => setCrop(minInput, maxInput),
    onSuccess: () => {
      setCropRange([minInput, maxInput]);
      qc.removeQueries({ queryKey: ["viz", "spectrum-plot"] });
      qc.invalidateQueries({ queryKey: ["viz"] });
      qc.invalidateQueries({ queryKey: ["fitting"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
    },
  });

  const clearMut = useMutation({
    mutationFn: () => clearCrop(),
    onSuccess: () => {
      setCropRange([null, null]);
      setMinInput(shiftMin);
      setMaxInput(shiftMax);
      qc.removeQueries({ queryKey: ["viz", "spectrum-plot"] });
      qc.invalidateQueries({ queryKey: ["viz"] });
      qc.invalidateQueries({ queryKey: ["fitting"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
    },
  });

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Crop}
        title="Load a dataset first"
        description="Cropping requires data. Go back to the Data tab to upload a file."
      />
    );
  }

  // Build augmented figure with crop region + pending click
  const augmentedFigure = (() => {
    if (!spectrumPlot) return spectrumPlot;
    const fig = structuredClone(spectrumPlot) as any;
    const shapes: any[] = (fig.layout?.shapes as any[]) ?? [];

    // Green crop region
    shapes.push({
      type: "rect", xref: "x", yref: "y domain",
      x0: minInput, x1: maxInput, y0: 0, y1: 1,
      fillcolor: "rgba(34,197,94,0.1)",
      line: { color: "rgba(34,197,94,0.5)", width: 2, dash: "dash" },
    });
    // Border lines
    shapes.push(
      { type: "line", xref: "x", yref: "y domain", x0: minInput, x1: minInput, y0: 0, y1: 1, line: { color: "rgba(34,197,94,0.7)", width: 1.5, dash: "dot" } },
      { type: "line", xref: "x", yref: "y domain", x0: maxInput, x1: maxInput, y0: 0, y1: 1, line: { color: "rgba(34,197,94,0.7)", width: 1.5, dash: "dot" } },
    );

    // Dim areas outside crop (gray overlay)
    if (minInput > shiftMin) {
      shapes.push({
        type: "rect", xref: "x", yref: "y domain",
        x0: shiftMin, x1: minInput, y0: 0, y1: 1,
        fillcolor: "rgba(0,0,0,0.08)", line: { width: 0 },
      });
    }
    if (maxInput < shiftMax) {
      shapes.push({
        type: "rect", xref: "x", yref: "y domain",
        x0: maxInput, x1: shiftMax, y0: 0, y1: 1,
        fillcolor: "rgba(0,0,0,0.08)", line: { width: 0 },
      });
    }

    // Pending start line in draw mode
    if (pendingStart !== null) {
      shapes.push({
        type: "line", xref: "x", yref: "y domain",
        x0: pendingStart, x1: pendingStart, y0: 0, y1: 1,
        line: { color: "rgba(34,197,94,0.9)", width: 2.5, dash: "dash" },
      });
    }

    fig.layout.shapes = shapes;
    return fig;
  })();

  return (
    <div className="space-y-6">
      <Section
        title="Spectrum cropping"
        description="Select the Raman-shift range to analyze. Click on the chart or use the inputs below."
      >
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <CardTitle className="text-base">
                  {isCropped
                    ? `Crop: ${cropRange[0]!.toFixed(0)} – ${cropRange[1]!.toFixed(0)} cm⁻¹`
                    : `Full range: ${shiftMin.toFixed(0)} – ${shiftMax.toFixed(0)} cm⁻¹`}
                </CardTitle>
                <CardDescription>
                  {drawMode
                    ? pendingStart === null
                      ? "Click on the spectrum to set the START of the crop range"
                      : `Start: ${pendingStart.toFixed(0)} cm⁻¹ — click to set the END`
                    : "Click 'Select on chart' to define the range visually, or use the inputs below."}
                </CardDescription>
              </div>
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant={drawMode ? "default" : "outline"}
                  onClick={() => { setDrawMode(!drawMode); setPendingStart(null); }}
                  className={drawMode ? "bg-green-600 hover:bg-green-700 text-white" : ""}
                >
                  {drawMode ? <><X className="mr-1.5 h-3.5 w-3.5" /> Cancel</> : <><MousePointer2 className="mr-1.5 h-3.5 w-3.5" /> Select on chart</>}
                </Button>
                {isCropped && (
                  <Button size="sm" variant="outline" onClick={() => clearMut.mutate()}>
                    <RefreshCw className="mr-1.5 h-3.5 w-3.5" /> Reset
                  </Button>
                )}
              </div>
            </div>

            {/* Min/Max inputs + Apply — above the chart so they never get covered */}
            <div className="grid gap-3 md:grid-cols-[1fr_1fr_auto_auto] items-end pt-2">
              <div>
                <Label className="text-xs">Min (cm⁻¹)</Label>
                <NumberInput value={minInput} onChange={setMinInput} min={shiftMin} max={shiftMax} step={1} />
              </div>
              <div>
                <Label className="text-xs">Max (cm⁻¹)</Label>
                <NumberInput value={maxInput} onChange={setMaxInput} min={shiftMin} max={shiftMax} step={1} />
              </div>
              <Button
                disabled={minInput >= maxInput || applyMut.isPending}
                onClick={() => applyMut.mutate()}
                className="bg-green-600 hover:bg-green-700 text-white"
              >
                <Crop className="mr-1.5 h-3.5 w-3.5" />
                Apply crop
              </Button>
            </div>
          </CardHeader>
          <CardContent className="px-0 pb-0 overflow-hidden">
            <PlotlyChart
              figure={augmentedFigure}
              height={450}
              onPointClick={handleChartClick}
            />
          </CardContent>
        </Card>

        {isCropped && (
          <div className="rounded-lg border border-green-300 dark:border-green-700 bg-green-50 dark:bg-green-950/20 p-4 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <CheckCircle className="h-5 w-5 text-green-500" />
              <div>
                <p className="font-semibold text-green-900 dark:text-green-100">
                  Crop active: {cropRange[0]!.toFixed(0)} – {cropRange[1]!.toFixed(0)} cm⁻¹
                </p>
                <p className="text-xs text-green-700 dark:text-green-300">Next: configure and run peak fitting.</p>
              </div>
            </div>
            <a href="/fit" className="inline-flex items-center gap-1.5 rounded-md bg-green-600 px-4 py-2 text-sm font-medium text-white hover:bg-green-700 transition-colors">
              Next: Peak Fit
            </a>
          </div>
        )}
      </Section>
    </div>
  );
}
