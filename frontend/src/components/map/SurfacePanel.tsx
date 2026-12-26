import { useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Image } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Fold } from "@/components/common/Fold";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { FigureExportButtons } from "@/components/charts/FigureExportButtons";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { CustomParameterCalculator } from "@/components/map/CustomParameterCalculator";
import { ParameterSelect } from "@/components/map/ParameterSelect";
import { HideNoise } from "@/components/map/HideNoise";
import { figureLabel } from "@/components/map/parameterNames";
import { RangeFields } from "@/components/map/RangeFields";
import {
  AUTOMATIC, completeRange, outliersOf, span, valueSpan, withSceneRanges, withTrace, type Range,
} from "@/components/map/ranges";
import { useMapResults, useShownParameter } from "@/components/map/useMapResults";
import { getCameraPresets, getColorscales, getSurfacePlot } from "@/api/visualization";
import { EXPORT_PRESETS, TURN_AND_ZOOM, type PlotlyGraphDivLike } from "@/lib/plotlyExport";
import { useAppStore } from "@/store/appStore";
import type { Surface3DPlotRequest } from "@/types/api";

const COLORSCALES = ["Viridis", "Plasma", "Inferno", "Turbo", "Blues", "Greys"];
const CAMERAS = ["Publication (45°)", "Top", "Side", "Front", "Isometric"];

export function SurfacePanel() {
  const { results, peakNames, version } = useMapResults();
  const colorscale = useAppStore((s) => s.surfaceColorscale);
  const cameraPreset = useAppStore((s) => s.surfaceCameraPreset);
  const eye = useAppStore((s) => s.surfaceEye);
  const contours = useAppStore((s) => s.surfaceShowContours);
  const opacity = useAppStore((s) => s.surfaceOpacity);
  const downsample = useAppStore((s) => s.surfaceDownsample);
  const maxPoints = useAppStore((s) => s.surfaceMaxPoints);
  const labels = useAppStore((s) => s.surfaceLabels);
  const fonts = useAppStore((s) => s.surfaceFonts);
  const cmin = useAppStore((s) => s.surfaceCmin);
  const cmax = useAppStore((s) => s.surfaceCmax);
  const hideNoise = useAppStore((s) => s.hideNoise);
  const {
    setSurfaceColorscale, setSurfaceCameraPreset, setSurfaceEye: setEye,
    setSurfaceShowContours, setSurfaceOpacity, setSurfaceDownsample, setSurfaceMaxPoints,
    setSurfaceLabels: setLabels, setSurfaceFonts: setFonts, setSurfaceRange,
  } = useAppStore.getState();
  const [xRange, setXRange] = useState<Range>(AUTOMATIC);
  const [yRange, setYRange] = useState<Range>(AUTOMATIC);
  const [zRange, setZRange] = useState<Range>(AUTOMATIC);

  const { data: colorscales } = useQuery({ queryKey: ["viz", "colorscales"], queryFn: getColorscales });
  const { data: presets } = useQuery({ queryKey: ["viz", "camera-presets"], queryFn: getCameraPresets });
  // "Custom" starts from the view of the preset before it.
  useEffect(() => {
    const preset = presets?.presets[cameraPreset];
    if (preset) setEye(preset);
  }, [cameraPreset, presets, setEye]);

  const [parameter, chooseParameter] = useShownParameter(() => setZRange(AUTOMATIC));

  const name = parameter ? figureLabel(parameter, peakNames) : undefined;
  const request: Surface3DPlotRequest | null = parameter ? {
    parameter,
    hide_noise: hideNoise,
    colorscale,
    camera_preset: cameraPreset,
    camera_eye: cameraPreset === "Custom" ? eye : undefined,
    show_contours: contours,
    opacity,
    downsample,
    max_points: maxPoints,
    title: labels.title,
    x_label: labels.xLabel,
    y_label: labels.yLabel,
    z_label: labels.zLabel || name,
    fonts,
  } : null;
  const { data: plot, isFetching, isPlaceholderData } = useQuery({
    queryKey: ["viz", "surface-plot", request, version],
    queryFn: () => getSurfacePlot(request!),
    enabled: !!request,
    placeholderData: keepPreviousData,
  });

  const automatic = useMemo(() => valueSpan(plot), [plot]);
  const outliers = useMemo(() => outliersOf(plot), [plot]);
  const xSpan = useMemo(() => span(results?.x_values ?? []), [results]);
  const ySpan = useMemo(() => span(results?.y_values ?? []), [results]);
  const figure = useMemo(() => {
    if (!plot) return undefined;
    const colours = completeRange([cmin, cmax], automatic);
    // Turned with the mouse, the surface stays so until another view is chosen.
    const kept = { ...plot, layout: { ...plot.layout, uirevision: "surface" } };
    return withSceneRanges(colours ? withTrace(kept, { cmin: colours[0], cmax: colours[1] }) : kept, {
      x: completeRange(xRange, xSpan), y: completeRange(yRange, ySpan), z: completeRange(zRange, automatic),
    });
  }, [plot, automatic, xSpan, ySpan, cmin, cmax, xRange, yRange, zRange]);

  // The exports read the view on screen (rotated with the mouse) from the live chart.
  const graphDivRef = useRef<PlotlyGraphDivLike | null>(null);

  return (
    <div className="grid gap-4 lg:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Parameter & appearance</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <ParameterSelect value={parameter} onChange={chooseParameter} />
            <CustomParameterCalculator onCalculated={chooseParameter} />
            <div>
              <Label className="text-xs">Colour scale</Label>
              <Select value={colorscale} onValueChange={setSurfaceColorscale}>
                <SelectTrigger aria-label="Colour scale">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(colorscales?.surface ?? COLORSCALES).map((c) => (
                    <SelectItem key={c} value={c}>{c}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <RangeFields labels={["Lowest colour", "Highest colour"]} value={[cmin, cmax]} auto={automatic}
              outliers={outliers} onChange={([low, high]) => setSurfaceRange(low, high)} />
            <HideNoise />
            <SliderWithValue label="Opacity" value={opacity} onChange={setSurfaceOpacity} min={0.7} max={1.0} step={0.05} precision={2} />
            <label className="flex cursor-pointer items-center gap-2 text-sm">
              <Checkbox checked={contours} onCheckedChange={(v) => setSurfaceShowContours(v === true)} />
              Show contour lines
            </label>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Camera</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Select value={cameraPreset} onValueChange={setSurfaceCameraPreset}>
              <SelectTrigger aria-label="Camera">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {[...(presets ? Object.keys(presets.presets) : CAMERAS), "Custom"].map((p) => (
                  <SelectItem key={p} value={p}>{p}</SelectItem>
                ))}
              </SelectContent>
            </Select>
            {cameraPreset === "Custom" && (
              <div className="space-y-2">
                <SliderWithValue label="Eye X" value={eye.x} onChange={(x) => setEye({ ...eye, x })} min={-2.5} max={2.5} step={0.05} precision={2} />
                <SliderWithValue label="Eye Y" value={eye.y} onChange={(y) => setEye({ ...eye, y })} min={-2.5} max={2.5} step={0.05} precision={2} />
                <SliderWithValue label="Eye Z" value={eye.z} onChange={(z) => setEye({ ...eye, z })} min={-2.5} max={2.5} step={0.05} precision={2} />
              </div>
            )}
          </CardContent>
        </Card>

        <Fold title="Labels and fonts">
          <p className="text-xs text-muted-foreground">LaTeX supported in titles and labels.</p>
          {([["Title", "title"], ["X label", "xLabel"], ["Y label", "yLabel"], ["Z label", "zLabel"]] as const).map(
            ([label, key]) => (
              <div key={key}>
                <Label className="text-xs">{label}</Label>
                <Input aria-label={label} value={labels[key]} onChange={(e) => setLabels({ [key]: e.target.value })} />
              </div>
            ),
          )}
          <div className="grid grid-cols-2 gap-3 pt-2">
            <SliderWithValue label="Title" value={fonts.title} onChange={(title) => setFonts({ title })} min={8} max={48} />
            <SliderWithValue label="Axes" value={fonts.axes} onChange={(axes) => setFonts({ axes })} min={8} max={32} />
            <SliderWithValue label="Ticks" value={fonts.ticks} onChange={(ticks) => setFonts({ ticks })} min={6} max={24} />
          </div>
        </Fold>

        <Fold title="Axis ranges">
          <p className="text-xs text-muted-foreground">Leave a field empty for the automatic value.</p>
          <RangeFields labels={["X min", "X max"]} value={xRange} auto={xSpan} onChange={setXRange} />
          <RangeFields labels={["Y min", "Y max"]} value={yRange} auto={ySpan} onChange={setYRange} />
          <RangeFields labels={["Z min", "Z max"]} value={zRange} auto={automatic} onChange={setZRange} />
        </Fold>

        <Fold title="Performance">
          <label className="flex cursor-pointer items-center gap-2 text-sm">
            <Checkbox checked={downsample} onCheckedChange={(v) => setSurfaceDownsample(v === true)} />
            Downsample large maps
          </label>
          {downsample && (
            <SliderWithValue label="Max points" value={maxPoints} onChange={setSurfaceMaxPoints} min={1000} max={50000} step={1000} />
          )}
        </Fold>
      </div>

      {/* In view while the options are changed, as in HeatmapPanel. */}
      <Card className="max-lg:order-first lg:sticky lg:top-[72px] lg:self-start">
        <CardContent className="p-4 [container-type:inline-size]">
          {/* Not taller than wide: the sides of the surface would be cut off. */}
          <PlotlyChart
            figure={figure}
            height="min(clamp(420px, 100vh - 210px, 720px), 95cqw - 48px)"
            loading={isFetching}
            graphDivRef={graphDivRef}
          />
          <p className="mt-2 text-xs text-muted-foreground">{TURN_AND_ZOOM}</p>
          <div className="mt-3 flex flex-wrap items-center gap-3 border-t pt-3">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Image className="h-3.5 w-3.5" /> Save this view
            </span>
            <FigureExportButtons
              className="min-w-[260px] flex-1"
              figure={figure}
              basename={`nitida_surface_${parameter ?? "map"}`}
              options={EXPORT_PRESETS.surface}
              graphDivRef={graphDivRef}
              disabled={!figure || isPlaceholderData}
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
