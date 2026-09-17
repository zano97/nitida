import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Image } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Checkbox } from "@/components/ui/checkbox";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { useAppStore } from "@/store/appStore";
import { getMapResults } from "@/api/map";
import { getSurfacePlot, getColorscales, getCameraPresets, exportFigure } from "@/api/visualization";
import { CustomParameterCalculator } from "@/components/map/CustomParameterCalculator";
import { FigureExportButtons } from "@/components/charts/FigureExportButtons";
import { EXPORT_PRESETS, type PlotlyGraphDivLike } from "@/lib/plotlyExport";
import type { Surface3DPlotRequest } from "@/types/api";

export function SurfacePanel({ parameters }: { parameters: string[] }) {
  const param = useAppStore((s) => s.surfaceParameter);
  const setParam = useAppStore((s) => s.setSurfaceParameter);
  const colorscale = useAppStore((s) => s.surfaceColorscale);
  const setColorscale = useAppStore((s) => s.setSurfaceColorscale);
  const cameraPreset = useAppStore((s) => s.surfaceCameraPreset);
  const setCameraPreset = useAppStore((s) => s.setSurfaceCameraPreset);
  const eye = useAppStore((s) => s.surfaceEye);
  const setEye = useAppStore((s) => s.setSurfaceEye);
  const contours = useAppStore((s) => s.surfaceShowContours);
  const setContours = useAppStore((s) => s.setSurfaceShowContours);
  const opacity = useAppStore((s) => s.surfaceOpacity);
  const setOpacity = useAppStore((s) => s.setSurfaceOpacity);
  const downsample = useAppStore((s) => s.surfaceDownsample);
  const setDownsample = useAppStore((s) => s.setSurfaceDownsample);
  const maxPoints = useAppStore((s) => s.surfaceMaxPoints);
  const setMaxPoints = useAppStore((s) => s.setSurfaceMaxPoints);
  const labels = useAppStore((s) => s.surfaceLabels);
  const setLabels = useAppStore((s) => s.setSurfaceLabels);
  const fonts = useAppStore((s) => s.surfaceFonts);
  const setFonts = useAppStore((s) => s.setSurfaceFonts);
  const cmin = useAppStore((s) => s.surfaceCmin);
  const cmax = useAppStore((s) => s.surfaceCmax);
  const setRange = useAppStore((s) => s.setSurfaceRange);

  const [xRangeMin, setXRangeMin] = useState(0);
  const [xRangeMax, setXRangeMax] = useState(0);
  const [yRangeMin, setYRangeMin] = useState(0);
  const [yRangeMax, setYRangeMax] = useState(0);
  const [zRangeMin, setZRangeMin] = useState(0);
  const [zRangeMax, setZRangeMax] = useState(0);

  const { data: colorscales } = useQuery({
    queryKey: ["viz", "colorscales"],
    queryFn: getColorscales,
  });
  const { data: presets } = useQuery({
    queryKey: ["viz", "camera-presets"],
    queryFn: getCameraPresets,
  });

  // Cache-buster that bumps whenever the map pivot mutates (refits etc.).
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
  });
  const mapVersion = mapResults?.map_results_version ?? 0;

  useEffect(() => {
    if (!param && parameters.length > 0) setParam(parameters[0]);
  }, [parameters, param, setParam]);

  useEffect(() => {
    if (cameraPreset !== "Custom" && presets?.presets?.[cameraPreset]) {
      setEye(presets.presets[cameraPreset]);
    }
  }, [cameraPreset, presets, setEye]);

  // One request object for the on-screen figure AND the HTML export, so the
  // exported page always matches the screen.
  const request = useMemo<Surface3DPlotRequest | null>(
    () =>
      param
        ? {
            parameter: param,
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
            z_label: labels.zLabel,
            fonts,
            cmin: cmin ?? undefined,
            cmax: cmax ?? undefined,
            x_range: xRangeMin !== 0 || xRangeMax !== 0 ? [xRangeMin, xRangeMax] : undefined,
            y_range: yRangeMin !== 0 || yRangeMax !== 0 ? [yRangeMin, yRangeMax] : undefined,
            z_range: zRangeMin !== 0 || zRangeMax !== 0 ? [zRangeMin, zRangeMax] : undefined,
          }
        : null,
    [
      param, colorscale, cameraPreset, eye, contours, opacity, downsample, maxPoints, labels, fonts,
      cmin, cmax, xRangeMin, xRangeMax, yRangeMin, yRangeMax, zRangeMin, zRangeMax,
    ],
  );

  // Live graph div: the PNG/SVG export picks up a mouse-rotated camera from it.
  const graphDivRef = useRef<PlotlyGraphDivLike | null>(null);

  const { data: plot, isFetching, isPlaceholderData } = useQuery({
    queryKey: [
      "viz",
      "surface-plot",
      param,
      colorscale,
      cameraPreset,
      eye,
      contours,
      opacity,
      downsample,
      maxPoints,
      labels,
      fonts,
      cmin,
      cmax,
      xRangeMin, xRangeMax, yRangeMin, yRangeMax, zRangeMin, zRangeMax,
      mapVersion,
    ],
    queryFn: () => getSurfacePlot(request!),
    enabled: !!param,
    placeholderData: (prev) => prev,
  });

  return (
    <div className="grid gap-4 lg:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Parameter & appearance</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Select value={param ?? ""} onValueChange={setParam}>
              <SelectTrigger>
                <SelectValue placeholder="Select…" />
              </SelectTrigger>
              <SelectContent>
                {parameters.map((p) => (
                  <SelectItem key={p} value={p}>
                    {p}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <CustomParameterCalculator parameters={parameters} />
            <div>
              <Label className="text-xs">Colorscale</Label>
              <Select value={colorscale} onValueChange={setColorscale}>
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(colorscales?.surface ?? ["Viridis", "Plasma", "Inferno", "Turbo", "Blues", "Greys"]).map((c) => (
                    <SelectItem key={c} value={c}>
                      {c}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <SliderWithValue label="Opacity" value={opacity} onChange={setOpacity} min={0.7} max={1.0} step={0.05} precision={2} />
            <div className="flex items-center gap-2">
              <Checkbox checked={contours} onCheckedChange={(v) => setContours(v === true)} />
              <Label className="font-normal">Show contour lines</Label>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Camera</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Select value={cameraPreset} onValueChange={setCameraPreset}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {Object.keys(presets?.presets ?? {
                  "Publication (45°)": null,
                  Top: null,
                  Side: null,
                  Front: null,
                  Isometric: null,
                }).map((p) => (
                  <SelectItem key={p} value={p}>
                    {p}
                  </SelectItem>
                ))}
                <SelectItem value="Custom">Custom</SelectItem>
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

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Value range</CardTitle>
            <CardDescription>Colorbar cmin / cmax overrides.</CardDescription>
          </CardHeader>
          <CardContent className="grid grid-cols-2 gap-2">
            <div>
              <Label className="text-xs">cmin</Label>
              <NumberInput value={cmin ?? 0} onChange={(v) => setRange(v, cmax)} step={0.01} />
            </div>
            <div>
              <Label className="text-xs">cmax</Label>
              <NumberInput value={cmax ?? 0} onChange={(v) => setRange(cmin, v)} step={0.01} />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Labels & fonts</CardTitle>
            <CardDescription>LaTeX supported in titles and labels.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div>
              <Label className="text-xs">Title</Label>
              <Input value={labels.title} onChange={(e) => setLabels({ title: e.target.value })} />
            </div>
            <div>
              <Label className="text-xs">X label</Label>
              <Input value={labels.xLabel} onChange={(e) => setLabels({ xLabel: e.target.value })} />
            </div>
            <div>
              <Label className="text-xs">Y label</Label>
              <Input value={labels.yLabel} onChange={(e) => setLabels({ yLabel: e.target.value })} />
            </div>
            <div>
              <Label className="text-xs">Z label</Label>
              <Input value={labels.zLabel} onChange={(e) => setLabels({ zLabel: e.target.value })} />
            </div>
            <div className="grid grid-cols-2 gap-3 pt-2">
              <SliderWithValue label="Title" value={fonts.title} onChange={(title) => setFonts({ title })} min={8} max={48} />
              <SliderWithValue label="Axes" value={fonts.axes} onChange={(axes) => setFonts({ axes })} min={8} max={32} />
              <SliderWithValue label="Ticks" value={fonts.ticks} onChange={(ticks) => setFonts({ ticks })} min={6} max={24} />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Axis ranges</CardTitle>
            <CardDescription>Leave at 0 to auto-range.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="grid grid-cols-2 gap-2">
              <div>
                <Label className="text-xs">X min</Label>
                <NumberInput value={xRangeMin} onChange={setXRangeMin} step={0.1} precision={1} />
              </div>
              <div>
                <Label className="text-xs">X max</Label>
                <NumberInput value={xRangeMax} onChange={setXRangeMax} step={0.1} precision={1} />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <Label className="text-xs">Y min</Label>
                <NumberInput value={yRangeMin} onChange={setYRangeMin} step={0.1} precision={1} />
              </div>
              <div>
                <Label className="text-xs">Y max</Label>
                <NumberInput value={yRangeMax} onChange={setYRangeMax} step={0.1} precision={1} />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <Label className="text-xs">Z min</Label>
                <NumberInput value={zRangeMin} onChange={setZRangeMin} step={0.1} precision={1} />
              </div>
              <div>
                <Label className="text-xs">Z max</Label>
                <NumberInput value={zRangeMax} onChange={setZRangeMax} step={0.1} precision={1} />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Performance</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex items-center gap-2">
              <Checkbox checked={downsample} onCheckedChange={(v) => setDownsample(v === true)} />
              <Label className="font-normal">Downsample large maps</Label>
            </div>
            {downsample && (
              <SliderWithValue
                label="Max points"
                value={maxPoints}
                onChange={setMaxPoints}
                min={1000}
                max={50000}
                step={1000}
              />
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardContent className="p-4">
          {/* Remount on version bump so a refit/revert/custom-parameter
              always redraws the surface, same approach as HeatmapPanel. */}
          <PlotlyChart
            key={`surface-${mapVersion}-${param ?? ""}`}
            figure={plot}
            height={720}
            loading={isFetching}
            graphDivRef={graphDivRef}
          />
          <div className="mt-3 flex flex-wrap items-center gap-3 border-t pt-3">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Image className="h-3.5 w-3.5" /> Save this view
            </span>
            <FigureExportButtons
              className="min-w-[260px] flex-1"
              figure={plot}
              basename={`nitida_surface_${param ?? "map"}`}
              options={EXPORT_PRESETS.surface}
              graphDivRef={graphDivRef}
              disabled={!request || isPlaceholderData}
              exportHtml={request ? () => exportFigure("surface", "html", { ...request }) : undefined}
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
