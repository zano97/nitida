import { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";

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
import { getHeatmapPlot, getColorscales } from "@/api/visualization";
import { CustomParameterCalculator } from "@/components/map/CustomParameterCalculator";

export function HeatmapPanel({
  parameters,
  onPointClick,
}: {
  parameters: string[];
  onPointClick?: (point: { x: number; y: number }) => void;
}) {
  const param = useAppStore((s) => s.heatmapParameter);
  const setParam = useAppStore((s) => s.setHeatmapParameter);
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const setColorscale = useAppStore((s) => s.setHeatmapColorscale);
  const labels = useAppStore((s) => s.heatmapLabels);
  const setLabels = useAppStore((s) => s.setHeatmapLabels);
  const fonts = useAppStore((s) => s.heatmapFonts);
  const setFonts = useAppStore((s) => s.setHeatmapFonts);
  const interpolation = useAppStore((s) => s.heatmapInterpolation);
  const setInterpolation = useAppStore((s) => s.setHeatmapInterpolation);
  const min = useAppStore((s) => s.heatmapMin);
  const max = useAppStore((s) => s.heatmapMax);
  const setRange = useAppStore((s) => s.setHeatmapRange);
  const showGrid = useAppStore((s) => s.heatmapShowGrid);
  const showValues = useAppStore((s) => s.heatmapShowValues);
  const highRes = useAppStore((s) => s.heatmapHighRes);
  const freeZoom = useAppStore((s) => s.heatmapFreeZoom);
  const setAdvanced = useAppStore((s) => s.setHeatmapAdvanced);

  const { data: colorscales } = useQuery({
    queryKey: ["viz", "colorscales"],
    queryFn: getColorscales,
  });

  // Track the map-pivot version — bumps on every refit / custom parameter /
  // revert. Keying the plot query on it guarantees a fresh fetch after any
  // mutation, even if plain invalidation happens to be a no-op.
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
  });
  const mapVersion = mapResults?.map_results_version ?? 0;

  useEffect(() => {
    if (!param && parameters.length > 0) setParam(parameters[0]);
  }, [parameters, param, setParam]);

  const { data: plot, isFetching } = useQuery({
    queryKey: [
      "viz",
      "heatmap-plot",
      param,
      colorscale,
      min,
      max,
      labels,
      fonts,
      interpolation,
      showGrid,
      showValues,
      highRes,
      freeZoom,
      mapVersion,
    ],
    queryFn: () =>
      getHeatmapPlot({
        parameter: param!,
        colorscale,
        min_val: min ?? undefined,
        max_val: max ?? undefined,
        interpolation,
        title: labels.title,
        x_label: labels.xLabel,
        y_label: labels.yLabel,
        colorbar_label: labels.colorbarLabel,
        fonts,
        show_grid: showGrid,
        show_values: showValues,
        high_res: highRes,
        free_zoom: freeZoom,
      }),
    enabled: !!param,
    placeholderData: (prev) => prev,
  });

  return (
    <div className="grid gap-4 lg:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Parameter</CardTitle>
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
                  {(colorscales?.heatmap ?? [
                    "Viridis",
                    "Plasma",
                    "Inferno",
                    "Turbo",
                    "RdYlGn",
                    "Spectral",
                    "Blues",
                    "Reds",
                    "Jet",
                  ]).map((c) => (
                    <SelectItem key={c} value={c}>
                      {c}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <Label className="text-xs">Min value</Label>
                <NumberInput
                  value={min ?? 0}
                  onChange={(v) => setRange(v, max ?? 0)}
                  step={0.01}
                />
              </div>
              <div>
                <Label className="text-xs">Max value</Label>
                <NumberInput
                  value={max ?? 0}
                  onChange={(v) => setRange(min ?? 0, v)}
                  step={0.01}
                />
              </div>
            </div>
            <div>
              <Label className="text-xs">Interpolation</Label>
              <Select
                value={interpolation}
                onValueChange={(v) => setInterpolation(v as any)}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="None">None</SelectItem>
                  <SelectItem value="Smooth (Bicubic)">Smooth (Bicubic)</SelectItem>
                  <SelectItem value="Smooth (Gaussian)">Smooth (Gaussian)</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Labels & fonts</CardTitle>
            <CardDescription>LaTeX supported: _{"{sub}"}, ^{"{sup}"}, \alpha …</CardDescription>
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
              <Label className="text-xs">Colorbar label</Label>
              <Input
                value={labels.colorbarLabel}
                onChange={(e) => setLabels({ colorbarLabel: e.target.value })}
              />
            </div>
            <div className="grid grid-cols-2 gap-3 pt-2">
              <SliderWithValue label="Title" value={fonts.title} onChange={(title) => setFonts({ title })} min={8} max={48} />
              <SliderWithValue label="Axes" value={fonts.axes} onChange={(axes) => setFonts({ axes })} min={8} max={32} />
              <SliderWithValue label="Ticks" value={fonts.ticks} onChange={(ticks) => setFonts({ ticks })} min={6} max={24} />
              <SliderWithValue label="Colorbar" value={fonts.colorbar} onChange={(colorbar) => setFonts({ colorbar })} min={8} max={24} />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Advanced</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-sm">
            <CheckboxRow label="Show grid overlay" checked={showGrid} onChange={(v) => setAdvanced({ showGrid: v })} />
            <CheckboxRow label="Show hover values" checked={showValues} onChange={(v) => setAdvanced({ showValues: v })} />
            <CheckboxRow label="High-res export mode" checked={highRes} onChange={(v) => setAdvanced({ highRes: v })} />
            <CheckboxRow label="Free zoom (aspect auto)" checked={freeZoom} onChange={(v) => setAdvanced({ freeZoom: v })} />
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardContent className="p-4">
          {/* `key` forces PlotlyChart to remount whenever mapVersion bumps
              (refit/revert/custom-parameter). Belt-and-suspenders on top of
              `datarevision` inside PlotlyChart — react-plotly.js has
              historically been unreliable at detecting z-matrix mutations
              when shape is unchanged. Remount always redraws. */}
          <PlotlyChart
            key={`heatmap-${mapVersion}-${param ?? ""}`}
            figure={plot}
            height={700}
            loading={isFetching}
            onPointClick={onPointClick}
          />
        </CardContent>
      </Card>
    </div>
  );
}

function CheckboxRow({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="flex items-center gap-2">
      <Checkbox checked={checked} onCheckedChange={(v) => onChange(v === true)} />
      <Label className="font-normal">{label}</Label>
    </div>
  );
}
