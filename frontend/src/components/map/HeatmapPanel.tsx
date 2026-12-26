import { useQuery } from "@tanstack/react-query";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Fold } from "@/components/common/Fold";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { CustomParameterCalculator } from "@/components/map/CustomParameterCalculator";
import { HideNoise } from "@/components/map/HideNoise";
import { ParameterSelect } from "@/components/map/ParameterSelect";
import { RangeFields } from "@/components/map/RangeFields";
import { useHeatmapFigure } from "@/components/map/useHeatmapFigure";
import { getColorscales } from "@/api/visualization";
import { useAppStore } from "@/store/appStore";

const COLORSCALES = ["Viridis", "Plasma", "Inferno", "Turbo", "RdYlGn", "Spectral", "Blues", "Reds", "Jet"];
const INTERPOLATIONS = ["None", "Smooth (Bicubic)", "Smooth (Gaussian)"] as const;

export function HeatmapPanel({ onPixelClick }: {
  /** Also for a pixel without a value. */
  onPixelClick: (point: { x: number; y: number }) => void;
}) {
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const labels = useAppStore((s) => s.heatmapLabels);
  const fonts = useAppStore((s) => s.heatmapFonts);
  const interpolation = useAppStore((s) => s.heatmapInterpolation);
  const min = useAppStore((s) => s.heatmapMin);
  const max = useAppStore((s) => s.heatmapMax);
  const showValues = useAppStore((s) => s.heatmapShowValues);
  const freeZoom = useAppStore((s) => s.heatmapFreeZoom);
  const {
    setHeatmapColorscale, setHeatmapLabels: setLabels, setHeatmapFonts: setFonts,
    setHeatmapInterpolation, setHeatmapRange, setHeatmapAdvanced: setAdvanced,
  } = useAppStore.getState();

  const { data: colorscales } = useQuery({ queryKey: ["viz", "colorscales"], queryFn: getColorscales });
  const { figure, automatic, outliers, isFetching, parameter, chooseParameter } = useHeatmapFigure();

  return (
    <div className="grid gap-4 lg:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Parameter</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <ParameterSelect value={parameter} onChange={chooseParameter} />
            <CustomParameterCalculator onCalculated={chooseParameter} />
            <div>
              <Label className="text-xs">Colour scale</Label>
              <Select value={colorscale} onValueChange={setHeatmapColorscale}>
                <SelectTrigger aria-label="Colour scale">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(colorscales?.heatmap ?? COLORSCALES).map((c) => (
                    <SelectItem key={c} value={c}>{c}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <RangeFields labels={["Min value", "Max value"]} value={[min, max]} auto={automatic} outliers={outliers}
              onChange={([low, high]) => setHeatmapRange(low, high)} />
            <HideNoise />
            <div>
              <Label className="text-xs">Interpolation</Label>
              <Select value={interpolation} onValueChange={(v) => setHeatmapInterpolation(v as typeof interpolation)}>
                <SelectTrigger aria-label="Interpolation">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {INTERPOLATIONS.map((i) => <SelectItem key={i} value={i}>{i}</SelectItem>)}
                </SelectContent>
              </Select>
            </div>
          </CardContent>
        </Card>

        <Fold title="Labels and fonts">
          <p className="text-xs text-muted-foreground">LaTeX supported: _{"{sub}"}, ^{"{sup}"}, \alpha …</p>
          <TextField label="Title" value={labels.title} onChange={(title) => setLabels({ title })} />
          <TextField label="X label" value={labels.xLabel} onChange={(xLabel) => setLabels({ xLabel })} />
          <TextField label="Y label" value={labels.yLabel} onChange={(yLabel) => setLabels({ yLabel })} />
          <TextField label="Colour bar label" value={labels.colorbarLabel}
            onChange={(colorbarLabel) => setLabels({ colorbarLabel })} />
          <div className="grid grid-cols-2 gap-3 pt-2">
            <SliderWithValue label="Title" value={fonts.title} onChange={(title) => setFonts({ title })} min={8} max={48} />
            <SliderWithValue label="Axes" value={fonts.axes} onChange={(axes) => setFonts({ axes })} min={8} max={32} />
            <SliderWithValue label="Ticks" value={fonts.ticks} onChange={(ticks) => setFonts({ ticks })} min={6} max={24} />
            <SliderWithValue label="Colour bar" value={fonts.colorbar} onChange={(colorbar) => setFonts({ colorbar })} min={8} max={24} />
          </div>
        </Fold>

        <Fold title="Advanced">
          <CheckboxRow label="Show the values under the mouse" checked={showValues} onChange={(v) => setAdvanced({ showValues: v })} />
          <CheckboxRow label="Fill the space (x and y with different scales)" checked={freeZoom} onChange={(v) => setAdvanced({ freeZoom: v })} />
        </Fold>
      </div>

      {/* In view while the options are changed, however far down they are. */}
      <Card className="max-lg:order-first lg:sticky lg:top-[72px] lg:self-start">
        <CardContent className="p-4">
          <PlotlyChart
            figure={figure}
            height="clamp(420px, calc(100vh - 160px), 700px)"
            loading={isFetching}
            // The chart also reports clicks on the colour bar and around the map.
            onPointClick={({ x, y, traceName }) => traceName && onPixelClick({ x, y })}
          />
          <p className="mt-2 text-xs text-muted-foreground">
            Click a pixel to see its spectrum and to fit it by hand. Empty cells have no fit, or were not measured.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}

function TextField({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <div>
      <Label className="text-xs">{label}</Label>
      <Input aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} />
    </div>
  );
}

function CheckboxRow({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-2">
      <Checkbox checked={checked} onCheckedChange={(v) => onChange(v === true)} />
      {label}
    </label>
  );
}
