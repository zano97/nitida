import { useMemo, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Target } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Slider } from "@/components/ui/slider";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { HideNoise } from "@/components/map/HideNoise";
import { plain } from "@/components/map/modelText";
import { ParameterSelect } from "@/components/map/ParameterSelect";
import { figureLabel } from "@/components/map/parameterNames";
import { RangeFields } from "@/components/map/RangeFields";
import { AUTOMATIC, isInvalid, type Range } from "@/components/map/ranges";
import { RoiPickerDialog, type Region } from "@/components/map/RoiPickerDialog";
import { useMapResults, useShownParameter } from "@/components/map/useMapResults";
import { getProfileCutPlot } from "@/api/visualization";
import { useAppStore } from "@/store/appStore";
import type { ProfileCutMode, ProfileCutPlotRequest } from "@/types/api";

const MODES: { value: ProfileCutMode; label: string; description: string }[] = [
  { value: "vertical", label: "Vertical cut (fixed X)", description: "The values along Y at one X." },
  { value: "horizontal", label: "Horizontal cut (fixed Y)", description: "The values along X at one Y." },
  { value: "mean_x", label: "Mean profile along Y", description: "For each Y, the mean of all the pixels along X." },
  { value: "mean_y", label: "Mean profile along X", description: "For each X, the mean of all the pixels along Y." },
];

const middle = (values: number[]) => values[Math.floor(values.length / 2)] ?? 0;
const between = ([low, high]: [number, number]) => `${plain(low, 3)} to ${plain(high, 3)}`;
/** What to apply of two typed ends; nothing while the lower one is not below the other. */
const usable = (range: Range): Range => (isInvalid(range) ? AUTOMATIC : range);

export function ProfileCutTool() {
  const { results, peakNames, version } = useMapResults();
  const colorscale = useAppStore((s) => s.heatmapColorscale);
  const hideNoise = useAppStore((s) => s.hideNoise);
  const [mode, setMode] = useState<ProfileCutMode>("vertical");
  // The cut goes through the middle pixel until the user types another position.
  const [typedX, setTypedX] = useState<number | null>(null);
  const [typedY, setTypedY] = useState<number | null>(null);
  const { x_values: xs = [], y_values: ys = [] } = results ?? {};
  const x = typedX ?? middle(xs);
  const y = typedY ?? middle(ys);

  // Which pixels the means are made of.
  const [restricted, setRestricted] = useState(false);
  const [region, setRegion] = useState<Region | null>(null);
  const [values, setValues] = useState<Range>(AUTOMATIC);
  const [picking, setPicking] = useState(false);

  const [xAxis, setXAxis] = useState<Range>(AUTOMATIC);
  const [yAxis, setYAxis] = useState<Range>(AUTOMATIC);

  const [parameter, chooseParameter] = useShownParameter(() => {
    // Values typed for a position mean nothing for a height.
    setValues(AUTOMATIC);
    setYAxis(AUTOMATIC);
  });

  const isMean = mode === "mean_x" || mode === "mean_y";
  const [lowest, highest] = usable(values);
  const name = parameter ? figureLabel(parameter, peakNames) : undefined;
  const request: ProfileCutPlotRequest | null = parameter ? {
    parameter,
    hide_noise: hideNoise,
    mode,
    ...(mode === "vertical" ? { coord: x } : mode === "horizontal" ? { coord: y } : {}),
    y_label: name,
    ...(isMean && restricted && {
      x_range: region?.x, y_range: region?.y, value_min: lowest ?? undefined, value_max: highest ?? undefined,
    }),
  } : null;
  const { data: plot, isFetching } = useQuery({
    queryKey: ["viz", "profile-cut", request, version],
    queryFn: () => getProfileCutPlot(request!),
    enabled: !!request,
    placeholderData: keepPreviousData,
  });

  const figure = useMemo(() => plot && {
    ...plot,
    layout: {
      ...plot.layout,
      // An end left empty (null) stays automatic.
      xaxis: { ...(plot.layout.xaxis as object), range: usable(xAxis) },
      yaxis: { ...(plot.layout.yaxis as object), range: usable(yAxis) },
    },
  }, [plot, xAxis, yAxis]);

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Profile cut</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-3 md:grid-cols-2">
          <div>
            <Label className="text-xs">Parameter</Label>
            <ParameterSelect value={parameter} onChange={chooseParameter} />
          </div>
          {mode === "vertical" && <LineOfPixels label="X position (μm)" positions={xs} value={x} onChange={setTypedX} />}
          {mode === "horizontal" && <LineOfPixels label="Y position (μm)" positions={ys} value={y} onChange={setTypedY} />}
        </div>

        <div>
          <RadioGroup value={mode} onValueChange={(v) => setMode(v as ProfileCutMode)}
            className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {MODES.map(({ value, label }) => (
              <label key={value}
                className={"flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1.5 text-sm transition-colors "
                  + (mode === value ? "border-primary bg-primary/5" : "border-input hover:bg-accent")}>
                <RadioGroupItem value={value} />
                {label}
              </label>
            ))}
          </RadioGroup>
          <p className="mt-1 text-xs text-muted-foreground">{MODES.find((m) => m.value === mode)?.description}</p>
        </div>

        <HideNoise />
        {isMean && (
          <div className="space-y-3 rounded-md border p-3">
            <label className="flex cursor-pointer items-center gap-2 text-sm">
              <Checkbox checked={restricted} onCheckedChange={(v) => setRestricted(v === true)} />
              Use only some of the pixels
            </label>
            {restricted && (
              <>
                <div className="flex flex-wrap items-center gap-3 text-sm">
                  <span className="flex-1">
                    {region ? `Area: x ${between(region.x)} μm, y ${between(region.y)} μm` : "Area: the whole map"}
                  </span>
                  <Button size="sm" variant="outline" onClick={() => setPicking(true)}>
                    <Target className="h-3.5 w-3.5" /> {region ? "Change the area" : "Choose on the map"}
                  </Button>
                  {region && <Button size="sm" variant="ghost" onClick={() => setRegion(null)}>Whole map</Button>}
                </div>
                <RangeFields labels={["Lowest value used", "Highest value used"]} value={values} empty="no limit"
                  onChange={setValues} />
              </>
            )}
          </div>
        )}
        {picking && parameter && (
          <RoiPickerDialog parameter={parameter} colorscale={colorscale}
            onClose={() => setPicking(false)} onConfirm={setRegion} />
        )}

        <PlotlyChart figure={figure} height={420} loading={isFetching} />

        <div className="grid gap-2 sm:grid-cols-2">
          <RangeFields labels={["Horizontal axis from", "Horizontal axis to"]} value={xAxis} onChange={setXAxis} />
          <RangeFields labels={["Vertical axis from", "Vertical axis to"]} value={yAxis} onChange={setYAxis} />
        </div>
      </CardContent>
    </Card>
  );
}

/** Typed, or moved over the map pixel by pixel. */
function LineOfPixels({ label, positions, value, onChange }: {
  label: string; positions: number[]; value: number; onChange: (position: number) => void;
}) {
  const nearest = (at: number) =>
    positions.reduce((best, p, i) => (Math.abs(p - at) < Math.abs(positions[best] - at) ? i : best), 0);
  return (
    <div>
      <Label className="text-xs" htmlFor="cut-at">{label}</Label>
      <div className="flex items-center gap-4">
        <NumberInput id="cut-at" className="w-28 shrink-0" value={Number(plain(value, 3))}
          onChange={(at) => onChange(positions[nearest(at)])} />
        <Slider aria-label={label} min={0} max={positions.length - 1} value={[nearest(value)]}
          onValueChange={([i]) => onChange(positions[i])} />
      </div>
    </div>
  );
}
