import { useEffect, useMemo, useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import { Target } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { RoiPickerDialog } from "@/components/map/RoiPickerDialog";
import { getMapResults } from "@/api/map";
import { getProfileCutPlot } from "@/api/visualization";
import { useAppStore } from "@/store/appStore";
import type { PlotlyJSON, ProfileCutMode } from "@/types/api";

export function ProfileCutTool({ parameters }: { parameters: string[] }) {
  const [parameter, setParameter] = useState<string>(parameters[0] ?? "");
  const [mode, setMode] = useState<ProfileCutMode>("vertical");
  const [xCoord, setXCoord] = useState<number>(0);
  const [yCoord, setYCoord] = useState<number>(0);
  const [plot, setPlot] = useState<PlotlyJSON | null>(null);
  const [xMin, setXMin] = useState("");
  const [xMax, setXMax] = useState("");
  const [yMin, setYMin] = useState("");
  const [yMax, setYMax] = useState("");

  // Region-of-interest + value thresholds (only applied for mean_x / mean_y).
  // Empty string = "no constraint", so users don't have to type to keep the
  // old full-map behaviour.
  const [roiEnabled, setRoiEnabled] = useState(false);
  const [roiXMin, setRoiXMin] = useState("");
  const [roiXMax, setRoiXMax] = useState("");
  const [roiYMin, setRoiYMin] = useState("");
  const [roiYMax, setRoiYMax] = useState("");
  const [valueMin, setValueMin] = useState("");
  const [valueMax, setValueMax] = useState("");
  const [pickerOpen, setPickerOpen] = useState(false);

  const heatmapColorscale = useAppStore((s) => s.heatmapColorscale);

  const { data: results } = useQuery({ queryKey: ["map", "results"], queryFn: getMapResults });

  // Initialize coords to the centre of the available range so the default
  // vertical/horizontal cut lands inside the map rather than at (0, 0).
  useEffect(() => {
    if (!results) return;
    const xs = results.x_values;
    const ys = results.y_values;
    if (xs?.length) {
      const mid = (Math.min(...xs) + Math.max(...xs)) / 2;
      setXCoord((v) => (v === 0 ? Number(mid.toFixed(1)) : v));
    }
    if (ys?.length) {
      const mid = (Math.min(...ys) + Math.max(...ys)) / 2;
      setYCoord((v) => (v === 0 ? Number(mid.toFixed(1)) : v));
    }
    // Only run once, when results first arrive.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results?.num_points]);

  const needsXCoord = mode === "vertical";
  const needsYCoord = mode === "horizontal";

  // Parse ROI string inputs into numeric tuples (undefined = no constraint).
  // Only applied for the mean_* modes — vertical/horizontal cuts are unaffected
  // so the ROI UI stays disabled in those cases.
  const parseRange = (lo: string, hi: string): [number, number] | undefined => {
    if (lo === "" && hi === "") return undefined;
    const n1 = parseFloat(lo);
    const n2 = parseFloat(hi);
    if (Number.isNaN(n1) || Number.isNaN(n2)) return undefined;
    return [n1, n2];
  };
  const parseNum = (s: string): number | undefined => {
    if (s === "") return undefined;
    const n = parseFloat(s);
    return Number.isNaN(n) ? undefined : n;
  };

  const isMeanMode = mode === "mean_x" || mode === "mean_y";

  const generateMut = useMutation({
    mutationFn: async () => {
      if (!results || !parameter) return null;
      const coord = mode === "vertical" ? xCoord : mode === "horizontal" ? yCoord : undefined;

      const useRoi = roiEnabled && isMeanMode;
      return getProfileCutPlot({
        parameter,
        mode,
        coord,
        num_samples: 200,
        x_range: useRoi ? parseRange(roiXMin, roiXMax) : undefined,
        y_range: useRoi ? parseRange(roiYMin, roiYMax) : undefined,
        value_min: useRoi ? parseNum(valueMin) : undefined,
        value_max: useRoi ? parseNum(valueMax) : undefined,
      });
    },
    onSuccess: (r) => r && setPlot(r),
  });

  // Apply user-specified axis ranges client-side (instant, no refetch).
  const rangedPlot = useMemo(() => {
    if (!plot) return null;
    const fig = structuredClone(plot) as any;
    const xRange: [number, number] | undefined =
      xMin !== "" && xMax !== "" ? [parseFloat(xMin), parseFloat(xMax)] : undefined;
    const yRange: [number, number] | undefined =
      yMin !== "" && yMax !== "" ? [parseFloat(yMin), parseFloat(yMax)] : undefined;
    if (xRange && !Number.isNaN(xRange[0]) && !Number.isNaN(xRange[1])) {
      fig.layout = { ...(fig.layout ?? {}), xaxis: { ...(fig.layout?.xaxis ?? {}), range: xRange } };
    }
    if (yRange && !Number.isNaN(yRange[0]) && !Number.isNaN(yRange[1])) {
      fig.layout = { ...(fig.layout ?? {}), yaxis: { ...(fig.layout?.yaxis ?? {}), range: yRange } };
    }
    return fig as PlotlyJSON;
  }, [plot, xMin, xMax, yMin, yMax]);

  const modeDescription: Record<ProfileCutMode, string> = {
    vertical: "Slice along Y at a fixed X — x-axis of the plot shows Y (μm).",
    horizontal: "Slice along X at a fixed Y — x-axis of the plot shows X (μm).",
    mean_x: "For each Y, average over all X — x-axis of the plot shows Y (μm).",
    mean_y: "For each X, average over all Y — x-axis of the plot shows X (μm).",
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Profile cut</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-3 md:grid-cols-[1fr_auto_auto_auto] md:items-end">
          <div>
            <Label className="text-xs">Parameter</Label>
            <Select value={parameter} onValueChange={setParameter}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {parameters.map((p) => (
                  <SelectItem key={p} value={p}>
                    {p}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          {needsXCoord && (
            <div>
              <Label className="text-xs">X coordinate (μm)</Label>
              <NumberInput value={xCoord} onChange={setXCoord} step={1} precision={1} />
            </div>
          )}
          {needsYCoord && (
            <div>
              <Label className="text-xs">Y coordinate (μm)</Label>
              <NumberInput value={yCoord} onChange={setYCoord} step={1} precision={1} />
            </div>
          )}
          <Button
            onClick={() => generateMut.mutate()}
            disabled={generateMut.isPending}
            className="md:col-start-4"
          >
            Generate
          </Button>
        </div>

        <div>
          <Label className="text-xs">Mode</Label>
          <RadioGroup
            value={mode}
            onValueChange={(v) => setMode(v as ProfileCutMode)}
            className="mt-1 grid gap-2 sm:grid-cols-2 lg:grid-cols-4"
          >
            <ModeRadio id="pc-v" value="vertical" label="Vertical cut (fixed X)" current={mode} />
            <ModeRadio id="pc-h" value="horizontal" label="Horizontal cut (fixed Y)" current={mode} />
            <ModeRadio id="pc-mx" value="mean_x" label="Mean profile along Y" current={mode} />
            <ModeRadio id="pc-my" value="mean_y" label="Mean profile along X" current={mode} />
          </RadioGroup>
          <p className="mt-1 text-xs text-muted-foreground">{modeDescription[mode]}</p>
        </div>

        {/* Region of interest + value thresholds — only meaningful for mean_*
            modes. Lets the user exclude noisy borders or outlier hot-spots
            from the average without touching the underlying map data. */}
        {isMeanMode && (
          <div
            style={{
              border: "1px solid var(--line)",
              borderRadius: "var(--radius-sm)",
              background: roiEnabled ? "color-mix(in oklch, var(--accent) 4%, var(--panel-bg))" : "var(--panel-bg)",
              padding: 12,
            }}
          >
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={roiEnabled}
                onChange={(e) => setRoiEnabled(e.target.checked)}
                style={{ accentColor: "var(--accent)" }}
              />
              <span style={{ fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>
                Restrict average to region / value range
              </span>
              <span className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginLeft: "auto", letterSpacing: "0.04em" }}>
                Excludes pixels outside the bounds from the mean
              </span>
            </label>

            {roiEnabled && (
              <div className="space-y-3 mt-3">
                {/* Spatial region — picked from the map by clicking two pixels */}
                <div
                  className="flex items-center gap-3 flex-wrap"
                  style={{
                    padding: "10px 12px",
                    borderRadius: "var(--radius-sm)",
                    border: "1px solid var(--line)",
                    background: "var(--bg-sunken)",
                  }}
                >
                  <div className="flex-1 min-w-0">
                    <div className="mono" style={{ fontSize: 10, letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--ink-muted)" }}>
                      Spatial region
                    </div>
                    {roiXMin !== "" && roiXMax !== "" && roiYMin !== "" && roiYMax !== "" ? (
                      <div className="num" style={{ fontSize: 12, color: "var(--ink)", marginTop: 2 }}>
                        X {roiXMin} → {roiXMax} μm · Y {roiYMin} → {roiYMax} μm
                      </div>
                    ) : (
                      <div className="mono" style={{ fontSize: 11, color: "var(--ink-dim)", marginTop: 2 }}>
                        whole map — pick a rectangle to restrict
                      </div>
                    )}
                  </div>
                  <Button type="button" size="sm" variant="outline" onClick={() => setPickerOpen(true)} disabled={!parameter}>
                    <Target className="mr-1.5 h-3.5 w-3.5" />
                    {roiXMin !== "" ? "Change region" : "Pick on map"}
                  </Button>
                  {roiXMin !== "" && (
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        setRoiXMin(""); setRoiXMax("");
                        setRoiYMin(""); setRoiYMax("");
                      }}
                    >
                      Clear
                    </Button>
                  )}
                </div>

                {/* Value thresholds — stay manual, mainly used to drop hot-spots */}
                <div>
                  <div className="mono mb-2" style={{ fontSize: 10, letterSpacing: "0.08em", textTransform: "uppercase", color: "var(--ink-muted)" }}>
                    Exclusion by value
                  </div>
                  <div className="grid gap-2" style={{ gridTemplateColumns: "1fr 1fr auto" }}>
                    <div>
                      <Label className="text-[11px]">Min value</Label>
                      <Input value={valueMin} onChange={(e) => setValueMin(e.target.value)} placeholder="auto" className="h-7 text-xs" />
                    </div>
                    <div>
                      <Label className="text-[11px]">Max value</Label>
                      <Input value={valueMax} onChange={(e) => setValueMax(e.target.value)} placeholder="auto" className="h-7 text-xs" />
                    </div>
                    <div className="flex items-end">
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        onClick={() => { setValueMin(""); setValueMax(""); }}
                        disabled={valueMin === "" && valueMax === ""}
                      >
                        Clear
                      </Button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        <RoiPickerDialog
          open={pickerOpen}
          onOpenChange={setPickerOpen}
          parameter={parameter}
          colorscale={heatmapColorscale}
          onConfirm={({ xMin, xMax, yMin, yMax }) => {
            setRoiXMin(xMin.toFixed(1));
            setRoiXMax(xMax.toFixed(1));
            setRoiYMin(yMin.toFixed(1));
            setRoiYMax(yMax.toFixed(1));
          }}
        />

        {/* Axis range overrides — applied client-side so no refetch needed */}
        <div className="grid gap-2 grid-cols-4 text-xs">
          <div>
            <Label className="text-[11px]">X min</Label>
            <Input value={xMin} onChange={(e) => setXMin(e.target.value)} placeholder="auto" className="h-7 text-xs" />
          </div>
          <div>
            <Label className="text-[11px]">X max</Label>
            <Input value={xMax} onChange={(e) => setXMax(e.target.value)} placeholder="auto" className="h-7 text-xs" />
          </div>
          <div>
            <Label className="text-[11px]">Y min</Label>
            <Input value={yMin} onChange={(e) => setYMin(e.target.value)} placeholder="auto" className="h-7 text-xs" />
          </div>
          <div>
            <Label className="text-[11px]">Y max</Label>
            <Input value={yMax} onChange={(e) => setYMax(e.target.value)} placeholder="auto" className="h-7 text-xs" />
          </div>
        </div>

        <PlotlyChart figure={rangedPlot} height={420} />
      </CardContent>
    </Card>
  );
}

function ModeRadio({
  id,
  value,
  label,
  current,
}: {
  id: string;
  value: ProfileCutMode;
  label: string;
  current: ProfileCutMode;
}) {
  return (
    <label
      htmlFor={id}
      className={
        "flex cursor-pointer items-center gap-2 rounded-md border px-2.5 py-1.5 text-sm transition-colors " +
        (current === value ? "border-primary bg-primary/5" : "border-input hover:bg-accent")
      }
    >
      <RadioGroupItem value={value} id={id} />
      <span className="font-normal">{label}</span>
    </label>
  );
}
