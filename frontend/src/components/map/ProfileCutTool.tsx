import { useEffect, useMemo, useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { getMapResults } from "@/api/map";
import { getProfileCutPlot } from "@/api/visualization";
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

  const generateMut = useMutation({
    mutationFn: async () => {
      if (!results || !parameter) return null;
      const coord = mode === "vertical" ? xCoord : mode === "horizontal" ? yCoord : undefined;
      return getProfileCutPlot({
        parameter,
        mode,
        coord,
        num_samples: 200,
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
