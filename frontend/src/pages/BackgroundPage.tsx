import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Plus, Trash2, Eraser, CheckCircle, RefreshCw, Loader2, MousePointer2, SlidersHorizontal, X } from "lucide-react";

import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { useTwoClickRegionDraw } from "@/components/charts/useTwoClickRegionDraw";
import { EmptyState } from "@/components/common/EmptyState";
import { plain } from "@/components/map/modelText";

import { refreshProcessed } from "@/lib/datasetQueries";
import { useAppStore } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { applyBackground, previewBackground, type BackgroundRequest, type BackgroundResponse } from "@/api/background";
import type { BackgroundMethod, BackgroundParams, PlotlyJSON } from "@/types/api";

/** Iterations and window size mean something else to each of the methods that share them. */
type Shared = Pick<BackgroundParams, "iterations" | "window_size">;
const shared = ({ iterations, window_size }: Shared): Shared => ({ iterations, window_size });

interface Method {
  name: string;
  hint: string;
  /** Its parameters. */
  uses?: (keyof BackgroundParams)[];
  /** Which way to move them. */
  help?: string;
  /** Where the shared ones begin. With the 10 iterations of arPLS, SNIP takes part of every peak away;
   *  with 100 it leaves the humps of the background. */
  start?: Partial<Shared>;
}

const METHODS: Record<BackgroundMethod, Method> = {
  None: { name: "None", hint: "no subtraction" },
  polynomial: {
    name: "Polynomial", hint: "smooth baselines", uses: ["degree"],
    help: "A higher degree follows the background more closely, and in the end the peaks too.",
  },
  arPLS: {
    name: "arPLS", hint: "fluorescence", uses: ["lambda_val", "ratio", "iterations"], start: { iterations: 10 },
    help: "Raise lambda if wide peaks lose height, lower it if the background misses a bend.",
  },
  rolling_ball: {
    name: "Rolling Ball", hint: "broad curves", uses: ["window_size", "iterations"], start: { window_size: 50, iterations: 3 },
    help: "The window must be wider than the widest peak.",
  },
  rubberband: {
    name: "Rubberband", hint: "convex hull", uses: ["num_points"],
    help: "It cannot follow a background that is higher in the middle than at its ends.",
  },
  SNIP: {
    name: "SNIP", hint: "narrow peaks", uses: ["iterations", "smoothing", "window_size"], start: { iterations: 30, window_size: 5 },
    help: "More iterations if wide peaks lose height, fewer if a hump of the background is left.",
  },
};

/** What a request does to the spectra: the parameters of the other methods do nothing. */
const effect = ({ params, excluded_regions, cosmic_ray_removal }: BackgroundRequest) => {
  const { uses } = METHODS[params.method];
  const values = uses && [params.method, params.non_negative, excluded_regions, uses.map((name) => params[name])];
  return JSON.stringify([cosmic_ray_removal, values]);
};

export function BackgroundPage() {
  const qc = useQueryClient();
  const params = useAppStore((s) => s.backgroundParams);
  const excluded = useAppStore((s) => s.excludedRegions);
  const cosmicRayRemoval = useAppStore((s) => s.cosmicRayRemoval);
  // What the page shows: the preview asks for exactly what "Apply" does.
  const request = useMemo<BackgroundRequest>(
    () => ({ params, excluded_regions: excluded, cosmic_ray_removal: cosmicRayRemoval }),
    [params, excluded, cosmicRayRemoval],
  );
  const setParams = useAppStore((s) => s.setBackgroundParams);
  const addExcludedRegion = useAppStore((s) => s.addExcludedRegion);
  const removeExcludedRegion = useAppStore((s) => s.removeExcludedRegion);
  const clearExcludedRegions = useAppStore((s) => s.clearExcludedRegions);
  const setCosmicRayRemoval = useAppStore((s) => s.setCosmicRayRemoval);
  const applied = useAppStore((s) => s.appliedBackground);
  const setApplied = useAppStore((s) => s.setAppliedBackground);
  const isApplied = effect(request) === effect(applied);

  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });

  const shiftMin = info?.shift_range?.[0] ?? 0;
  const shiftMax = info?.shift_range?.[1] ?? 4000;
  const shiftRange = shiftMax - shiftMin;

  const [typedStart, setRegionStart] = useState<number | null>(null);
  const [typedEnd, setRegionEnd] = useState<number | null>(null);
  const regionStart = typedStart ?? Math.round(shiftMin + shiftRange * 0.3);
  const regionEnd = typedEnd ?? Math.round(shiftMin + shiftRange * 0.5);
  const [drawMode, setDrawMode] = useState(false);

  // The shared values of each method as they were left: whoever compares two methods finds both as they were.
  const left = useRef({ [applied.params.method]: shared(applied.params) } as Partial<Record<BackgroundMethod, Shared>>);
  const chooseMethod = (method: BackgroundMethod) => {
    left.current[params.method] = shared(params);
    setParams({ method, ...(left.current[method] ?? METHODS[method].start) });
    setDrawMode(false);
  };
  const addRegion = (a: number, b: number) => {
    if (a === b) {
      toast.error("Start and end of the region are the same.");
      return;
    }
    addExcludedRegion(a < b ? [a, b] : [b, a]);
  };

  const { pendingStart, handlePointClick } = useTwoClickRegionDraw({
    enabled: drawMode,
    onComplete: (lo, hi) => {
      addRegion(lo, hi);
      setDrawMode(false);
    },
    onCancel: () => setDrawMode(false),
  });

  // The preview waits until a slider rests.
  const [previewed, setPreviewed] = useState(request);
  useEffect(() => {
    const t = setTimeout(() => setPreviewed(request), 300);
    return () => clearTimeout(t);
  }, [request]);
  const { data: preview, isFetching: previewLoading } = useQuery({
    queryKey: ["viz", "bg-preview", previewed],
    queryFn: () => previewBackground(previewed),
    enabled: !!info?.loaded,
    placeholderData: (prev) => prev,
  });
  // Only new curves or regions make a new figure: the chart draws everything again for each one.
  const figure = useMemo(
    () => preview && previewFigure(preview, params.method !== "None", excluded, pendingStart),
    [preview, params.method, excluded, pendingStart],
  );

  // One request for "Apply" and "Reset": two could overtake each other, and then the page
  // would call the wrong one "Applied".
  const applyMut = useMutation({
    mutationFn: ({ sent }: { sent: BackgroundRequest; reset?: boolean }) => applyBackground(sent),
    onSuccess: (_, { sent, reset }) => {
      if (reset) {
        setParams(sent.params);
        clearExcludedRegions();
        setDrawMode(false);
        left.current = {};
      }
      setApplied(sent);
      refreshProcessed(qc);
    },
  });
  const resetBg = () =>
    applyMut.mutate({
      sent: { params: { ...params, method: "None" }, excluded_regions: [], cosmic_ray_removal: cosmicRayRemoval },
      reset: true,
    });

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={SlidersHorizontal}
        title="Load a dataset first"
        description="Background subtraction requires data. Go back to the Data tab to upload a file."
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 02"
        title="Background subtraction"
        desc="Choose a method and tune it: the preview follows. Nothing changes in the analysis until you apply it."
      />
        <div className="grid gap-6 lg:grid-cols-[300px_minmax(0,1fr)] xl:grid-cols-[360px_minmax(0,1fr)]">
          <div className="space-y-4">
            <Panel>
              <label className="flex cursor-pointer items-center gap-2 text-sm">
                <Checkbox checked={cosmicRayRemoval} onCheckedChange={(v) => setCosmicRayRemoval(v === true)} />
                Remove cosmic rays
              </label>
              <p className="ml-6 mt-1 text-xs text-muted-foreground">
                Takes their sharp spikes out of every spectrum, before everything else.
              </p>
            </Panel>

            <Panel title="Method">
              <RadioGroup value={params.method} onValueChange={(m) => chooseMethod(m as BackgroundMethod)}
                aria-label="Method" className="grid-cols-2 gap-2">
                {(Object.keys(METHODS) as BackgroundMethod[]).map((m) => (
                  <label key={m}
                    className={"flex cursor-pointer items-center gap-2.5 rounded-md border px-2.5 py-2 transition-colors "
                      + (params.method === m ? "border-primary bg-primary/5" : "border-input hover:bg-accent")}>
                    <RadioGroupItem value={m} />
                    <span>
                      <span className="block text-[13px] font-medium">{METHODS[m].name}</span>
                      <span className="mono block text-[10px] tracking-wide text-muted-foreground">{METHODS[m].hint}</span>
                    </span>
                  </label>
                ))}
              </RadioGroup>
            </Panel>
            {params.method !== "None" && (
              <Panel title="Parameters" sub={METHODS[params.method].name} bodyClassName="space-y-4">
                <p className="text-xs text-muted-foreground">{METHODS[params.method].help}</p>
                {params.method === "polynomial" && (
                  <SliderWithValue
                    label="Polynomial degree"
                    value={params.degree}
                    onChange={(degree) => setParams({ degree })}
                    min={1}
                    max={10}
                  />
                )}

                {params.method === "arPLS" && (
                  <>
                    <SliderWithValue
                      label="Lambda (smoothness)"
                      value={params.lambda_val}
                      onChange={(lambda_val) => setParams({ lambda_val })}
                      min={1e2}
                      max={1e9}
                      log
                    />
                    <SliderWithValue
                      label="Convergence ratio"
                      value={params.ratio}
                      onChange={(ratio) => setParams({ ratio })}
                      min={0.0001}
                      max={0.1}
                      step={0.0001}
                    />
                    <SliderWithValue
                      label="Maximum iterations"
                      value={params.iterations}
                      onChange={(iterations) => setParams({ iterations })}
                      min={1}
                      max={100}
                    />
                  </>
                )}

                {params.method === "rolling_ball" && (
                  <>
                    <SliderWithValue
                      label="Window size"
                      suffix="points"
                      value={params.window_size}
                      onChange={(window_size) => setParams({ window_size })}
                      min={5}
                      max={500}
                      step={5}
                    />
                    <SliderWithValue
                      label="Iterations"
                      value={params.iterations}
                      onChange={(iterations) => setParams({ iterations })}
                      min={1}
                      max={20}
                    />
                  </>
                )}

                {params.method === "rubberband" && (
                  <SliderWithValue
                    label="Baseline points"
                    value={params.num_points}
                    onChange={(num_points) => setParams({ num_points })}
                    min={10}
                    max={1000}
                    step={10}
                  />
                )}

                {params.method === "SNIP" && (
                  <>
                    <SliderWithValue
                      label="Iterations"
                      value={params.iterations}
                      onChange={(iterations) => setParams({ iterations })}
                      min={10}
                      max={500}
                      step={10}
                    />
                    <div className="flex items-center gap-2">
                      <Checkbox
                        id="apply-smooth"
                        checked={params.smoothing}
                        onCheckedChange={(v) => setParams({ smoothing: v === true })}
                      />
                      <Label htmlFor="apply-smooth">Apply smoothing</Label>
                    </div>
                    {params.smoothing && (
                      <SliderWithValue
                        label="Smoothing window"
                        suffix="points"
                        value={params.window_size}
                        onChange={(window_size) => setParams({ window_size })}
                        min={3}
                        max={49}
                        step={2}
                      />
                    )}
                  </>
                )}

                <div className="flex items-center gap-2 border-t pt-4">
                  <Checkbox
                    id="non-neg"
                    checked={params.non_negative}
                    onCheckedChange={(v) => setParams({ non_negative: v === true })}
                  />
                  <Label htmlFor="non-neg">Force non-negative result</Label>
                </div>
              </Panel>
            )}

            {params.method !== "None" && (
              <Panel title="Excluded regions" bodyClassName="space-y-3">
                <p className="text-xs text-muted-foreground">
                  Skipped when the baseline is looked for: useful to protect strong peaks.
                </p>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <Label htmlFor="region-start" className="text-xs">Start (cm⁻¹)</Label>
                    <NumberInput
                      id="region-start"
                      value={regionStart}
                      onChange={setRegionStart}
                      min={shiftMin}
                      max={shiftMax}
                      step={1}
                    />
                  </div>
                  <div>
                    <Label htmlFor="region-end" className="text-xs">End (cm⁻¹)</Label>
                    <NumberInput
                      id="region-end"
                      value={regionEnd}
                      onChange={setRegionEnd}
                      min={shiftMin}
                      max={shiftMax}
                      step={1}
                    />
                  </div>
                </div>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    className="flex-1"
                    onClick={() => addRegion(regionStart, regionEnd)}
                  >
                    <Plus className="mr-1 h-3.5 w-3.5" /> Add region
                  </Button>
                  {excluded.length > 0 && (
                    <Button size="sm" variant="outline" onClick={clearExcludedRegions} aria-label="Remove all regions">
                      <Eraser className="h-3.5 w-3.5" />
                    </Button>
                  )}
                </div>
                {excluded.length > 0 && (
                  <ul className="space-y-1 pt-2 border-t">
                    {excluded.map(([a, b], i) => (
                      <li
                        key={i}
                        className="flex items-center justify-between rounded-md bg-muted/40 px-2 py-1 text-xs"
                      >
                        <span className="font-mono">
                          {plain(a)} – {plain(b)} cm⁻¹
                        </span>
                        <button
                          onClick={() => removeExcludedRegion(i)}
                          aria-label="Remove region"
                          className="rounded p-0.5 hover:bg-destructive/20 hover:text-destructive"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </Panel>
            )}
          </div>

          {/* The chart and its buttons stay in view while the parameters are moved, however far down they are. */}
          <Panel className="max-lg:order-first lg:!sticky lg:top-[72px] lg:self-start" title="Live preview" right={
            <>
              {!isApplied ? (
                <span className="chip warn">Not applied yet</span>
              ) : params.method !== "None" && (
                <span className="chip ok">
                  <CheckCircle className="h-3 w-3" /> Applied
                </span>
              )}
              {params.method !== "None" && (
                <Button
                  size="sm"
                  variant={drawMode ? "accent" : "outline"}
                  onClick={() => setDrawMode(!drawMode)}
                  title="Click this, then click twice on the chart to mark an excluded region"
                >
                  {drawMode ? (
                    <><X className="mr-1.5 h-3.5 w-3.5" /> Cancel</>
                  ) : (
                    <><MousePointer2 className="mr-1.5 h-3.5 w-3.5" /> Draw exclusion</>
                  )}
                </Button>
              )}
              <Button variant="outline" size="sm" onClick={resetBg} disabled={applyMut.isPending}>
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" /> Reset
              </Button>
              <Button
                variant="accent"
                size="sm"
                onClick={() => applyMut.mutate({ sent: request })}
                disabled={applyMut.isPending}
                className={isApplied ? "" : "guide-glow"}
              >
                {applyMut.isPending ? (
                  <><Loader2 className="mr-1.5 h-4 w-4 animate-spin" /> Applying…</>
                ) : (
                  <><CheckCircle className="mr-1.5 h-4 w-4" /> Apply</>
                )}
              </Button>
            </>
          }>
            <p className="mb-3 text-xs text-muted-foreground">
              What this does to the spectrum of the sample. “Apply” does it to every spectrum.
            </p>
            {drawMode && (
              <div className="mb-3 rounded-md border border-red-300 bg-red-50 dark:bg-red-950/20 px-3 py-2 text-sm text-red-800 dark:text-red-200">
                {pendingStart === null
                  ? "Click on the chart to set the START of the exclusion zone"
                  : `Start: ${plain(pendingStart)} cm⁻¹ — now click to set the END`}
              </div>
            )}
            <PlotlyChart
              figure={figure}
              height={380}
              loading={previewLoading}
              onCursorClick={({ x }) => handlePointClick({ x: Number(plain(x)) })}
            />
          </Panel>
        </div>
    </div>
  );
}

function previewFigure(
  r: BackgroundResponse,
  subtracts: boolean,
  excluded: [number, number][],
  pendingStart: number | null,
): PlotlyJSON {
  const curve = (name: string, y: number[], line: object) => ({
    type: "scatter", mode: "lines", name, x: r.raman_shift, y, line,
  });
  const shapes: object[] = (subtracts ? excluded : []).map(([x0, x1]) => ({
    type: "rect", xref: "x", yref: "paper", x0, x1, y0: 0, y1: 1,
    fillcolor: "rgba(239,68,68,0.15)",
    line: { color: "rgba(239,68,68,0.5)", width: 1 },
  }));
  if (pendingStart !== null) {
    shapes.push({
      type: "line", xref: "x", yref: "paper", x0: pendingStart, x1: pendingStart, y0: 0, y1: 1,
      line: { color: "rgba(239,68,68,0.8)", width: 2, dash: "dash" },
    });
  }
  return {
    data: [
      curve("Original", r.original, { color: "#1f77b4", width: 1.5 }),
      ...(subtracts ? [curve("Background", r.background, { color: "#ff7f0e", width: 2, dash: "dash" })] : []),
      // Without a method only the spikes of cosmic rays may be gone.
      ...(subtracts || r.subtracted.some((value, i) => value !== r.original[i])
        ? [curve("Corrected", r.subtracted, { color: "#2ca02c", width: 2 })] : []),
    ],
    layout: {
      xaxis: { title: { text: "Raman shift (cm⁻¹)" }, automargin: true },
      yaxis: { title: { text: "Intensity (a.u.)" }, automargin: true },
      margin: { l: 60, r: 30, t: 40, b: 50 },
      showlegend: true,
      legend: { orientation: "h", x: 0.5, xanchor: "center", y: 1.01, yanchor: "bottom" },
      hovermode: "x unified",
      shapes,
      // The zoom stays while parameters and regions change.
      uirevision: "preview",
    },
  };
}
