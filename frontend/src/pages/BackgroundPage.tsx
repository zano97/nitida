import { useEffect, useState, useMemo } from "react";
import { useTwoClickRegionDraw } from "@/components/charts/useTwoClickRegionDraw";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Plus, Trash2, Eraser, CheckCircle, RefreshCw, Loader2, MousePointer2, X } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { PageHead } from "@/components/ui/PageHead";
import { cn } from "@/lib/utils";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { EmptyState } from "@/components/common/EmptyState";
import { SlidersHorizontal } from "lucide-react";

import { useAppStore } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { applyBackground } from "@/api/background";
import { getBackgroundPlot } from "@/api/visualization";
import type { BackgroundMethod } from "@/types/api";
import { toast } from "sonner";

const METHOD_LABELS: Record<BackgroundMethod, string> = {
  None: "None (no subtraction)",
  polynomial: "Polynomial fit",
  arPLS: "arPLS (asymmetric least squares)",
  rolling_ball: "Rolling ball",
  rubberband: "Rubberband (convex hull)",
  SNIP: "SNIP",
};

export function BackgroundPage() {
  const qc = useQueryClient();
  const params = useAppStore((s) => s.backgroundParams);
  const setParams = useAppStore((s) => s.setBackgroundParams);
  const excluded = useAppStore((s) => s.excludedRegions);
  const addRegion = useAppStore((s) => s.addExcludedRegion);
  const removeRegion = useAppStore((s) => s.removeExcludedRegion);
  const clearRegions = useAppStore((s) => s.clearExcludedRegions);
  const backgroundApplied = useAppStore((s) => s.backgroundApplied);
  const setBackgroundApplied = useAppStore((s) => s.setBackgroundApplied);
  const cosmicRayRemoval = useAppStore((s) => s.cosmicRayRemoval);
  const setCosmicRayRemoval = useAppStore((s) => s.setCosmicRayRemoval);

  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });

  const shiftMin = info?.shift_range?.[0] ?? 0;
  const shiftMax = info?.shift_range?.[1] ?? 4000;
  const shiftRange = shiftMax - shiftMin;

  const [regionStart, setRegionStart] = useState(shiftMin + shiftRange * 0.3);
  const [regionEnd, setRegionEnd] = useState(shiftMin + shiftRange * 0.5);

  const [drawMode, setDrawMode] = useState(false);
  const draw = useTwoClickRegionDraw({
    enabled: drawMode,
    onComplete: (lo, hi) => {
      addRegion([lo, hi]);
      setDrawMode(false);
    },
    onCancel: () => setDrawMode(false),
  });
  const pendingStart = draw.pendingStart;
  const handleChartClick = draw.handlePointClick;

  useEffect(() => {
    setRegionStart(shiftMin + shiftRange * 0.3);
    setRegionEnd(shiftMin + shiftRange * 0.5);
  }, [shiftMin, shiftRange]);

  // Debounced params snapshot for preview
  const [debouncedParams, setDebouncedParams] = useState(params);
  const [debouncedExcluded, setDebouncedExcluded] = useState(excluded);
  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedParams(params);
      setDebouncedExcluded(excluded);
    }, 300);
    return () => clearTimeout(t);
  }, [params, excluded]);

  const previewKey = useMemo(
    () => ["viz", "bg-plot", JSON.stringify(debouncedParams), JSON.stringify(debouncedExcluded)],
    [debouncedParams, debouncedExcluded],
  );
  const { data: previewPlot, isFetching: previewLoading } = useQuery({
    queryKey: previewKey,
    queryFn: () =>
      getBackgroundPlot({
        params: debouncedParams as any,
        excluded_regions: debouncedExcluded,
      }),
    enabled: !!info?.loaded,
    placeholderData: (prev) => prev,
  });

  const applyMut = useMutation({
    mutationFn: () =>
      applyBackground({
        params,
        excluded_regions: excluded,
        cosmic_ray_removal: cosmicRayRemoval,
      }),
    onSuccess: () => {
      setBackgroundApplied(true);
      qc.invalidateQueries({ queryKey: ["viz"] });
      qc.invalidateQueries({ queryKey: ["fitting"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
    },
  });

  const resetBg = () => {
    setParams({ method: "None" });
    clearRegions();
    setBackgroundApplied(false);
    qc.invalidateQueries({ queryKey: ["viz"] });
  };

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
        desc="Choose a method, tune its parameters, and preview the effect live. Excluded regions are skipped when fitting the baseline."
        actions={
          <>
            {backgroundApplied && (
              <span className="chip ok">
                <CheckCircle className="h-3 w-3" /> Applied
              </span>
            )}
            {params.method !== "None" && (
              <Button
                size="sm"
                variant={drawMode ? "accent" : "outline"}
                onClick={() => { setDrawMode(!drawMode); draw.reset(); }}
                title="Click this, then click twice on the chart to mark an excluded region"
                className={!drawMode && !backgroundApplied && excluded.length === 0 ? "guide-glow" : ""}
              >
                {drawMode ? (
                  <><X className="mr-1.5 h-3.5 w-3.5" /> Cancel</>
                ) : (
                  <><MousePointer2 className="mr-1.5 h-3.5 w-3.5" /> Draw exclusion</>
                )}
              </Button>
            )}
            <Button variant="outline" size="sm" onClick={resetBg}>
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" /> Reset
            </Button>
            <Button
              variant="accent"
              size="sm"
              onClick={() => applyMut.mutate()}
              disabled={applyMut.isPending}
              className={
                !backgroundApplied && params.method !== "None" && excluded.length > 0 ? "guide-glow" : ""
              }
            >
              {applyMut.isPending ? (
                <><Loader2 className="mr-1.5 h-4 w-4 animate-spin" /> Applying…</>
              ) : (
                <><CheckCircle className="mr-1.5 h-4 w-4" /> Apply subtraction</>
              )}
            </Button>
          </>
        }
      />
        <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
          <div className="space-y-4">
            {/* Cosmic ray removal */}
            <Card>
              <CardContent className="pt-4">
                <div className="flex items-center gap-2">
                  <Checkbox
                    id="cosmic-ray"
                    checked={cosmicRayRemoval}
                    onCheckedChange={(v) => setCosmicRayRemoval(v === true)}
                  />
                  <Label htmlFor="cosmic-ray" className="font-normal">
                    Remove cosmic rays
                  </Label>
                </div>
                <p className="mt-1 ml-6 text-xs text-muted-foreground">
                  Detects and removes sharp spikes caused by cosmic-ray hits.
                  Applied to every spectrum before background subtraction and fitting.
                </p>
              </CardContent>
            </Card>

            <section className="panel">
              <header>
                <h3>Method</h3>
                <span className="panel-sub">Choose one</span>
              </header>
              <div className="panel-body space-y-3">
                {(() => {
                  const METHOD_HINTS: Record<BackgroundMethod, { name: string; hint: string }> = {
                    None:         { name: "None",         hint: "no subtraction" },
                    polynomial:   { name: "Polynomial",   hint: "smooth baselines" },
                    arPLS:        { name: "arPLS",        hint: "fluorescence" },
                    rolling_ball: { name: "Rolling Ball", hint: "broad curves" },
                    rubberband:   { name: "Rubberband",   hint: "convex hull" },
                    SNIP:         { name: "SNIP",         hint: "multi-component" },
                  };
                  return (Object.keys(METHOD_HINTS) as BackgroundMethod[]).map((m) => {
                    const active = params.method === m;
                    return (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setParams({ method: m })}
                        className={cn("w-full flex items-center gap-3 text-left cursor-pointer transition-all", !active && params.method === "None" && m !== "None" && !backgroundApplied && "hover:border-accent-ink")}
                        style={{
                          padding: "10px 12px",
                          borderRadius: "var(--radius-sm)",
                          border: `1px solid ${active ? "var(--accent)" : "var(--line)"}`,
                          background: active ? "color-mix(in oklch, var(--accent) 10%, var(--panel-bg))" : "var(--panel-bg)",
                        }}
                      >
                        <span
                          style={{
                            width: 14,
                            height: 14,
                            borderRadius: "50%",
                            border: `2px solid ${active ? "var(--accent)" : "var(--line-strong)"}`,
                            position: "relative",
                            flexShrink: 0,
                          }}
                        >
                          {active && (
                            <span
                              style={{
                                position: "absolute",
                                inset: 2,
                                background: "var(--accent)",
                                borderRadius: "50%",
                              }}
                            />
                          )}
                        </span>
                        <span className="flex-1">
                          <span style={{ display: "block", fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>
                            {METHOD_HINTS[m].name}
                          </span>
                          <span className="mono" style={{ display: "block", fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
                            {METHOD_HINTS[m].hint}
                          </span>
                        </span>
                      </button>
                    );
                  });
                })()}
              </div>
            </section>
            <section className="panel">
              <header>
                <h3>Parameters</h3>
                <span className="panel-sub">{params.method.toUpperCase()}</span>
              </header>
              <div className="panel-body space-y-4">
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
                      min={10}
                      max={10000}
                      step={10}
                    />
                    <SliderWithValue
                      label="Asymmetry ratio"
                      value={params.ratio}
                      onChange={(ratio) => setParams({ ratio })}
                      min={0.0001}
                      max={0.1}
                      step={0.0001}
                      precision={4}
                    />
                    <SliderWithValue
                      label="Iterations"
                      value={params.iterations}
                      onChange={(iterations) => setParams({ iterations })}
                      min={1}
                      max={50}
                    />
                  </>
                )}

                {params.method === "rolling_ball" && (
                  <>
                    <SliderWithValue
                      label="Window size"
                      value={params.window_size}
                      onChange={(window_size) => setParams({ window_size })}
                      min={5}
                      max={200}
                      step={5}
                    />
                    <SliderWithValue
                      label="Iterations"
                      value={params.iterations}
                      onChange={(iterations) => setParams({ iterations })}
                      min={1}
                      max={10}
                    />
                  </>
                )}

                {params.method === "rubberband" && (
                  <SliderWithValue
                    label="Interpolation points"
                    value={params.num_points}
                    onChange={(num_points) => setParams({ num_points })}
                    min={10}
                    max={500}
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
                    <SliderWithValue
                      label="Smoothing window (odd)"
                      value={params.window_size}
                      onChange={(window_size) => setParams({ window_size })}
                      min={1}
                      max={21}
                      step={2}
                    />
                    <div className="flex items-center gap-2">
                      <Checkbox
                        id="apply-smooth"
                        checked={params.smoothing}
                        onCheckedChange={(v) => setParams({ smoothing: v === true })}
                      />
                      <Label htmlFor="apply-smooth">Apply smoothing</Label>
                    </div>
                  </>
                )}

                {params.method !== "None" && (
                  <div className="flex items-center gap-2 border-t pt-4">
                    <Checkbox
                      id="non-neg"
                      checked={params.non_negative}
                      onCheckedChange={(v) => setParams({ non_negative: v === true })}
                    />
                    <Label htmlFor="non-neg">Force non-negative result</Label>
                  </div>
                )}
              </div>
            </section>

            {params.method !== "None" && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-base">Excluded regions</CardTitle>
                  <CardDescription>
                    Regions skipped when fitting the baseline. Useful to protect strong peaks.
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-3">
                  {/* Hint — drawMode is triggered from the PageHead action */}
                  {drawMode && (
                    <p className="mono" style={{ fontSize: 11, color: "var(--accent-ink)", letterSpacing: "0.04em" }}>
                      {draw.pendingStart === null
                        ? "Click on the chart to set the START of the excluded region"
                        : `Start ${draw.pendingStart.toFixed(0)} cm⁻¹ — now click to set the END`}
                    </p>
                  )}

                  {/* Manual numeric input */}
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <Label className="text-xs">Start (cm⁻¹)</Label>
                      <NumberInput
                        value={regionStart}
                        onChange={setRegionStart}
                        min={shiftMin}
                        max={shiftMax}
                        step={1}
                      />
                    </div>
                    <div>
                      <Label className="text-xs">End (cm⁻¹)</Label>
                      <NumberInput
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
                      disabled={regionStart >= regionEnd}
                      onClick={() => addRegion([regionStart, regionEnd])}
                    >
                      <Plus className="mr-1 h-3.5 w-3.5" /> Add region
                    </Button>
                    {excluded.length > 0 && (
                      <Button size="sm" variant="outline" onClick={clearRegions}>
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
                            {a.toFixed(0)} – {b.toFixed(0)} cm⁻¹
                          </span>
                          <button
                            onClick={() => removeRegion(i)}
                            className="rounded p-0.5 hover:bg-destructive/20 hover:text-destructive"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </CardContent>
              </Card>
            )}
          </div>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">Live preview</CardTitle>
              <CardDescription>
                Adjust parameters on the left and preview the background fit in real time.
              </CardDescription>
            </CardHeader>
            <CardContent>
              {drawMode && (
                <div className="mb-3 rounded-md border border-red-300 bg-red-50 dark:bg-red-950/20 px-3 py-2 text-sm text-red-800 dark:text-red-200">
                  {pendingStart === null
                    ? "Click on the chart to set the START of the exclusion zone"
                    : `Start: ${pendingStart.toFixed(0)} cm⁻¹ — now click to set the END`}
                </div>
              )}
              <PlotlyChart
                figure={(() => {
                  if (!previewPlot) return previewPlot;
                  const fig = structuredClone(previewPlot) as any;
                  const shapes = (fig.layout?.shapes as any[]) ?? [];
                  for (const [a, b] of excluded) {
                    shapes.push({
                      type: "rect", xref: "x", yref: "paper",
                      x0: a, x1: b, y0: 0, y1: 1,
                      fillcolor: "rgba(239,68,68,0.15)",
                      line: { color: "rgba(239,68,68,0.5)", width: 1 },
                    });
                  }
                  if (pendingStart !== null) {
                    shapes.push({
                      type: "line", xref: "x", yref: "paper",
                      x0: pendingStart, x1: pendingStart, y0: 0, y1: 1,
                      line: { color: "rgba(239,68,68,0.8)", width: 2, dash: "dash" },
                    });
                  }
                  fig.layout.shapes = shapes;
                  return fig;
                })()}
                height={380}
                loading={previewLoading}
                onPointClick={handleChartClick}
              />
              {previewPlot?.metrics && (
                <div className="mt-4 grid grid-cols-3 gap-4 border-t pt-4">
                  <MetricBox label="Original max" value={previewPlot.metrics.original_max} />
                  <MetricBox label="Background max" value={previewPlot.metrics.background_max} />
                  <MetricBox label="Corrected max" value={previewPlot.metrics.corrected_max} />
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* NextStepPopup handles the "Next: Fit" hint globally */}
    </div>
  );
}

function MetricBox({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <p className="text-xs uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="font-mono text-sm font-semibold">{value.toFixed(2)}</p>
    </div>
  );
}
