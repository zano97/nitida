import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Trash2, MousePointer2, X, Calculator, Loader2, ArrowRight } from "lucide-react";
import { useNavigate } from "react-router-dom";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { useTwoClickRegionDraw } from "@/components/charts/useTwoClickRegionDraw";

import { useAppStore } from "@/store/appStore";
import type { MvaAggregator, MvaFeatureMode, MvaBandSubmode } from "@/store/appStore";
import {
  buildFeatureMatrix,
  getReferenceSpectrum,
  type FeatureMatrixRequest,
} from "@/api/mva";
import { getMapResults } from "@/api/map";

const AGGREGATORS: { value: MvaAggregator; label: string }[] = [
  { value: "mean", label: "Mean" },
  { value: "median", label: "Median" },
  { value: "sum", label: "Sum" },
  { value: "integral", label: "Integral (trapezoidal)" },
  { value: "max", label: "Max" },
];

export function FeaturePanel({ dataMode }: { dataMode: string }) {
  const qc = useQueryClient();
  const feature = useAppStore((s) => s.mva.feature);
  const setFeature = useAppStore((s) => s.setMvaFeature);
  const addBin = useAppStore((s) => s.addMvaCustomBin);
  const removeBin = useAppStore((s) => s.removeMvaCustomBin);
  const clearBins = useAppStore((s) => s.clearMvaCustomBins);
  const addKp = useAppStore((s) => s.addMvaKeypoint);
  const removeKp = useAppStore((s) => s.removeMvaKeypoint);
  const addDerived = useAppStore((s) => s.addMvaDerivedFeature);
  const removeDerived = useAppStore((s) => s.removeMvaDerivedFeature);

  const navigate = useNavigate();

  // Reference spectrum for the drawer
  const { data: refSpec } = useQuery({
    queryKey: ["mva", "ref-spectrum", feature.reference_spectrum],
    queryFn: () =>
      getReferenceSpectrum(
        typeof feature.reference_spectrum === "string"
          ? feature.reference_spectrum
          : "pixel",
        typeof feature.reference_spectrum === "object"
          ? feature.reference_spectrum.index
          : undefined,
      ),
    enabled: feature.mode === "bands",
  });

  // Map fit results (for peak-params mode)
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
    retry: false,
  });

  const buildMut = useMutation({
    mutationFn: (body: FeatureMatrixRequest) => buildFeatureMatrix(body),
    onSuccess: (summary) => {
      setFeature({ result_summary: summary });
      qc.invalidateQueries({ queryKey: ["mva", "feature-matrix"] });
    },
  });

  // Custom-bin drawing hook
  const [pendingName, setPendingName] = useState<string>("");
  const draw = useTwoClickRegionDraw({
    enabled: feature.draw_mode,
    onComplete: (lo, hi) => {
      const id = `bin-${Date.now()}`;
      addBin({ id, min: lo, max: hi, name: pendingName || `${lo.toFixed(0)}-${hi.toFixed(0)} cm⁻¹` });
      setPendingName("");
      setFeature({ draw_mode: false });
    },
    onCancel: () => setFeature({ draw_mode: false }),
  });

  const submit = () => {
    const body: FeatureMatrixRequest = { mode: feature.mode };
    if (feature.mode === "full_spectra") {
      body.full_spectra = {
        shift_grid: {
          mode: feature.full_spectra.grid_mode,
          grid_min: feature.full_spectra.grid_min ?? undefined,
          grid_max: feature.full_spectra.grid_max ?? undefined,
          grid_n: feature.full_spectra.grid_n ?? undefined,
        },
      };
    } else if (feature.mode === "bands") {
      body.bands = {
        submode: feature.bands.submode,
        aggregator: feature.bands.aggregator,
        uniform_start: feature.bands.uniform.start,
        uniform_stop: feature.bands.uniform.stop,
        uniform_width: feature.bands.uniform.width,
        custom: feature.bands.custom,
        keypoints: feature.bands.keypoints,
      };
    } else {
      body.peak_params = {
        parameters: feature.peak_params.selected,
        derived: feature.peak_params.derived,
      };
    }
    buildMut.mutate(body);
  };

  // Reference spectrum figure with overlays for custom bins / keypoints / pending.
  // Colors use Spectra tokens so the chart stays in sync with light/dark mode
  // and the rest of the app.
  const refFigure = useMemo(() => {
    if (!refSpec) return null;
    const fig: any = {
      data: [
        {
          x: refSpec.shifts,
          y: refSpec.intensities,
          mode: "lines",
          type: "scattergl",
          name: refSpec.kind,
          line: { color: "oklch(0.72 0.11 185)", width: 1.4 },
          hoverinfo: "x+y",
        },
      ],
      layout: {
        title: "",
        xaxis: { title: "Raman shift (cm⁻¹)" },
        yaxis: { title: "Intensity (preprocessed)" },
        margin: { t: 12, b: 44, l: 56, r: 16 },
        shapes: [] as any[],
      },
    };
    // Custom bins — rendered as accent-tinted rectangles.
    for (const b of feature.bands.custom) {
      fig.layout.shapes.push({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0: b.min,
        x1: b.max,
        y0: 0,
        y1: 1,
        fillcolor: "oklch(0.78 0.16 25 / 0.16)",
        line: { color: "oklch(0.78 0.16 25 / 0.6)", width: 1 },
      });
    }
    // Keypoints — thin amber dotted lines.
    for (const kp of feature.bands.keypoints) {
      fig.layout.shapes.push({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: kp.shift,
        x1: kp.shift,
        y0: 0,
        y1: 1,
        line: { color: "oklch(0.75 0.12 70 / 0.85)", width: 1.5, dash: "dot" },
      });
    }
    // First-click marker while drawing — dashed accent.
    if (draw.pendingStart !== null) {
      fig.layout.shapes.push({
        type: "line",
        xref: "x",
        yref: "paper",
        x0: draw.pendingStart,
        x1: draw.pendingStart,
        y0: 0,
        y1: 1,
        line: { color: "oklch(0.78 0.16 25)", width: 2, dash: "dash" },
      });
    }
    return fig;
  }, [refSpec, feature.bands.custom, feature.bands.keypoints, draw.pendingStart]);

  const handleRefClick = (pt: { x: number; y: number }) => {
    if (feature.draw_mode) {
      draw.handlePointClick(pt);
    } else if (feature.bands.submode === "keypoints") {
      // Clicks in keypoint mode directly add a keypoint
      addKp({ shift: pt.x, tolerance: 5 });
    }
  };

  return (
    <div className="space-y-4">
      {/* Mode selector */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">1. Feature mode</CardTitle>
          <CardDescription>
            Choose how each spectrum is summarized into a numeric vector.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid grid-cols-3 gap-2">
            {(
              [
                { v: "full_spectra", label: "Full spectra", hint: "Use every interpolated Raman-shift point" },
                { v: "bands", label: "Bands / bins", hint: "Aggregate across bands, uniform bins, or keypoints" },
                { v: "peak_params", label: "Peak parameters", hint: "Use fitted peak positions / amplitudes / widths" },
              ] as const
            ).map((opt) => {
              const isActive = feature.mode === opt.v;
              return (
                <button
                  key={opt.v}
                  type="button"
                  className={
                    "rounded-lg border p-3 text-left transition " +
                    (isActive
                      ? "border-primary bg-primary/5 shadow-sm"
                      : "border-border hover:bg-muted/40")
                  }
                  onClick={() => setFeature({ mode: opt.v as MvaFeatureMode })}
                >
                  <div className="font-semibold text-sm">{opt.label}</div>
                  <div className="mt-1 text-xs text-muted-foreground">{opt.hint}</div>
                </button>
              );
            })}
          </div>
        </CardContent>
      </Card>

      {/* Full spectra options */}
      {feature.mode === "full_spectra" && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Interpolation grid</CardTitle>
            <CardDescription>
              All spectra are linearly interpolated onto a common Raman-shift grid.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex items-center gap-3 text-sm">
              <Label>
                <input
                  type="radio"
                  className="mr-1.5"
                  checked={feature.full_spectra.grid_mode === "auto"}
                  onChange={() => setFeature({ full_spectra: { grid_mode: "auto" } })}
                />
                Auto (intersection of all spectra)
              </Label>
              <Label>
                <input
                  type="radio"
                  className="mr-1.5"
                  checked={feature.full_spectra.grid_mode === "explicit"}
                  onChange={() => setFeature({ full_spectra: { grid_mode: "explicit" } })}
                />
                Explicit
              </Label>
            </div>
            {feature.full_spectra.grid_mode === "explicit" && (
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <Label className="text-xs">Grid min (cm⁻¹)</Label>
                  <NumberInput
                    value={feature.full_spectra.grid_min ?? 0}
                    onChange={(grid_min) => setFeature({ full_spectra: { grid_min } })}
                  />
                </div>
                <div>
                  <Label className="text-xs">Grid max (cm⁻¹)</Label>
                  <NumberInput
                    value={feature.full_spectra.grid_max ?? 0}
                    onChange={(grid_max) => setFeature({ full_spectra: { grid_max } })}
                  />
                </div>
                <div>
                  <Label className="text-xs">Number of points</Label>
                  <NumberInput
                    value={feature.full_spectra.grid_n ?? 1024}
                    min={64}
                    max={8192}
                    onChange={(grid_n) => setFeature({ full_spectra: { grid_n } })}
                  />
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Bands options */}
      {feature.mode === "bands" && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Bands / bins</CardTitle>
            <CardDescription>
              Uniform bins, custom bins drawn on the spectrum, or a list of diagnostic keypoints.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex gap-2">
              {(
                [
                  { v: "uniform", label: "Uniform" },
                  { v: "custom", label: "Custom (draw)" },
                  { v: "keypoints", label: "Keypoints" },
                ] as const
              ).map((opt) => (
                <Button
                  key={opt.v}
                  size="sm"
                  variant={feature.bands.submode === opt.v ? "default" : "outline"}
                  onClick={() => setFeature({ bands: { submode: opt.v as MvaBandSubmode } })}
                >
                  {opt.label}
                </Button>
              ))}
              <div className="ml-auto flex items-center gap-2">
                <Label className="text-xs">Aggregator</Label>
                <Select
                  value={feature.bands.aggregator}
                  onValueChange={(v) => setFeature({ bands: { aggregator: v as MvaAggregator } })}
                >
                  <SelectTrigger className="h-8 w-36 text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    {AGGREGATORS.map((a) => (
                      <SelectItem key={a.value} value={a.value}>{a.label}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            </div>

            {feature.bands.submode === "uniform" && (
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <Label className="text-xs">Start (cm⁻¹)</Label>
                  <NumberInput
                    value={feature.bands.uniform.start ?? 0}
                    onChange={(start) => setFeature({ bands: { uniform: { start } } })}
                  />
                </div>
                <div>
                  <Label className="text-xs">Stop (cm⁻¹)</Label>
                  <NumberInput
                    value={feature.bands.uniform.stop ?? 0}
                    onChange={(stop) => setFeature({ bands: { uniform: { stop } } })}
                  />
                </div>
                <div>
                  <Label className="text-xs">Width (cm⁻¹)</Label>
                  <NumberInput
                    value={feature.bands.uniform.width ?? 0}
                    min={1}
                    onChange={(width) => setFeature({ bands: { uniform: { width } } })}
                  />
                </div>
              </div>
            )}

            {/* Reference-spectrum drawer for custom & keypoints */}
            {(feature.bands.submode === "custom" || feature.bands.submode === "keypoints") && refSpec && (
              <>
                {feature.bands.submode === "custom" && (
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      variant={feature.draw_mode ? "default" : "outline"}
                      onClick={() => setFeature({ draw_mode: !feature.draw_mode })}
                    >
                      {feature.draw_mode ? (
                        <><X className="h-3.5 w-3.5 mr-1.5" /> Cancel drawing</>
                      ) : (
                        <><MousePointer2 className="h-3.5 w-3.5 mr-1.5" /> Draw custom bin</>
                      )}
                    </Button>
                    <Input
                      placeholder="(optional) bin name"
                      className="h-8 text-xs w-52"
                      value={pendingName}
                      onChange={(e) => setPendingName(e.target.value)}
                    />
                    {feature.bands.custom.length > 0 && (
                      <Button size="sm" variant="ghost" onClick={clearBins}>
                        <Trash2 className="h-3.5 w-3.5 mr-1" /> Clear all
                      </Button>
                    )}
                  </div>
                )}
                {feature.bands.submode === "keypoints" && (
                  <p className="text-xs text-muted-foreground">
                    Click on the spectrum to add a keypoint (±5 cm⁻¹ tolerance).
                  </p>
                )}
                {refFigure && (
                  <div className="rounded-md border bg-card p-2">
                    <PlotlyChart figure={refFigure} height={280} onPointClick={handleRefClick} />
                  </div>
                )}
                {feature.bands.submode === "custom" && feature.bands.custom.length > 0 && (
                  <ul className="space-y-1">
                    {feature.bands.custom.map((b) => (
                      <li key={b.id} className="flex items-center justify-between rounded bg-muted/40 px-2 py-1 text-xs">
                        <span className="font-mono">{b.name ?? `${b.min.toFixed(0)}-${b.max.toFixed(0)}`}</span>
                        <button onClick={() => removeBin(b.id)} className="p-0.5 hover:text-destructive">
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                {feature.bands.submode === "keypoints" && feature.bands.keypoints.length > 0 && (
                  <ul className="space-y-1">
                    {feature.bands.keypoints.map((kp, i) => (
                      <li key={i} className="flex items-center justify-between rounded bg-muted/40 px-2 py-1 text-xs">
                        <span className="font-mono">
                          {kp.shift.toFixed(0)} ± {kp.tolerance} cm⁻¹
                        </span>
                        <button onClick={() => removeKp(i)} className="p-0.5 hover:text-destructive">
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* Peak-params options */}
      {feature.mode === "peak_params" && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Peak fit parameters</CardTitle>
            <CardDescription>
              Select which fitted parameters (and derived expressions) to feed into the analysis.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {(!mapResults || !mapResults.available_parameters?.length) ? (
              <div className="rounded-md border border-amber-300 bg-amber-50 dark:bg-amber-950/20 p-3 text-sm">
                <p className="text-amber-800 dark:text-amber-200 font-semibold">
                  Peak fit results are not available.
                </p>
                <p className="mt-1 text-xs text-amber-800 dark:text-amber-200">
                  Fit peaks on the current {dataMode === "single" ? "spectrum" : "map"} first, then return here.
                </p>
                <div className="mt-2 flex gap-2">
                  <Button size="sm" onClick={() => navigate(dataMode === "map" ? "/map" : "/fit")}>
                    Go to {dataMode === "map" ? "Map Analysis" : "Peak Fit"}
                    <ArrowRight className="h-3.5 w-3.5 ml-1" />
                  </Button>
                </div>
              </div>
            ) : (
              <>
                <Label className="text-xs">Available parameters</Label>
                <div className="flex flex-wrap gap-1">
                  {mapResults.available_parameters.map((p) => {
                    const checked = feature.peak_params.selected.includes(p);
                    return (
                      <button
                        key={p}
                        type="button"
                        onClick={() => {
                          const cur = feature.peak_params.selected;
                          const next = checked ? cur.filter((x) => x !== p) : [...cur, p];
                          setFeature({ peak_params: { selected: next } });
                        }}
                        className={
                          "rounded border px-2 py-0.5 font-mono text-[11px] " +
                          (checked
                            ? "bg-primary text-primary-foreground border-primary"
                            : "bg-muted/40 hover:bg-muted")
                        }
                      >
                        {p}
                      </button>
                    );
                  })}
                </div>

                {/* Derived features (mini CustomParameterCalculator) */}
                <DerivedFeatureSection
                  available={mapResults.available_parameters}
                  derived={feature.peak_params.derived}
                  onAdd={addDerived}
                  onRemove={removeDerived}
                />
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* Build button + preview */}
      <Card>
        <CardContent className="pt-4">
          <div className="flex items-center gap-3">
            <Button onClick={submit} disabled={buildMut.isPending}>
              {buildMut.isPending ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" /> Building…</>
              ) : (
                <>Build feature matrix</>
              )}
            </Button>
            {feature.result_summary && (
              <div className="text-xs text-muted-foreground">
                <span className="font-mono">{feature.result_summary.n_rows}</span>{" "}
                rows ×{" "}
                <span className="font-mono">{feature.result_summary.n_cols}</span>{" "}
                features · {feature.result_summary.nan_row_count} rows dropped (NaN)
              </div>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}


function DerivedFeatureSection({
  available,
  derived,
  onAdd,
  onRemove,
}: {
  available: string[];
  derived: { id: string; name: string; expression: string }[];
  onAdd: (d: { id: string; name: string; expression: string }) => void;
  onRemove: (id: string) => void;
}) {
  const [name, setName] = useState("");
  const [expr, setExpr] = useState("");
  return (
    <div className="rounded-md border bg-muted/20 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <Calculator className="h-3.5 w-3.5 text-primary" />
        <span className="text-xs font-semibold">Derived features (optional)</span>
      </div>
      <div className="flex flex-wrap gap-1">
        {available.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => setExpr((e) => (e ? `${e} ${p}` : p))}
            className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] hover:bg-accent"
          >
            {p}
          </button>
        ))}
      </div>
      <div className="flex gap-2">
        <Input
          placeholder="name (e.g. ID_over_IG)"
          className="h-8 text-xs w-40"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <Input
          placeholder="expression (e.g. peak1_amp / peak2_amp)"
          className="h-8 text-xs flex-1 font-mono"
          value={expr}
          onChange={(e) => setExpr(e.target.value)}
        />
        <Button
          size="sm"
          disabled={!name || !expr}
          onClick={() => {
            onAdd({ id: `d-${Date.now()}`, name, expression: expr });
            setName("");
            setExpr("");
          }}
        >
          <Plus className="h-3.5 w-3.5 mr-1" /> Add
        </Button>
      </div>
      {derived.length > 0 && (
        <ul className="space-y-1">
          {derived.map((d) => (
            <li key={d.id} className="flex items-center justify-between rounded bg-background px-2 py-1 text-xs">
              <span>
                <span className="font-mono font-semibold">{d.name}</span>{" "}
                <span className="font-mono text-muted-foreground">= {d.expression}</span>
              </span>
              <button onClick={() => onRemove(d.id)} className="p-0.5 hover:text-destructive">
                <Trash2 className="h-3 w-3" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
