import { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Settings2, RefreshCw, Eye, Lock, AlertTriangle, Undo2 } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Label } from "@/components/ui/label";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { getFittedSpectrumPlot } from "@/api/visualization";
import { refitPoint, getPointParams, revertPoint } from "@/api/map";
import { useAppStore } from "@/store/appStore";
import type { PlotlyJSON } from "@/types/api";
import { toast } from "sonner";

interface PeakAdjustment {
  amplitude: number;
  position: number;
  width: number;
}

interface PeakConstraint {
  amplitude: [number, number];
  position: [number, number];
  width: [number, number];
}

export function SpectrumViewerAtPoint({
  selectedX,
  selectedY,
}: {
  selectedX?: number;
  selectedY?: number;
}) {
  const [x, setX] = useState<number>(selectedX ?? 0);
  const [y, setY] = useState<number>(selectedY ?? 0);
  const [mode, setMode] = useState<"original" | "processed" | "fitted">("fitted");
  const [plot, setPlot] = useState<PlotlyJSON | null>(null);
  const [adjustments, setAdjustments] = useState<PeakAdjustment[]>([]);
  const [showAdjustments, setShowAdjustments] = useState(false);
  const [baseline, setBaseline] = useState<number>(0);
  const [pointPopt, setPointPopt] = useState<number[] | null>(null);
  const [pointRsq, setPointRsq] = useState<number | null>(null);
  const [useRigid, setUseRigid] = useState(false);
  const [constraints, setConstraints] = useState<PeakConstraint[]>([]);
  const [isRefitted, setIsRefitted] = useState(false);
  const [originalParams, setOriginalParams] = useState<Record<string, number> | null>(null);
  const qc = useQueryClient();

  const numPeaks = useAppStore((s) => s.numPeaks);
  const fitMethod = useAppStore((s) => s.fitMethod);

  // ── Load spectrum plot ────────────────────────────────────────────────
  const viewMut = useMutation({
    mutationFn: (p: { tx: number; ty: number; tmode: string; popt?: number[] }) =>
      getFittedSpectrumPlot({
        x: p.tx,
        y: p.ty,
        num_peaks: numPeaks,
        mode: p.tmode as "original" | "processed" | "fitted",
        popt_override: p.tmode === "fitted" ? p.popt : undefined,
      }),
    onSuccess: (r) => setPlot(r),
    onError: (err: any) => {
      toast.error(err?.response?.data?.detail ?? err?.message ?? "Error loading spectrum");
    },
  });

  // ── Load point params (quick re-fit for exact popt) ───────────────────
  const loadPointParams = useMutation({
    mutationFn: (p: { px: number; py: number }) => getPointParams(p.px, p.py),
    onSuccess: (r) => {
      setPointPopt(r.popt);
      setPointRsq(r.r_squared);
      setAdjustments(
        r.peaks.map((pk) => ({
          amplitude: pk.amplitude,
          position: pk.position,
          width: pk.sigma,
        })),
      );
      // Build default constraints from the fitted values (±30% for amp/width, ±10 cm⁻¹ for pos)
      setConstraints(
        r.peaks.map((pk) => ({
          amplitude: [0, pk.amplitude * 2],
          position: [pk.position - 15, pk.position + 15],
          width: [Math.max(0.1, pk.sigma * 0.3), pk.sigma * 3],
        })),
      );
      if (r.popt.length > 0) {
        setBaseline(r.popt[r.popt.length - 1]);
      }
      setIsRefitted(r.refitted ?? false);
      setOriginalParams(r.original ?? null);
      // Show fitted spectrum with exact popt
      viewMut.mutate({ tx: x, ty: y, tmode: "fitted", popt: r.popt });
    },
  });

  // ── Load everything for a coordinate ──────────────────────────────────
  function loadPoint(lx: number, ly: number) {
    loadPointParams.mutate({ px: lx, py: ly });
  }

  // ── Auto-load from heatmap click ──────────────────────────────────────
  const prevCoords = useRef<string>("");
  useEffect(() => {
    if (selectedX !== undefined && selectedY !== undefined) {
      const key = `${selectedX},${selectedY}`;
      if (key !== prevCoords.current) {
        prevCoords.current = key;
        setX(selectedX);
        setY(selectedY);
        loadPointParams.mutate({ px: selectedX, py: selectedY });
      }
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedX, selectedY]);

  // ── When pointPopt changes and mode is fitted, reload view ────────────
  useEffect(() => {
    if (pointPopt && mode === "fitted") {
      viewMut.mutate({ tx: x, ty: y, tmode: "fitted", popt: pointPopt });
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pointPopt]);

  // ── Refit with optional rigid constraints ─────────────────────────────
  const refitMut = useMutation({
    mutationFn: () => {
      let initial_params: number[] | undefined;
      if (adjustments.length > 0) {
        initial_params = [];
        for (const a of adjustments) {
          initial_params.push(a.amplitude, a.position, a.width, 0);
        }
        initial_params.push(baseline);
      }

      let rigid_constraints: Record<string, unknown> | undefined;
      if (useRigid && constraints.length > 0) {
        rigid_constraints = {};
        for (let i = 0; i < constraints.length; i++) {
          rigid_constraints[String(i)] = constraints[i];
        }
      }

      return refitPoint({
        x,
        y,
        num_peaks: numPeaks,
        method: fitMethod,
        initial_params,
        use_rigid_constraints: useRigid,
        rigid_constraints,
      });
    },
    onSuccess: (r) => {
      setPointPopt(r.popt);
      setPointRsq(r.r_squared ?? null);
      if (r.peaks) {
        setAdjustments(
          r.peaks.map((pk: any) => ({
            amplitude: pk.amplitude ?? 0,
            position: pk.position ?? 0,
            width: pk.sigma ?? (pk.fwhm ? pk.fwhm / 2 : 5),
          })),
        );
      }
      if (r.popt.length > 0) setBaseline(r.popt[r.popt.length - 1]);
      // Atomic update: push the new `map_results_version` echoed by the
      // refit response directly into the ["map","results"] cache so
      // HeatmapPanel/SurfacePanel see the key change instantly and fire
      // a fresh fetch without waiting on an async refetch round-trip.
      if (typeof r.map_results_version === "number") {
        qc.setQueryData(["map", "results"], (prev: any) =>
          prev ? { ...prev, map_results_version: r.map_results_version } : prev,
        );
      }
      qc.removeQueries({ queryKey: ["viz", "heatmap-plot"] });
      qc.removeQueries({ queryKey: ["viz", "surface-plot"] });
      qc.refetchQueries({ queryKey: ["map", "results"] });
      qc.invalidateQueries({ queryKey: ["map"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
      viewMut.mutate({ tx: x, ty: y, tmode: "fitted", popt: r.popt });
    },
    onError: (err: any) => {
      toast.error(`Refit failed: ${err?.response?.data?.detail ?? err?.message ?? "Error"}`);
    },
  });

  // ── Revert to original map fit ────────────────────────────────────────
  const revertMut = useMutation({
    mutationFn: () => revertPoint(x, y),
    onSuccess: (r) => {
      setIsRefitted(false);
      setOriginalParams(null);
      loadPoint(x, y);
      if (typeof r.map_results_version === "number") {
        qc.setQueryData(["map", "results"], (prev: any) =>
          prev ? { ...prev, map_results_version: r.map_results_version } : prev,
        );
      }
      qc.removeQueries({ queryKey: ["viz", "heatmap-plot"] });
      qc.removeQueries({ queryKey: ["viz", "surface-plot"] });
      qc.refetchQueries({ queryKey: ["map", "results"] });
      qc.invalidateQueries({ queryKey: ["map"] });
    },
    onError: (err: any) => {
      toast.error(err?.response?.data?.detail ?? "Revert failed");
    },
  });

  const updateAdj = (i: number, field: keyof PeakAdjustment, value: number) => {
    setAdjustments((prev) => {
      const next = [...prev];
      next[i] = { ...next[i], [field]: value };
      return next;
    });
  };

  const updateConstraint = (i: number, field: keyof PeakConstraint, idx: 0 | 1, value: number) => {
    setConstraints((prev) => {
      const next = [...prev];
      const tuple = [...next[i][field]] as [number, number];
      tuple[idx] = value;
      next[i] = { ...next[i], [field]: tuple };
      return next;
    });
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Spectrum at point</CardTitle>
        <CardDescription>
          Click a pixel on the heatmap or enter coordinates. View the actual fit, adjust parameters, and refit.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Coordinates + buttons */}
        <div className="grid gap-3 md:grid-cols-4 items-end">
          <div>
            <Label className="text-xs">X</Label>
            <NumberInput value={x} onChange={setX} step={0.1} precision={1} />
          </div>
          <div>
            <Label className="text-xs">Y</Label>
            <NumberInput value={y} onChange={setY} step={0.1} precision={1} />
          </div>
          <div className="md:col-span-2 flex gap-2">
            <Button
              onClick={() => loadPoint(x, y)}
              disabled={viewMut.isPending || loadPointParams.isPending}
              className="flex-1"
            >
              <Eye className="mr-1.5 h-3.5 w-3.5" />
              {loadPointParams.isPending ? "Loading…" : "View spectrum"}
            </Button>
            <Button variant="outline" onClick={() => refitMut.mutate()} disabled={refitMut.isPending}>
              <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              {refitMut.isPending ? "Fitting…" : "Refit"}
            </Button>
          </div>
        </div>

        {/* R² indicator */}
        {pointRsq !== null && (
          <div className="flex items-center gap-4 rounded-md bg-muted/30 px-3 py-2 text-sm">
            <span>
              Fit at ({x}, {y}): <strong className="font-mono">R² = {pointRsq.toFixed(4)}</strong>
            </span>
          </div>
        )}

        {/* Refitted banner */}
        {isRefitted && (
          <div className="flex items-center justify-between rounded-md border border-amber-400 bg-amber-50 dark:bg-amber-900/20 px-3 py-2 text-sm">
            <span className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-500" />
              <span>
                Manually refitted
                {originalParams?.refit_count ? ` (${originalParams.refit_count}×)` : ""}
                {originalParams?.r_squared != null && (
                  <span className="text-muted-foreground ml-1">
                    — original R² = {originalParams.r_squared.toFixed(4)}
                  </span>
                )}
              </span>
            </span>
            <Button
              size="sm"
              variant="outline"
              onClick={() => revertMut.mutate()}
              disabled={revertMut.isPending}
            >
              <Undo2 className="mr-1 h-3.5 w-3.5" />
              {revertMut.isPending ? "Reverting…" : "Revert to original"}
            </Button>
          </div>
        )}

        {/* Parameter adjustments + rigid constraints */}
        <details
          className="rounded-md border bg-muted/20 p-3"
          open={showAdjustments}
          onToggle={(e) => setShowAdjustments((e.target as HTMLDetailsElement).open)}
        >
          <summary className="cursor-pointer text-sm font-medium flex items-center gap-2">
            <Settings2 className="h-3.5 w-3.5" />
            Adjust parameters before refit
            {adjustments.length > 0 && (
              <span className="text-xs text-muted-foreground ml-2">(from this point's fit)</span>
            )}
          </summary>
          {showAdjustments && adjustments.length > 0 && (
            <div className="mt-3 space-y-3">
              {adjustments.map((a, i) => (
                <div key={i} className="rounded-md border bg-background p-2 space-y-2">
                  <p className="text-xs font-semibold text-muted-foreground">Peak {i + 1}</p>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <Label className="text-xs">Amplitude</Label>
                      <NumberInput value={a.amplitude} onChange={(v) => updateAdj(i, "amplitude", v)} min={0} />
                    </div>
                    <div>
                      <Label className="text-xs">Position (cm⁻¹)</Label>
                      <NumberInput value={a.position} onChange={(v) => updateAdj(i, "position", v)} />
                    </div>
                    <div>
                      <Label className="text-xs">Width (σ)</Label>
                      <NumberInput value={a.width} onChange={(v) => updateAdj(i, "width", v)} min={0.1} />
                    </div>
                  </div>
                  {useRigid && constraints[i] && (
                    <div className="grid grid-cols-3 gap-2 pt-1 border-t border-dashed">
                      <div className="flex gap-1">
                        <NumberInput value={constraints[i].amplitude[0]} onChange={(v) => updateConstraint(i, "amplitude", 0, v)} className="text-xs" />
                        <NumberInput value={constraints[i].amplitude[1]} onChange={(v) => updateConstraint(i, "amplitude", 1, v)} className="text-xs" />
                      </div>
                      <div className="flex gap-1">
                        <NumberInput value={constraints[i].position[0]} onChange={(v) => updateConstraint(i, "position", 0, v)} className="text-xs" />
                        <NumberInput value={constraints[i].position[1]} onChange={(v) => updateConstraint(i, "position", 1, v)} className="text-xs" />
                      </div>
                      <div className="flex gap-1">
                        <NumberInput value={constraints[i].width[0]} onChange={(v) => updateConstraint(i, "width", 0, v)} className="text-xs" />
                        <NumberInput value={constraints[i].width[1]} onChange={(v) => updateConstraint(i, "width", 1, v)} className="text-xs" />
                      </div>
                    </div>
                  )}
                </div>
              ))}

              <div className="grid grid-cols-2 gap-3 items-end">
                <div>
                  <Label className="text-xs">Global baseline</Label>
                  <NumberInput value={baseline} onChange={setBaseline} step={0.1} precision={2} />
                </div>
                <div className="flex items-center gap-2">
                  <Checkbox checked={useRigid} onCheckedChange={(v) => setUseRigid(v === true)} />
                  <Label className="font-normal text-xs flex items-center gap-1">
                    <Lock className="h-3 w-3" /> Rigid constraints
                  </Label>
                </div>
              </div>

              <p className="text-xs text-muted-foreground">
                {useRigid
                  ? "Min/max bounds are shown below each parameter. The optimizer cannot exceed them."
                  : "Enable rigid constraints to set min/max bounds on each parameter."}
              </p>
            </div>
          )}
        </details>

        {/* Spectrum view */}
        <Tabs
          value={mode}
          onValueChange={(v) => {
            const m = v as typeof mode;
            setMode(m);
            viewMut.mutate({
              tx: x,
              ty: y,
              tmode: m,
              popt: m === "fitted" ? pointPopt ?? undefined : undefined,
            });
          }}
        >
          <TabsList>
            <TabsTrigger value="original">Original</TabsTrigger>
            <TabsTrigger value="processed">Processed</TabsTrigger>
            <TabsTrigger value="fitted">Fitted</TabsTrigger>
          </TabsList>
          <TabsContent value={mode}>
            <PlotlyChart figure={plot} height={460} />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}
