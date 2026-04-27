import { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Settings2, RefreshCw, Lock, AlertTriangle, Undo2, Loader2, X } from "lucide-react";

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

interface PeakAdj { amplitude: number; position: number; width: number; }
interface PeakCon { amplitude: [number, number]; position: [number, number]; width: [number, number]; }

interface RefitSheetProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  selectedPoint: { x: number; y: number } | null;
}

export function RefitSheet({ open, onOpenChange, selectedPoint }: RefitSheetProps) {
  const [mode, setMode] = useState<"original" | "processed" | "fitted">("fitted");
  const [plot, setPlot] = useState<PlotlyJSON | null>(null);
  const [adjustments, setAdjustments] = useState<PeakAdj[]>([]);
  const [showAdj, setShowAdj] = useState(false);
  const [baseline, setBaseline] = useState(0);
  const [pointPopt, setPointPopt] = useState<number[] | null>(null);
  const [pointRsq, setPointRsq] = useState<number | null>(null);
  const [useRigid, setUseRigid] = useState(false);
  const [constraints, setConstraints] = useState<PeakCon[]>([]);
  const [isRefitted, setIsRefitted] = useState(false);
  const [originalParams, setOriginalParams] = useState<Record<string, number> | null>(null);

  const qc = useQueryClient();
  const numPeaks = useAppStore((s) => s.numPeaks);
  const fitMethod = useAppStore((s) => s.fitMethod);
  const peakShape = useAppStore((s) => s.peakShape);

  const x = selectedPoint?.x ?? 0;
  const y = selectedPoint?.y ?? 0;

  const viewMut = useMutation({
    mutationFn: (p: { tmode: string; popt?: number[] }) =>
      getFittedSpectrumPlot({
        x, y, num_peaks: numPeaks,
        mode: p.tmode as any,
        popt_override: p.tmode === "fitted" ? p.popt : undefined,
      }),
    onSuccess: (r) => setPlot(r),
  });

  const loadParams = useMutation({
    mutationFn: () => getPointParams(x, y),
    onSuccess: (r) => {
      setPointPopt(r.popt);
      setPointRsq(r.r_squared);
      setAdjustments(r.peaks.map((pk) => ({ amplitude: pk.amplitude, position: pk.position, width: pk.sigma })));
      setConstraints(r.peaks.map((pk) => ({
        amplitude: [0, pk.amplitude * 2] as [number, number],
        position: [pk.position - 15, pk.position + 15] as [number, number],
        width: [Math.max(0.1, pk.sigma * 0.3), pk.sigma * 3] as [number, number],
      })));
      if (r.popt.length > 0) setBaseline(r.popt[r.popt.length - 1]);
      setIsRefitted(r.refitted ?? false);
      setOriginalParams(r.original ?? null);
      viewMut.mutate({ tmode: "fitted", popt: r.popt });
    },
  });

  const prevKey = useRef("");
  useEffect(() => {
    if (!open || !selectedPoint) return;
    const key = `${selectedPoint.x},${selectedPoint.y}`;
    if (key !== prevKey.current) {
      prevKey.current = key;
      loadParams.mutate();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, selectedPoint]);

  useEffect(() => {
    if (pointPopt && mode === "fitted") viewMut.mutate({ tmode: "fitted", popt: pointPopt });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pointPopt]);

  const refitMut = useMutation({
    mutationFn: () => {
      const ip = adjustments.length > 0
        ? [...adjustments.flatMap((a) => [a.amplitude, a.position, a.width, 0]), baseline]
        : undefined;
      let rc: Record<string, unknown> | undefined;
      if (useRigid && constraints.length > 0) {
        rc = {};
        for (let i = 0; i < constraints.length; i++) rc[String(i)] = constraints[i];
      }
      return refitPoint({ x, y, num_peaks: numPeaks, method: fitMethod, peak_shape: peakShape, initial_params: ip, use_rigid_constraints: useRigid, rigid_constraints: rc });
    },
    onSuccess: async (r) => {
      setPointPopt(r.popt);
      setPointRsq(r.r_squared ?? null);
      setIsRefitted(true);
      if (r.peaks) setAdjustments(r.peaks.map((pk: any) => ({ amplitude: pk.amplitude ?? 0, position: pk.position ?? 0, width: pk.sigma ?? (pk.fwhm ? pk.fwhm / 2 : 5) })));
      if (r.popt.length > 0) setBaseline(r.popt[r.popt.length - 1]);
      // Atomic cache update path (no race with async refetch):
      //  1. Push the NEW `map_results_version` echoed by the refit response
      //     directly into the ["map","results"] cache. This guarantees
      //     `mapVersion` in HeatmapPanel/SurfacePanel changes RIGHT NOW,
      //     which changes the query key, which forces React Query to fire
      //     a fresh fetch of the heatmap plot.
      //  2. Drop stale viz plot caches so the new fetch hits the server
      //     instead of showing a placeholder copy.
      //  3. Refetch ["map","results"] anyway as belt-and-suspenders — if
      //     any other consumer subscribes to map-level metadata, it stays
      //     consistent.
      if (typeof r.map_results_version === "number") {
        qc.setQueryData(["map", "results"], (prev: any) =>
          prev ? { ...prev, map_results_version: r.map_results_version } : prev,
        );
      }
      qc.removeQueries({ queryKey: ["viz", "heatmap-plot"] });
      qc.removeQueries({ queryKey: ["viz", "surface-plot"] });
      qc.refetchQueries({ queryKey: ["map", "results"] });
      qc.invalidateQueries({ queryKey: ["map"] });
      viewMut.mutate({ tmode: "fitted", popt: r.popt });
    },
    onError: (err: any) => toast.error(err?.response?.data?.detail ?? "Refit failed"),
  });

  const revertMut = useMutation({
    mutationFn: () => revertPoint(x, y),
    onSuccess: (r) => {
      setIsRefitted(false);
      setOriginalParams(null);
      loadParams.mutate();
      // Same atomic-update pattern as refit.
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
    onError: (err: any) => toast.error(err?.response?.data?.detail ?? "Revert failed"),
  });

  const updateAdj = (i: number, f: keyof PeakAdj, v: number) => setAdjustments((p) => { const n = [...p]; n[i] = { ...n[i], [f]: v }; return n; });
  const updateCon = (i: number, f: keyof PeakCon, idx: 0 | 1, v: number) => setConstraints((p) => { const n = [...p]; const t = [...n[i][f]] as [number, number]; t[idx] = v; n[i] = { ...n[i], [f]: t }; return n; });

  if (!open) return null;

  return (
    <>
      {/* Invisible backdrop — click outside to close */}
      <div className="fixed inset-0 z-50" onClick={() => onOpenChange(false)} />

      {/* Centered dialog with zoom animation */}
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 pointer-events-none">
        <div
          className="pointer-events-auto w-full max-w-3xl max-h-[90vh] rounded-xl border bg-background shadow-2xl animate-zoom-in flex flex-col"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="flex items-center justify-between px-6 py-4 border-b shrink-0">
            <div>
              <h2 className="text-lg font-semibold">
                Spectrum at ({x.toFixed(1)}, {y.toFixed(1)})
              </h2>
              <p className="text-sm text-muted-foreground">
                View the fit, adjust parameters, and refit. Changes update the heatmap.
              </p>
            </div>
            <div className="flex items-center gap-2">
              {pointRsq !== null && (
                <span className="rounded-md bg-muted px-3 py-1 text-sm font-mono">
                  R² = {pointRsq.toFixed(4)}
                </span>
              )}
              <Button size="sm" onClick={() => refitMut.mutate()} disabled={refitMut.isPending}>
                {refitMut.isPending ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
                <span className="ml-1.5">Refit</span>
              </Button>
              <button onClick={() => onOpenChange(false)} className="rounded-md p-1.5 hover:bg-muted transition-colors">
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Scrollable body */}
          <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
            {/* Refitted banner */}
            {isRefitted && (
              <div className="flex items-center justify-between rounded-md border border-amber-400 bg-amber-50 dark:bg-amber-900/20 px-3 py-2 text-sm">
                <span className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-amber-500" />
                  Manually refitted
                  {originalParams?.r_squared != null && (
                    <span className="text-muted-foreground">— original R² = {originalParams.r_squared.toFixed(4)}</span>
                  )}
                </span>
                <Button size="sm" variant="outline" onClick={() => revertMut.mutate()} disabled={revertMut.isPending}>
                  <Undo2 className="mr-1 h-3.5 w-3.5" />
                  {revertMut.isPending ? "Reverting…" : "Revert"}
                </Button>
              </div>
            )}

            {/* Spectrum tabs + chart */}
            <Tabs value={mode} onValueChange={(v) => { const m = v as typeof mode; setMode(m); viewMut.mutate({ tmode: m, popt: m === "fitted" ? pointPopt ?? undefined : undefined }); }}>
              <TabsList>
                <TabsTrigger value="original">Original</TabsTrigger>
                <TabsTrigger value="processed">Processed</TabsTrigger>
                <TabsTrigger value="fitted">Fitted</TabsTrigger>
              </TabsList>
              <TabsContent value={mode}>
                <PlotlyChart
                  figure={plot ? {
                    ...plot,
                    layout: {
                      ...(plot.layout ?? {}),
                      margin: { l: 50, r: 10, t: 30, b: 40 },
                      height: 280,
                      showlegend: true,
                      legend: { x: 1, y: 1, xanchor: "right", font: { size: 10 } },
                    },
                  } as any : plot}
                  height={280}
                  loading={viewMut.isPending || loadParams.isPending}
                />
              </TabsContent>
            </Tabs>

            <div className="border-t" />

            {/* Parameter adjustments */}
            <details
              className="rounded-md border bg-muted/20 p-3"
              open={showAdj}
              onToggle={(e) => {
                const isOpen = (e.target as HTMLDetailsElement).open;
                setShowAdj(isOpen);
                if (isOpen) setTimeout(() => (e.target as HTMLElement).scrollIntoView({ behavior: "smooth", block: "nearest" }), 100);
              }}
            >
              <summary className="cursor-pointer text-sm font-medium flex items-center gap-2">
                <Settings2 className="h-3.5 w-3.5" /> Adjust parameters
                {adjustments.length > 0 && <span className="text-xs text-muted-foreground">(from this point)</span>}
              </summary>
              {showAdj && adjustments.length > 0 && (
                <div className="mt-3 space-y-3">
                  {adjustments.map((a, i) => (
                    <div key={i} className="rounded-md border bg-background p-2 space-y-2">
                      <p className="text-xs font-semibold text-muted-foreground">Peak {i + 1}</p>
                      <div className="grid grid-cols-3 gap-2">
                        <div>
                          <Label className="text-xs">Amp</Label>
                          <NumberInput value={Math.round(a.amplitude * 100) / 100} onChange={(v) => updateAdj(i, "amplitude", v)} min={0} />
                          {useRigid && constraints[i] && (
                            <div className="flex gap-1 mt-1">
                              <NumberInput value={Math.round(constraints[i].amplitude[0])} onChange={(v) => updateCon(i, "amplitude", 0, v)} className="text-xs h-7" />
                              <NumberInput value={Math.round(constraints[i].amplitude[1])} onChange={(v) => updateCon(i, "amplitude", 1, v)} className="text-xs h-7" />
                            </div>
                          )}
                        </div>
                        <div>
                          <Label className="text-xs">Pos (cm⁻¹)</Label>
                          <NumberInput value={Math.round(a.position * 10) / 10} onChange={(v) => updateAdj(i, "position", v)} />
                          {useRigid && constraints[i] && (
                            <div className="flex gap-1 mt-1">
                              <NumberInput value={Math.round(constraints[i].position[0] * 10) / 10} onChange={(v) => updateCon(i, "position", 0, v)} className="text-xs h-7" />
                              <NumberInput value={Math.round(constraints[i].position[1] * 10) / 10} onChange={(v) => updateCon(i, "position", 1, v)} className="text-xs h-7" />
                            </div>
                          )}
                        </div>
                        <div>
                          <Label className="text-xs">Width (σ)</Label>
                          <NumberInput value={Math.round(a.width * 10) / 10} onChange={(v) => updateAdj(i, "width", v)} min={0.1} />
                          {useRigid && constraints[i] && (
                            <div className="flex gap-1 mt-1">
                              <NumberInput value={Math.round(constraints[i].width[0] * 10) / 10} onChange={(v) => updateCon(i, "width", 0, v)} className="text-xs h-7" />
                              <NumberInput value={Math.round(constraints[i].width[1] * 10) / 10} onChange={(v) => updateCon(i, "width", 1, v)} className="text-xs h-7" />
                            </div>
                          )}
                        </div>
                      </div>
                    </div>
                  ))}
                  <div className="grid grid-cols-2 gap-3 items-end">
                    <div><Label className="text-xs">Baseline</Label><NumberInput value={baseline} onChange={setBaseline} step={0.1} precision={2} /></div>
                    <div className="flex items-center gap-2">
                      <Checkbox checked={useRigid} onCheckedChange={(v) => setUseRigid(v === true)} />
                      <Label className="font-normal text-xs flex items-center gap-1"><Lock className="h-3 w-3" /> Rigid constraints</Label>
                    </div>
                  </div>
                </div>
              )}
            </details>
          </div>
        </div>
      </div>
    </>
  );
}
