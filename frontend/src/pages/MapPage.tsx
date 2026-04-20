import { useState, useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Grid3x3, Play, CheckCircle2, Loader2 } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Checkbox } from "@/components/ui/checkbox";
import { Progress } from "@/components/ui/progress";
import { PageHead } from "@/components/ui/PageHead";
import { EmptyState } from "@/components/common/EmptyState";

import { HeatmapPanel } from "@/components/map/HeatmapPanel";
import { SurfacePanel } from "@/components/map/SurfacePanel";
import { ProfileCutTool } from "@/components/map/ProfileCutTool";
import { RefitSheet } from "@/components/map/RefitSheet";
import { MapExportPanel } from "@/components/map/MapExportPanel";
import { PeakShapeCard } from "@/components/fit/PeakShapeCard";

import { useAppStore } from "@/store/appStore";
import { useUiStore } from "@/store/uiStore";
import { getDataInfo } from "@/api/data";
import { startMapAnalysis, getMapStatus, getMapResults } from "@/api/map";
import type { FitMethod } from "@/types/api";
import { toast } from "sonner";

export function MapPage() {
  const qc = useQueryClient();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });

  const bgApplied = useAppStore((s) => s.backgroundApplied);
  const bgParams = useAppStore((s) => s.backgroundParams);
  const excluded = useAppStore((s) => s.excludedRegions);
  const cropRange = useAppStore((s) => s.cropRange);
  const numPeaks = useAppStore((s) => s.numPeaks);
  const fitMethod = useAppStore((s) => s.fitMethod);
  const peakShape = useAppStore((s) => s.peakShape);
  const setPeakShape = useAppStore((s) => s.setPeakShape);
  const useRigid = useAppStore((s) => s.useRigidConstraints);
  const rigidConstraints = useAppStore((s) => s.rigidConstraints);

  const rawActiveTab = useUiStore((s) => s.mapActiveTab);
  const setActiveTab = useUiStore((s) => s.setMapActiveTab);
  // Guard against stale "spectrum" tab value from previous session
  const activeTab = (rawActiveTab === "spectrum" || rawActiveTab === "custom") ? "heatmap" : rawActiveTab;

  const [useReference, setUseReference] = useState(true);
  const jobId = useUiStore((s) => s.mapJobId);
  const setMapJob = useUiStore((s) => s.setMapJob);
  const [selectedPoint, setSelectedPoint] = useState<{ x: number; y: number } | null>(null);
  const [sheetOpen, setSheetOpen] = useState(false);

  const startMut = useMutation({
    mutationFn: () =>
      startMapAnalysis({
        num_peaks: numPeaks,
        method: fitMethod as FitMethod,
        peak_shape: peakShape,
        use_reference_point: useReference,
        background_params: bgApplied ? (bgParams as any) : undefined,
        excluded_regions: excluded,
        crop_min: cropRange[0] ?? undefined,
        crop_max: cropRange[1] ?? undefined,
        use_rigid_constraints: useRigid,
        rigid_constraints: useRigid ? (rigidConstraints as any) : undefined,
      }),
    onSuccess: (r) => {
      setMapJob(r.job_id, true, 0);
    },
  });

  const { data: statusData } = useQuery({
    queryKey: ["map", "status", jobId],
    queryFn: () => getMapStatus(jobId!),
    enabled: !!jobId,
    refetchInterval: (query) => {
      const d = query.state.data;
      if (!d) return 2000;
      return d.status === "running" ? 2000 : false;
    },
  });

  // Sync progress to global store for the floating widget
  useEffect(() => {
    if (statusData?.status === "running") {
      setMapJob(jobId, true, statusData.progress ?? 0);
    }
  }, [statusData?.progress, statusData?.status, jobId, setMapJob]);

  useEffect(() => {
    if (statusData?.status === "completed") {
      setMapJob(null, false, 0);
      qc.invalidateQueries({ queryKey: ["map"] });
      qc.invalidateQueries({ queryKey: ["viz"] });
      qc.invalidateQueries({ queryKey: ["data", "info"] });
    }
    if (statusData?.status === "error") {
      toast.error(statusData.message ?? "Map analysis failed");
      setMapJob(null, false, 0);
    }
  }, [statusData?.status, statusData?.message, qc, setMapJob]);

  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
    enabled: statusData?.status === "completed" || (!jobId && !!info?.has_map_results),
    retry: false,
  });

  // Gate: map analysis requires 2D spatial data
  if (info?.loaded && info.data_mode && info.data_mode !== "map") {
    return (
      <EmptyState
        icon={Grid3x3}
        title="Map analysis not available"
        description={
          info.data_mode === "single"
            ? "Your dataset is a single spectrum. Map analysis requires 2D spatial data (x, y coordinates). You can use the Background, Crop, and Peak Fit pages instead."
            : "Your dataset is a spectrum collection without spatial coordinates. Map analysis requires 2D spatial data (x, y coordinates). You can use the Background, Crop, and Peak Fit pages for individual spectra."
        }
      />
    );
  }

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Grid3x3}
        title="Load a dataset first"
        description="Map analysis requires a loaded spectroscopy map."
      />
    );
  }

  const running = statusData?.status === "running" || startMut.isPending;
  const hasResults = !!mapResults?.available_parameters?.length;

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 05 · Spatial"
        title="Map analysis"
        desc="Fit every spectrum of the loaded Raman map using the parameters configured in the Fit page."
        actions={
          hasResults ? (
            <span className="chip ok">
              <CheckCircle2 className="h-3 w-3" /> {mapResults?.num_points ?? 0} pts · {mapResults?.available_parameters?.length ?? 0} params
            </span>
          ) : undefined
        }
      />
        <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Run fit on full map</CardTitle>
            <CardDescription>
              Uses the current background, crop, fit method, peak shape, and rigid constraints.
              PeakTracker propagation is enabled by default for robust cross-map convergence.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex items-center gap-2">
              <Checkbox
                id="use-ref"
                checked={useReference}
                onCheckedChange={(v) => setUseReference(v === true)}
              />
              <Label htmlFor="use-ref" className="font-normal">
                Use reference point propagation (recommended)
              </Label>
            </div>
            <div className="flex items-center gap-3">
              <Button size="lg" className={!hasResults && !running ? "guide-glow" : ""} onClick={() => startMut.mutate()} disabled={running}>
                {running ? (
                  <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Running…</>
                ) : (
                  <><Play className="mr-2 h-4 w-4" /> Apply fit to entire map</>
                )}
              </Button>
              {hasResults && (
                <div className="flex items-center gap-1.5 rounded-md bg-green-500/10 px-2.5 py-1 text-xs text-green-700 dark:text-green-300">
                  <CheckCircle2 className="h-3 w-3" />
                  {mapResults.num_points} points · {mapResults.available_parameters.length} parameters
                </div>
              )}
            </div>
            {running && (
              <div
                className="relative overflow-hidden space-y-3 slide-up"
                style={{
                  border: "1px solid color-mix(in oklch, var(--accent) 45%, var(--line))",
                  background: "color-mix(in oklch, var(--accent) 8%, var(--bg-elev))",
                  borderRadius: "var(--radius-md)",
                  padding: 16,
                }}
              >
                <div className="laser-line pulse" style={{ top: 0 }} />
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Loader2 className="h-4 w-4 animate-spin" style={{ color: "var(--accent-ink)" }} />
                    <span className="eyebrow" style={{ color: "var(--accent-ink)" }}>
                      Map analysis in progress
                    </span>
                  </div>
                  <span className="num" style={{ fontSize: 20, color: "var(--accent-ink)", letterSpacing: "-0.01em" }}>
                    {((statusData?.progress ?? 0) * 100).toFixed(0)}%
                  </span>
                </div>
                <div style={{ height: 4, borderRadius: 2, background: "var(--bg-sunken)", overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${(statusData?.progress ?? 0) * 100}%`,
                      height: "100%",
                      background: "var(--accent)",
                      boxShadow: "0 0 12px var(--glow-a)",
                      transition: "width 600ms var(--ease)",
                    }}
                  />
                </div>
                <p className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
                  {statusData?.message || "Processing spectra across the map…"}
                </p>
              </div>
            )}
          </CardContent>
        </Card>

        <PeakShapeCard value={peakShape} onChange={setPeakShape} />
        </div>

        {hasResults && (
          <Tabs value={activeTab} onValueChange={setActiveTab}>
            <TabsList className="grid w-full grid-cols-4">
              <TabsTrigger value="heatmap">2D Heatmap</TabsTrigger>
              <TabsTrigger value="surface">3D Surface</TabsTrigger>
              <TabsTrigger value="profile">Profile cut</TabsTrigger>
              <TabsTrigger value="export">Export</TabsTrigger>
            </TabsList>
            <TabsContent value="heatmap">
              <HeatmapPanel
                parameters={mapResults.available_parameters}
                onPointClick={(pt) => {
                  setSelectedPoint(pt);
                  setSheetOpen(true);
                }}
              />
            </TabsContent>
            <TabsContent value="surface">
              <SurfacePanel parameters={mapResults.available_parameters} />
            </TabsContent>
            <TabsContent value="profile">
              <ProfileCutTool parameters={mapResults.available_parameters} />
            </TabsContent>
            <TabsContent value="export">
              <MapExportPanel parameters={mapResults.available_parameters} />
            </TabsContent>
          </Tabs>
        )}

      <RefitSheet
        open={sheetOpen}
        onOpenChange={setSheetOpen}
        selectedPoint={selectedPoint}
      />
    </div>
  );
}
