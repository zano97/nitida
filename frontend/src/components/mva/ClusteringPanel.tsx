import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Play, Loader2 } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
// Keep the import path shape the same as other panels for consistency.
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { useAppStore } from "@/store/appStore";
import { runClustering, getFigure, listModels, type MvaCapabilities } from "@/api/mva";
import { useMvaJob } from "./useMvaJob";
import { PointInspector, type InspectorTarget } from "./PointInspector";

const ALGOS: Array<{ v: "kmeans" | "gmm" | "agglomerative" | "hdbscan" | "spectral"; label: string }> = [
  { v: "kmeans", label: "K-means" },
  { v: "gmm", label: "Gaussian Mixture" },
  { v: "agglomerative", label: "Agglomerative" },
  { v: "hdbscan", label: "HDBSCAN" },
  { v: "spectral", label: "Spectral" },
];

export function ClusteringPanel({
  caps,
  dataMode,
}: {
  caps: MvaCapabilities | null;
  dataMode: string;
}) {
  const featureId = useAppStore((s) => s.mva.feature.result_summary?.feature_matrix_id);
  const fmSignature = useAppStore((s) => s.mva.feature.result_summary?.signature);
  const hasXy = useAppStore((s) => s.mva.feature.result_summary?.has_xy ?? false);
  const cl = useAppStore((s) => s.mva.clustering);
  const setCl = useAppStore((s) => s.setMvaClustering);
  const pre = useAppStore((s) => s.mva.preprocessing);
  const unsModelId = useAppStore((s) => s.mva.unsupervised.model_id);

  // Pull the list of existing dimensionality-reduction models so the user
  // can pick ANY of them (PCA, NMF, UMAP, t-SNE, VCA, MCR) as the source
  // for clustering — not just the most recent one.
  const { data: allModels } = useQuery({
    queryKey: ["mva", "models"],
    queryFn: listModels,
    refetchInterval: 2000,
  });

  const reductionModels = useMemo(() => {
    if (!allModels) return [];
    const kinds = new Set(["pca", "nmf", "vca", "mcr_als", "umap", "tsne"]);
    return allModels
      .filter((m) => kinds.has(m.method))
      .filter((m) => !fmSignature || m.feature_matrix_sig === fmSignature)
      .sort((a, b) => b.created_at - a.created_at);
  }, [allModels, fmSignature]);

  // User's explicit model choice from the dropdown. null = auto (use the
  // most-recent model that matches source.kind, or the last unsupervised).
  const [sourceModelIdOverride, setSourceModelIdOverride] = useState<string | null>(null);
  // Reset the override when the feature matrix changes.
  useEffect(() => setSourceModelIdOverride(null), [fmSignature]);

  // "pca" in the UI covers any score-space reduction (PCA/NMF/VCA/MCR).
  const methodForKind: Record<string, string[]> = {
    pca: ["pca", "nmf", "vca", "mcr_als"],
    umap: ["umap"],
    tsne: ["tsne"],
  };
  const resolvedSourceId = (() => {
    if (cl.source.kind === "X") return undefined;
    if (sourceModelIdOverride) return sourceModelIdOverride;
    const wanted = methodForKind[cl.source.kind] ?? [];
    const hit = reductionModels.find((m) => wanted.includes(m.method));
    return hit?.model_id ?? unsModelId ?? undefined;
  })();

  const runMut = useMutation({
    mutationFn: () =>
      runClustering({
        feature_matrix_id: featureId!,
        preprocessing: pre,
        algorithm: cl.algorithm,
        source_kind: cl.source.kind,
        source_model_id: resolvedSourceId,
        n_dims: cl.source.n_dims ?? undefined,
        k: cl.k,
        kmeans_n_init: cl.kmeans.n_init,
        gmm_covariance_type: cl.gmm.covariance_type,
        agglomerative_linkage: cl.agglomerative.linkage,
        agglomerative_metric: cl.agglomerative.metric,
        hdbscan_min_cluster_size: cl.hdbscan.min_cluster_size,
        hdbscan_min_samples: cl.hdbscan.min_samples,
        hdbscan_metric: cl.hdbscan.metric,
        spectral_affinity: cl.spectral.affinity,
        spectral_n_neighbors: cl.spectral.n_neighbors,
        k_sweep_enabled: cl.k_sweep.enabled,
        k_min: cl.k_sweep.k_min,
        k_max: cl.k_sweep.k_max,
        random_state: cl.random_state,
      }),
    onSuccess: (r) => setCl({ active_job_id: r.job_id, model_id: null }),
  });
  const job = useMvaJob(cl.active_job_id);
  useEffect(() => {
    if (job.status?.status === "completed" && job.status.result) {
      setCl({ model_id: (job.status.result as any).model_id, active_job_id: null });
    }
    if (job.status?.status === "error") setCl({ active_job_id: null });
  }, [job.status?.status]);

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">4. Clustering</CardTitle>
          <CardDescription>
            Cluster on the raw feature matrix or on a previously-computed PCA/UMAP/t-SNE embedding.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <Label className="text-xs">Input source</Label>
              <Select
                value={cl.source.kind}
                onValueChange={(v) => {
                  setCl({ source: { kind: v as any } });
                  setSourceModelIdOverride(null);
                }}
              >
                <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="X">Feature matrix X</SelectItem>
                  <SelectItem value="pca" disabled={reductionModels.length === 0}>Reduction model (PCA/NMF/VCA/MCR scores)</SelectItem>
                  <SelectItem value="umap" disabled={!reductionModels.some((m) => m.method === "umap")}>Embedding (UMAP)</SelectItem>
                  <SelectItem value="tsne" disabled={!reductionModels.some((m) => m.method === "tsne")}>Embedding (t-SNE)</SelectItem>
                </SelectContent>
              </Select>

              {/* Specific model picker (only when not using raw X). */}
              {cl.source.kind !== "X" && (
                <div className="mt-2">
                  <Label className="text-[11px]">Which model</Label>
                  <Select
                    value={resolvedSourceId ?? ""}
                    onValueChange={(v) => setSourceModelIdOverride(v || null)}
                  >
                    <SelectTrigger className="mt-1 h-8 text-xs"><SelectValue placeholder="(auto — most recent)" /></SelectTrigger>
                    <SelectContent>
                      {reductionModels.length === 0 && (
                        <SelectItem value="__empty__" disabled>No reduction models available</SelectItem>
                      )}
                      {reductionModels.map((m) => (
                        <SelectItem key={m.model_id} value={m.model_id}>
                          {m.method.toUpperCase()} · {m.model_id.slice(0, 8)}… · {new Date(m.created_at * 1000).toLocaleTimeString()}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  {reductionModels.length === 0 && (
                    <p className="mt-1 text-[11px] text-amber-700">
                      Run PCA / NMF / UMAP / t-SNE first to cluster on the reduced space.
                    </p>
                  )}
                </div>
              )}
            </div>
            <div>
              <Label className="text-xs">Algorithm</Label>
              <Select value={cl.algorithm} onValueChange={(v) => setCl({ algorithm: v as any })}>
                <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                <SelectContent>
                  {ALGOS.map((a) => (
                    <SelectItem key={a.v} value={a.v} disabled={a.v === "hdbscan" && !caps?.hdbscan}>
                      {a.label}{a.v === "hdbscan" && !caps?.hdbscan ? " (install hdbscan)" : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {/* Algorithm-specific controls */}
          {cl.algorithm !== "hdbscan" && (
            <div className="grid grid-cols-4 gap-3">
              <LabeledNumber label="Number of clusters k" value={cl.k} onChange={(v) => setCl({ k: v })} min={2} max={30} />
              <div className="col-span-3">
                <Label className="text-xs flex items-center gap-2">
                  <Checkbox
                    checked={cl.k_sweep.enabled}
                    onCheckedChange={(v) => setCl({ k_sweep: { enabled: v === true } })}
                  />
                  Sweep k
                </Label>
                {cl.k_sweep.enabled && (
                  <div className="mt-1 grid grid-cols-2 gap-2">
                    <NumberInput value={cl.k_sweep.k_min} onChange={(v) => setCl({ k_sweep: { k_min: v } })} min={2} max={29} />
                    <NumberInput value={cl.k_sweep.k_max} onChange={(v) => setCl({ k_sweep: { k_max: v } })} min={3} max={30} />
                  </div>
                )}
              </div>
            </div>
          )}

          {cl.algorithm === "hdbscan" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="min_cluster_size" value={cl.hdbscan.min_cluster_size} onChange={(v) => setCl({ hdbscan: { min_cluster_size: v } })} min={2} />
              <LabeledNumber label="min_samples" value={cl.hdbscan.min_samples ?? 0} onChange={(v) => setCl({ hdbscan: { min_samples: v || null } })} />
              <div>
                <Label className="text-xs">Metric</Label>
                <Select value={cl.hdbscan.metric} onValueChange={(v) => setCl({ hdbscan: { metric: v } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="euclidean">Euclidean</SelectItem>
                    <SelectItem value="manhattan">Manhattan</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}

          {cl.algorithm === "agglomerative" && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <Label className="text-xs">Linkage</Label>
                <Select value={cl.agglomerative.linkage} onValueChange={(v) => setCl({ agglomerative: { linkage: v as any } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="ward">Ward</SelectItem>
                    <SelectItem value="average">Average</SelectItem>
                    <SelectItem value="complete">Complete</SelectItem>
                    <SelectItem value="single">Single</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}

          {cl.algorithm === "gmm" && (
            <div>
              <Label className="text-xs">Covariance type</Label>
              <Select value={cl.gmm.covariance_type} onValueChange={(v) => setCl({ gmm: { covariance_type: v as any } })}>
                <SelectTrigger className="mt-1 w-40"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="full">Full</SelectItem>
                  <SelectItem value="tied">Tied</SelectItem>
                  <SelectItem value="diag">Diagonal</SelectItem>
                  <SelectItem value="spherical">Spherical</SelectItem>
                </SelectContent>
              </Select>
            </div>
          )}

          <div className="flex items-center gap-3">
            <Button onClick={() => runMut.mutate()} disabled={!featureId || runMut.isPending || job.isRunning}>
              {(runMut.isPending || job.isRunning) ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" />{job.status?.message ?? "Running…"}</>
              ) : (
                <><Play className="h-4 w-4 mr-2" /> Run {cl.algorithm}</>
              )}
            </Button>
            {!featureId && <p className="text-xs text-muted-foreground">Build a feature matrix first.</p>}
            {job.status?.status === "error" && (
              <p className="text-xs text-destructive">{job.status.error}</p>
            )}
          </div>
        </CardContent>
      </Card>

      {cl.model_id && (
        <ClusteringResults modelId={cl.model_id} hasXy={hasXy} sweepEnabled={cl.k_sweep.enabled} />
      )}
    </div>
  );
}

function LabeledNumber({ label, value, onChange, min, max }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number }) {
  return (
    <div>
      <Label className="text-xs">{label}</Label>
      <NumberInput value={value} onChange={onChange} min={min} max={max} />
    </div>
  );
}

function ClusteringResults({ modelId, hasXy, sweepEnabled }: { modelId: string; hasXy: boolean; sweepEnabled: boolean }) {
  // Spatial map first → it's the "money shot" of any clustering on a Raman
  // map and the user shouldn't have to hunt for it. We keep the tab
  // unconditionally; the backend returns a polite empty figure if the
  // model has no spatial coords (e.g. clustering run on a collection).
  const views: { key: string; label: string; kind: "heatmap" | "scatter" | "lines" }[] = [
    { key: "spatial_map", label: "Spatial map (clusters)", kind: "heatmap" as const },
    { key: "source_scatter", label: "Reduced space (coloured)", kind: "scatter" as const },
    { key: "centroid_spectra", label: "Centroid spectra", kind: "lines" as const },
    ...(sweepEnabled ? [{ key: "k_sweep", label: "k sweep", kind: "lines" as const }] : []),
  ];
  const [view, setView] = useState(views[0].key);
  useEffect(() => setView(views[0].key), [modelId]);

  const [target, setTarget] = useState<InspectorTarget>(null);
  useEffect(() => setTarget(null), [modelId]);

  const { data, isFetching } = useQuery({
    queryKey: ["mva", "figure", modelId, view],
    queryFn: () => getFigure(modelId, view),
    retry: false,
  });

  const current = views.find((v) => v.key === view);
  const onPointClick = (() => {
    if (current?.kind === "heatmap") {
      return (pt: { x: number; y: number }) =>
        setTarget({ kind: "xy", modelId, x: pt.x, y: pt.y });
    }
    if (current?.kind === "scatter") {
      return (pt: { x: number; y: number; pointIndex?: number; customdata?: unknown }) => {
        const idx = typeof pt.pointIndex === "number"
          ? pt.pointIndex
          : Array.isArray(pt.customdata) ? (pt.customdata[0] as number) : null;
        if (idx === null) return;
        setTarget({ kind: "marker", modelId, marker: idx });
      };
    }
    return undefined;
  })();

  return (
    <div className="space-y-3">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Results</CardTitle>
          <CardDescription className="text-xs">
            Model id: <span className="font-mono">{modelId.slice(0, 8)}…</span>
            {onPointClick && " · click any pixel on the spatial map to inspect the underlying spectrum."}
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-2">
          <div className="flex gap-2 flex-wrap">
            {views.map((v) => (
              <Button key={v.key} size="sm" variant={view === v.key ? "default" : "outline"} onClick={() => setView(v.key)}>
                {v.label}
              </Button>
            ))}
          </div>
          <PlotlyChart
            figure={data as any}
            height={420}
            loading={isFetching}
            onPointClick={onPointClick}
          />
        </CardContent>
      </Card>
      <PointInspector target={target} onClose={() => setTarget(null)} />
    </div>
  );
}
