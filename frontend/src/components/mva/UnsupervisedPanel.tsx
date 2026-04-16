import { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Play, Loader2 } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { useAppStore } from "@/store/appStore";
import {
  runPCA, runDecomposition, runEmbedding, getFigure,
  type MvaCapabilities,
} from "@/api/mva";
import { useMvaJob } from "./useMvaJob";
import { PointInspector, type InspectorTarget } from "./PointInspector";

const METHODS: Array<{ v: "pca" | "nmf" | "vca" | "mcr" | "umap" | "tsne"; label: string; note?: string }> = [
  { v: "pca",  label: "PCA",        note: "Linear, ubiquitous first pass" },
  { v: "nmf",  label: "NMF",        note: "Non-negative components" },
  { v: "vca",  label: "VCA",        note: "Endmember extraction" },
  { v: "mcr",  label: "MCR-ALS",    note: "Curve resolution" },
  { v: "umap", label: "UMAP",       note: "Nonlinear embedding" },
  { v: "tsne", label: "t-SNE",      note: "Nonlinear embedding" },
];

export function UnsupervisedPanel({
  caps,
  dataMode,
}: {
  caps: MvaCapabilities | null;
  dataMode: string;
}) {
  const featureId = useAppStore((s) => s.mva.feature.result_summary?.feature_matrix_id);
  const hasXy = useAppStore((s) => s.mva.feature.result_summary?.has_xy ?? false);
  const method = useAppStore((s) => s.mva.unsupervised.method);
  const setUns = useAppStore((s) => s.setMvaUnsupervised);
  const pre = useAppStore((s) => s.mva.preprocessing);
  const uns = useAppStore((s) => s.mva.unsupervised);

  const isOptional = (m: string) =>
    (m === "mcr" && !caps?.pymcr) || (m === "umap" && !caps?.umap);

  // Keep the "active" model_id / job_id in sync with the currently selected
  // method so switching tabs restores whatever result was computed for that
  // method (instead of wiping it out).
  useEffect(() => {
    const prevModel = uns.model_ids_by_method?.[method] ?? null;
    const prevJob = uns.active_jobs_by_method?.[method] ?? null;
    if (prevModel !== uns.model_id || prevJob !== uns.active_job_id) {
      setUns({ model_id: prevModel, active_job_id: prevJob });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [method]);

  const _rememberJobStart = (jobId: string) =>
    setUns({
      active_job_id: jobId,
      model_id: null,
      active_jobs_by_method: { ...uns.active_jobs_by_method, [method]: jobId },
      model_ids_by_method: { ...uns.model_ids_by_method, [method]: null },
    });

  const pcaMut = useMutation({
    mutationFn: () =>
      runPCA({
        feature_matrix_id: featureId!,
        preprocessing: pre,
        n_components: uns.pca.n_components,
        svd_solver: uns.pca.svd_solver,
        random_state: uns.random_state,
      }),
    onSuccess: (r) => _rememberJobStart(r.job_id),
  });
  const decompMut = useMutation({
    mutationFn: () =>
      runDecomposition({
        feature_matrix_id: featureId!,
        method: method as "nmf" | "vca" | "mcr",
        preprocessing: pre,
        n_components:
          method === "nmf" ? uns.nmf.n_components : method === "vca" ? uns.vca.n_components : uns.mcr.n_components,
        nmf_init: uns.nmf.init,
        nmf_solver: uns.nmf.solver,
        nmf_beta_loss: uns.nmf.beta_loss,
        nmf_max_iter: uns.nmf.max_iter,
        nmf_alpha_W: uns.nmf.alpha_W,
        nmf_alpha_H: uns.nmf.alpha_H,
        nmf_l1_ratio: uns.nmf.l1_ratio,
        vca_snr_input: uns.vca.snr_input,
        mcr_max_iter: uns.mcr.max_iter,
        mcr_tol_err: uns.mcr.tol_err,
        random_state: uns.random_state,
      }),
    onSuccess: (r) => _rememberJobStart(r.job_id),
  });
  const embMut = useMutation({
    mutationFn: () =>
      runEmbedding({
        feature_matrix_id: featureId!,
        method: method as "umap" | "tsne",
        preprocessing: pre,
        umap_n_neighbors: uns.umap.n_neighbors,
        umap_min_dist: uns.umap.min_dist,
        umap_metric: uns.umap.metric,
        umap_n_components: uns.umap.n_components,
        tsne_perplexity: uns.tsne.perplexity,
        tsne_learning_rate: uns.tsne.learning_rate,
        tsne_init: uns.tsne.init,
        tsne_n_components: uns.tsne.n_components,
        pca_preprocess: method === "tsne" ? uns.tsne.pca_preprocess : uns.umap.pca_preprocess,
        n_pcs: method === "tsne" ? uns.tsne.n_pcs : uns.umap.n_pcs,
        random_state: uns.random_state,
      }),
    onSuccess: (r) => _rememberJobStart(r.job_id),
  });

  const run = () => {
    if (!featureId) return;
    if (method === "pca") pcaMut.mutate();
    else if (method === "umap" || method === "tsne") embMut.mutate();
    else decompMut.mutate();
  };

  const job = useMvaJob(uns.active_job_id);
  useEffect(() => {
    if (job.status?.status === "completed" && job.status.result) {
      const r = job.status.result as { model_id: string };
      setUns({
        model_id: r.model_id,
        active_job_id: null,
        model_ids_by_method: { ...uns.model_ids_by_method, [method]: r.model_id },
        active_jobs_by_method: { ...uns.active_jobs_by_method, [method]: null },
      });
    }
    if (job.status?.status === "error") {
      setUns({
        active_job_id: null,
        active_jobs_by_method: { ...uns.active_jobs_by_method, [method]: null },
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.status?.status]);

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">3. Unsupervised method</CardTitle>
          <CardDescription>
            Pick a method, configure it, and run. Results render below once the job finishes.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-6 gap-2">
            {METHODS.map((m) => {
              const unavailable = isOptional(m.v);
              return (
                <button
                  key={m.v}
                  type="button"
                  disabled={unavailable}
                  className={
                    "rounded-lg border p-2 text-center text-xs transition " +
                    (method === m.v
                      ? "border-primary bg-primary/5"
                      : "border-border hover:bg-muted/40") +
                    (unavailable ? " opacity-40 cursor-not-allowed" : "")
                  }
                  title={unavailable ? `Install ${m.v === "mcr" ? "pymcr" : "umap-learn"} to enable.` : m.note}
                  onClick={() => setUns({ method: m.v })}
                >
                  <div className="font-semibold">{m.label}</div>
                  {m.note && <div className="mt-0.5 text-[10px] text-muted-foreground">{m.note}</div>}
                </button>
              );
            })}
          </div>

          {/* Per-method controls */}
          {method === "pca" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="Components" value={uns.pca.n_components} onChange={(v) => setUns({ pca: { n_components: v } })} min={1} max={50} />
              <div>
                <Label className="text-xs">SVD solver</Label>
                <Select value={uns.pca.svd_solver} onValueChange={(v) => setUns({ pca: { svd_solver: v as any } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">Auto</SelectItem>
                    <SelectItem value="randomized">Randomized</SelectItem>
                    <SelectItem value="full">Full</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <LabeledNumber label="Random state" value={uns.random_state} onChange={(v) => setUns({ random_state: v })} />
            </div>
          )}

          {method === "nmf" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="Components" value={uns.nmf.n_components} onChange={(v) => setUns({ nmf: { n_components: v } })} min={2} max={30} />
              <div>
                <Label className="text-xs">Init</Label>
                <Select value={uns.nmf.init} onValueChange={(v) => setUns({ nmf: { init: v as any } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="nndsvd">NNDSVD</SelectItem>
                    <SelectItem value="random">Random</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs">Beta loss</Label>
                <Select value={uns.nmf.beta_loss} onValueChange={(v) => setUns({ nmf: { beta_loss: v as any } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="frobenius">Frobenius</SelectItem>
                    <SelectItem value="kullback-leibler">Kullback-Leibler</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <LabeledNumber label="Max iter" value={uns.nmf.max_iter} onChange={(v) => setUns({ nmf: { max_iter: v } })} min={50} max={5000} />
            </div>
          )}

          {method === "vca" && (
            <div className="grid grid-cols-2 gap-3">
              <LabeledNumber label="Components (endmembers)" value={uns.vca.n_components} onChange={(v) => setUns({ vca: { n_components: v } })} min={2} max={20} />
              <LabeledNumber label="SNR (dB, optional)" value={uns.vca.snr_input ?? 0} onChange={(v) => setUns({ vca: { snr_input: v || null } })} />
            </div>
          )}

          {method === "mcr" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="Components" value={uns.mcr.n_components} onChange={(v) => setUns({ mcr: { n_components: v } })} min={2} max={20} />
              <LabeledNumber label="Max iter" value={uns.mcr.max_iter} onChange={(v) => setUns({ mcr: { max_iter: v } })} min={10} max={1000} />
              <LabeledNumber label="Tol err" value={uns.mcr.tol_err} step={1e-6} onChange={(v) => setUns({ mcr: { tol_err: v } })} />
            </div>
          )}

          {method === "umap" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="n_neighbors" value={uns.umap.n_neighbors} onChange={(v) => setUns({ umap: { n_neighbors: v } })} min={2} max={200} />
              <LabeledNumber label="min_dist" value={uns.umap.min_dist} step={0.01} onChange={(v) => setUns({ umap: { min_dist: v } })} />
              <LabeledNumber label="Components" value={uns.umap.n_components} onChange={(v) => setUns({ umap: { n_components: (v as 2 | 3) } })} min={2} max={3} />
            </div>
          )}

          {method === "tsne" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="Perplexity" value={uns.tsne.perplexity} onChange={(v) => setUns({ tsne: { perplexity: v } })} min={5} max={100} />
              <LabeledNumber label="Components" value={uns.tsne.n_components} onChange={(v) => setUns({ tsne: { n_components: v as 2 | 3 } })} min={2} max={3} />
              <div>
                <Label className="text-xs">Init</Label>
                <Select value={uns.tsne.init} onValueChange={(v) => setUns({ tsne: { init: v as any } })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="pca">PCA</SelectItem>
                    <SelectItem value="random">Random</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}

          <div className="flex items-center gap-3">
            <Button onClick={run} disabled={!featureId || pcaMut.isPending || decompMut.isPending || embMut.isPending || job.isRunning}>
              {(pcaMut.isPending || decompMut.isPending || embMut.isPending || job.isRunning) ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" />
                  {job.status?.message ?? "Running…"}
                </>
              ) : (
                <><Play className="h-4 w-4 mr-2" /> Run {method.toUpperCase()}</>
              )}
            </Button>
            {!featureId && (
              <p className="text-xs text-muted-foreground">Build a feature matrix first.</p>
            )}
            {job.status?.status === "error" && (
              <p className="text-xs text-destructive">Error: {job.status.error}</p>
            )}
          </div>
        </CardContent>
      </Card>

      {uns.model_id && (
        <UnsupervisedResultsView modelId={uns.model_id} method={method} hasXy={hasXy} />
      )}
    </div>
  );
}

function LabeledNumber({
  label, value, onChange, min, max, step,
}: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number }) {
  return (
    <div>
      <Label className="text-xs">{label}</Label>
      <NumberInput value={value} onChange={onChange} min={min} max={max} step={step} />
    </div>
  );
}

function UnsupervisedResultsView({
  modelId,
  method,
  hasXy,
}: {
  modelId: string;
  method: string;
  hasXy: boolean;
}) {
  // Read n_components of the running method from the store to decide if we
  // can expose a 3D view.
  const nPCA = useAppStore((s) => s.mva.unsupervised.pca.n_components);
  const nUmap = useAppStore((s) => s.mva.unsupervised.umap.n_components);
  const nTsne = useAppStore((s) => s.mva.unsupervised.tsne.n_components);

  // For PCA/UMAP/t-SNE the spatial view was never a tab — the user locates a
  // point on the map by clicking a marker in the scatter; the PointInspector
  // then draws the mini-map beside the spectrum. For NMF/VCA/MCR the
  // abundance spatial map IS a key output so it stays as the default tab.
  const views: { key: string; label: string; kind: "scatter" | "scatter3d" | "heatmap" | "lines" }[] = (() => {
    if (method === "pca")
      return [
        { key: "scores_scatter", label: "Scores 2D", kind: "scatter" as const },
        ...(nPCA >= 3 ? [{ key: "scores_scatter_3d", label: "Scores 3D", kind: "scatter3d" as const }] : []),
        { key: "scree", label: "Scree", kind: "lines" as const },
        { key: "loadings", label: "Loadings", kind: "lines" as const },
      ];
    if (method === "nmf" || method === "vca" || method === "mcr")
      // Abundance map is the defining output of these methods (one spatial
      // heatmap per component C1…Ck side-by-side). Always expose the tab —
      // the backend will simply return "no spatial coords" if xy is missing.
      return [
        { key: "abundance_map", label: "Abundance maps (C1…Cn)", kind: "heatmap" as const },
        { key: "endmembers", label: "Endmember spectra", kind: "lines" as const },
      ];
    if (method === "umap")
      return [
        { key: "embedding", label: "Embedding 2D", kind: "scatter" as const },
        ...(nUmap >= 3 ? [{ key: "embedding_3d", label: "Embedding 3D", kind: "scatter3d" as const }] : []),
      ];
    if (method === "tsne")
      return [
        { key: "embedding", label: "Embedding 2D", kind: "scatter" as const },
        ...(nTsne >= 3 ? [{ key: "embedding_3d", label: "Embedding 3D", kind: "scatter3d" as const }] : []),
      ];
    return [{ key: "embedding", label: "Embedding", kind: "scatter" as const }];
  })();
  const [view, setView] = useState(views[0].key);
  useEffect(() => setView(views[0].key), [method, modelId]);

  const [target, setTarget] = useState<InspectorTarget>(null);
  useEffect(() => setTarget(null), [modelId]);

  const { data, isFetching } = useQuery({
    queryKey: ["mva", "figure", modelId, view],
    queryFn: () => getFigure(modelId, view),
  });

  const currentView = views.find((v) => v.key === view);
  const isClickable =
    currentView?.kind === "scatter" ||
    currentView?.kind === "scatter3d" ||
    currentView?.kind === "heatmap";

  const onPointClick = (pt: { x: number; y: number; pointIndex?: number; customdata?: unknown }) => {
    if (!currentView) return;
    if (currentView.kind === "scatter" || currentView.kind === "scatter3d") {
      const idx = typeof pt.pointIndex === "number"
        ? pt.pointIndex
        : Array.isArray(pt.customdata) ? (pt.customdata[0] as number) : null;
      if (idx === null) return;
      setTarget({ kind: "marker", modelId, marker: idx });
    } else if (currentView.kind === "heatmap") {
      setTarget({ kind: "xy", modelId, x: pt.x, y: pt.y });
    }
  };

  return (
    <div className="space-y-3">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">Results</CardTitle>
          <CardDescription className="text-xs">
            Model id: <span className="font-mono">{modelId.slice(0, 8)}…</span>
            {" · click any marker or pixel to inspect the underlying spectrum."}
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
            onPointClick={isClickable ? onPointClick : undefined}
          />
        </CardContent>
      </Card>
      <PointInspector target={target} onClose={() => setTarget(null)} />
    </div>
  );
}
