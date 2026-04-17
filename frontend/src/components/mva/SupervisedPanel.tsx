import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Plus, Trash2, Play, Loader2, Wand2 } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { NumberInput } from "@/components/common/NumberInput";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { useAppStore } from "@/store/appStore";
import { runPLSDA, getFigure } from "@/api/mva";
import { getMapResults, getHeatmapRaw } from "@/api/map";
import { toast } from "sonner";
import { useMvaJob } from "./useMvaJob";

const DEFAULT_COLORS = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"];

/** Supervised classification methods available. */
const METHODS = [
  { value: "plsda", label: "PLS-DA", note: "Latent-variable, interpretable, chemometric standard" },
  { value: "svm", label: "SVM", note: "Support vector machine — kernel-based, robust" },
  { value: "random_forest", label: "Random Forest", note: "Tree ensemble — nonlinear, easy" },
  { value: "logistic_regression", label: "Logistic Regression", note: "Linear, calibrated probabilities" },
  { value: "knn", label: "k-NN", note: "Instance-based, no training" },
  { value: "gradient_boosting", label: "Gradient Boosting", note: "Best accuracy, slower training" },
] as const;
type MethodValue = (typeof METHODS)[number]["value"];

export function SupervisedPanel() {
  const featureId = useAppStore((s) => s.mva.feature.result_summary?.feature_matrix_id);
  const nRows = useAppStore((s) => s.mva.feature.result_summary?.n_rows ?? 0);
  const sup = useAppStore((s) => s.mva.supervised);
  const setSup = useAppStore((s) => s.setMvaSupervised);
  const addClass = useAppStore((s) => s.addMvaClass);
  const removeClass = useAppStore((s) => s.removeMvaClass);
  const pre = useAppStore((s) => s.mva.preprocessing);

  const [method, setMethod] = useState<MethodValue>("plsda");
  const [classifierParams, setClassifierParams] = useState<Record<string, any>>({});

  // Keep classifier_params sensible when switching method
  useEffect(() => {
    const defaults: Record<MethodValue, Record<string, any>> = {
      plsda: {},
      svm: { kernel: "rbf", C: 1.0, gamma: "scale" },
      random_forest: { n_estimators: 200, max_depth: null, min_samples_leaf: 1 },
      logistic_regression: { C: 1.0, penalty: "l2", solver: "lbfgs", max_iter: 500 },
      knn: { n_neighbors: 5, weights: "uniform", metric: "minkowski" },
      gradient_boosting: { n_estimators: 100, learning_rate: 0.1, max_depth: 3 },
    };
    setClassifierParams(defaults[method]);
  }, [method]);

  // --- Class-assignment wizard state ---
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
    retry: false,
  });
  const availableParams = mapResults?.available_parameters ?? [];

  const [wizardMode, setWizardMode] = useState<"manual" | "split" | "threshold">("manual");
  const [splitClasses, setSplitClasses] = useState(2);
  const [splitBaseNames, setSplitBaseNames] = useState("A,B,C,D,E,F");
  const [thresholdParam, setThresholdParam] = useState<string>("");
  const [thresholdCuts, setThresholdCuts] = useState("0.5");
  const [className, setClassName] = useState("");
  const [rowRange, setRowRange] = useState("");

  // Parse ranges helper
  const parseRange = (txt: string): number[] => {
    const ids: number[] = [];
    for (const part of txt.split(",")) {
      const p = part.trim();
      if (!p) continue;
      if (p.includes("-")) {
        const [a, b] = p.split("-").map((x) => parseInt(x.trim(), 10));
        if (Number.isFinite(a) && Number.isFinite(b)) {
          for (let i = Math.min(a, b); i <= Math.max(a, b); i++) ids.push(i);
        }
      } else {
        const v = parseInt(p, 10);
        if (Number.isFinite(v)) ids.push(v);
      }
    }
    return ids;
  };

  const addManualClass = () => {
    const ids = parseRange(rowRange);
    if (!className || !ids.length) return;
    addClass({
      id: `c-${Date.now()}`,
      name: className,
      color: DEFAULT_COLORS[sup.classes.length % DEFAULT_COLORS.length],
      row_ids: ids,
    });
    setClassName("");
    setRowRange("");
  };

  const applySplitEvenly = () => {
    if (nRows === 0 || splitClasses < 2) return;
    const names = splitBaseNames.split(",").map((s) => s.trim()).filter(Boolean);
    // Replace any existing classes.
    for (const c of [...sup.classes]) removeClass(c.id);
    const chunk = Math.floor(nRows / splitClasses);
    const rem = nRows % splitClasses;
    let start = 0;
    for (let k = 0; k < splitClasses; k++) {
      const end = start + chunk + (k < rem ? 1 : 0);
      const ids = Array.from({ length: end - start }, (_, i) => start + i);
      addClass({
        id: `c-split-${Date.now()}-${k}`,
        name: names[k] ?? `Class ${k + 1}`,
        color: DEFAULT_COLORS[k % DEFAULT_COLORS.length],
        row_ids: ids,
      });
      start = end;
    }
  };

  const applyThreshold = async () => {
    // `mapResults` from /map/results only carries metadata (parameter names,
    // xy coords). The actual parameter values live in the pivot matrix and
    // are fetched on demand via /map/heatmap. Previously this function
    // looked up `(mapResults as any)[thresholdParam]`, which was always
    // undefined, so the button silently did nothing.
    if (!thresholdParam) return;
    const cuts = thresholdCuts
      .split(",")
      .map((s) => parseFloat(s.trim()))
      .filter((v) => Number.isFinite(v));
    if (!cuts.length) {
      toast.error("Enter at least one numeric cut point");
      return;
    }
    cuts.sort((a, b) => a - b);

    let heatmap: { x: number[]; y: number[]; z: (number | null)[][] };
    try {
      heatmap = await getHeatmapRaw({ parameter: thresholdParam, colorscale: "Viridis" });
    } catch (e: any) {
      toast.error(e?.message || "Could not fetch parameter values");
      return;
    }

    // Flatten the pivot in row-major (y-major) order so indices match the
    // feature-matrix row ordering used by the MVA pipeline.
    const flat: number[] = [];
    for (const row of heatmap.z) {
      for (const v of row) flat.push(v == null ? NaN : v);
    }
    if (flat.length === 0) {
      toast.error("Parameter has no values");
      return;
    }

    // Replace existing classes
    for (const c of [...sup.classes]) removeClass(c.id);

    const bands: { lo: number; hi: number }[] = [];
    bands.push({ lo: -Infinity, hi: cuts[0] });
    for (let i = 0; i < cuts.length - 1; i++) bands.push({ lo: cuts[i], hi: cuts[i + 1] });
    bands.push({ lo: cuts[cuts.length - 1], hi: Infinity });

    let total = 0;
    bands.forEach((b, k) => {
      const ids: number[] = [];
      for (let i = 0; i < flat.length; i++) {
        const v = flat[i];
        if (!Number.isFinite(v)) continue;
        if (v >= b.lo && v < b.hi) ids.push(i);
      }
      if (ids.length === 0) return;
      total += ids.length;
      const lo = b.lo === -Infinity ? "-∞" : b.lo.toFixed(2);
      const hi = b.hi === Infinity ? "+∞" : b.hi.toFixed(2);
      addClass({
        id: `c-thr-${Date.now()}-${k}`,
        name: `${thresholdParam} ∈ [${lo}, ${hi})`,
        color: DEFAULT_COLORS[k % DEFAULT_COLORS.length],
        row_ids: ids,
      });
    });

    if (total === 0) {
      toast.error("No rows fell into any of the cut-point bands — check your cut values.");
    }
  };

  // --- Run ---
  const runMut = useMutation({
    mutationFn: () =>
      runPLSDA({
        feature_matrix_id: featureId!,
        preprocessing: { ...pre, scaling: pre.scaling === "none" ? "autoscale" : pre.scaling },
        classes: sup.classes,
        method,
        n_components: sup.n_components,
        classifier_params: classifierParams,
        cv_folds: sup.cv.folds,
        cv_stratified: sup.cv.stratified,
        cv_repeats: sup.cv.repeats,
        permutation_test: sup.permutation.enabled ? sup.permutation.n_permutations : null,
        random_state: sup.random_state,
      } as any),
    onSuccess: (r) => setSup({ active_job_id: r.job_id, model_id: null }),
  });

  const job = useMvaJob(sup.active_job_id);
  useEffect(() => {
    if (job.status?.status === "completed" && job.status.result) {
      setSup({ model_id: (job.status.result as any).model_id, active_job_id: null });
    }
    if (job.status?.status === "error") setSup({ active_job_id: null });
  }, [job.status?.status]);

  const classSummary = useMemo(
    () => sup.classes.map((c) => `${c.name}: ${c.row_ids.length}`).join("  ·  "),
    [sup.classes],
  );

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">6. Supervised classification</CardTitle>
          <CardDescription>
            Pick an algorithm, define your classes with one of the wizards (or manually), then run.
            Every classifier reports train + cross-validated accuracy, a confusion matrix, feature
            importance and an optional permutation-significance test.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-5">
          {/* Method selector */}
          <div className="grid grid-cols-3 md:grid-cols-6 gap-2">
            {METHODS.map((m) => (
              <button
                key={m.value}
                type="button"
                className={
                  "rounded-lg border p-2 text-center text-xs transition " +
                  (method === m.value
                    ? "border-primary bg-primary/5"
                    : "border-border hover:bg-muted/40")
                }
                title={m.note}
                onClick={() => setMethod(m.value)}
              >
                <div className="font-semibold">{m.label}</div>
                <div className="mt-0.5 text-[10px] text-muted-foreground leading-tight">{m.note}</div>
              </button>
            ))}
          </div>

          {/* Method-specific parameters */}
          {method === "plsda" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="Latent variables" value={sup.n_components} onChange={(v) => setSup({ n_components: v })} min={1} max={20} />
            </div>
          )}
          {method === "svm" && (
            <div className="grid grid-cols-3 gap-3">
              <div>
                <Label className="text-xs">Kernel</Label>
                <Select value={classifierParams.kernel ?? "rbf"} onValueChange={(v) => setClassifierParams({ ...classifierParams, kernel: v })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="rbf">RBF</SelectItem>
                    <SelectItem value="linear">Linear</SelectItem>
                    <SelectItem value="poly">Polynomial</SelectItem>
                    <SelectItem value="sigmoid">Sigmoid</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <LabeledNumber label="C (regularization)" value={classifierParams.C ?? 1.0} step={0.1} onChange={(v) => setClassifierParams({ ...classifierParams, C: v })} />
              <div>
                <Label className="text-xs">Gamma</Label>
                <Select value={classifierParams.gamma ?? "scale"} onValueChange={(v) => setClassifierParams({ ...classifierParams, gamma: v })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="scale">scale</SelectItem>
                    <SelectItem value="auto">auto</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}
          {method === "random_forest" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="n_estimators" value={classifierParams.n_estimators ?? 200} onChange={(v) => setClassifierParams({ ...classifierParams, n_estimators: v })} min={10} max={2000} />
              <LabeledNumber label="max_depth (0 = unlimited)" value={classifierParams.max_depth ?? 0} onChange={(v) => setClassifierParams({ ...classifierParams, max_depth: v || null })} min={0} max={100} />
              <LabeledNumber label="min_samples_leaf" value={classifierParams.min_samples_leaf ?? 1} onChange={(v) => setClassifierParams({ ...classifierParams, min_samples_leaf: v })} min={1} max={20} />
            </div>
          )}
          {method === "logistic_regression" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="C (regularization)" value={classifierParams.C ?? 1.0} step={0.1} onChange={(v) => setClassifierParams({ ...classifierParams, C: v })} />
              <div>
                <Label className="text-xs">Penalty</Label>
                <Select value={classifierParams.penalty ?? "l2"} onValueChange={(v) => setClassifierParams({ ...classifierParams, penalty: v })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="l2">L2</SelectItem>
                    <SelectItem value="l1">L1</SelectItem>
                    <SelectItem value="none">None</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <LabeledNumber label="max_iter" value={classifierParams.max_iter ?? 500} onChange={(v) => setClassifierParams({ ...classifierParams, max_iter: v })} min={100} max={5000} />
            </div>
          )}
          {method === "knn" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="n_neighbors" value={classifierParams.n_neighbors ?? 5} onChange={(v) => setClassifierParams({ ...classifierParams, n_neighbors: v })} min={1} max={50} />
              <div>
                <Label className="text-xs">Weights</Label>
                <Select value={classifierParams.weights ?? "uniform"} onValueChange={(v) => setClassifierParams({ ...classifierParams, weights: v })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="uniform">Uniform</SelectItem>
                    <SelectItem value="distance">Distance</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label className="text-xs">Metric</Label>
                <Select value={classifierParams.metric ?? "minkowski"} onValueChange={(v) => setClassifierParams({ ...classifierParams, metric: v })}>
                  <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="minkowski">Minkowski</SelectItem>
                    <SelectItem value="euclidean">Euclidean</SelectItem>
                    <SelectItem value="manhattan">Manhattan</SelectItem>
                    <SelectItem value="cosine">Cosine</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          )}
          {method === "gradient_boosting" && (
            <div className="grid grid-cols-3 gap-3">
              <LabeledNumber label="n_estimators" value={classifierParams.n_estimators ?? 100} onChange={(v) => setClassifierParams({ ...classifierParams, n_estimators: v })} min={10} max={1000} />
              <LabeledNumber label="learning_rate" value={classifierParams.learning_rate ?? 0.1} step={0.01} onChange={(v) => setClassifierParams({ ...classifierParams, learning_rate: v })} />
              <LabeledNumber label="max_depth" value={classifierParams.max_depth ?? 3} onChange={(v) => setClassifierParams({ ...classifierParams, max_depth: v })} min={1} max={20} />
            </div>
          )}

          {/* Class assignment wizard */}
          <div className="rounded-md border p-3 bg-muted/20 space-y-3">
            <div className="flex items-center justify-between">
              <div>
                <span className="text-xs font-semibold flex items-center gap-1">
                  <Wand2 className="h-3.5 w-3.5 text-primary" /> Class assignment
                </span>
                {classSummary && (
                  <p className="text-[11px] text-muted-foreground mt-0.5">{classSummary}</p>
                )}
              </div>
              <div className="flex gap-1">
                {(["split", "threshold", "manual"] as const).map((m) => (
                  <Button
                    key={m}
                    size="sm"
                    variant={wizardMode === m ? "default" : "outline"}
                    onClick={() => setWizardMode(m)}
                  >
                    {m === "split" ? "Split evenly" : m === "threshold" ? "By parameter" : "Manual ranges"}
                  </Button>
                ))}
                {sup.classes.length > 0 && (
                  <Button size="sm" variant="ghost" onClick={() => sup.classes.forEach((c) => removeClass(c.id))}>
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                )}
              </div>
            </div>

            {wizardMode === "split" && (
              <div className="flex flex-wrap items-end gap-3">
                <LabeledNumber label="Number of classes" value={splitClasses} onChange={setSplitClasses} min={2} max={10} />
                <div className="flex-1 min-w-[220px]">
                  <Label className="text-xs">Class names (comma-separated, extra ignored)</Label>
                  <Input className="mt-1 h-8 text-xs" value={splitBaseNames} onChange={(e) => setSplitBaseNames(e.target.value)} />
                </div>
                <Button size="sm" onClick={applySplitEvenly} disabled={nRows === 0}>
                  Apply to {nRows} rows
                </Button>
              </div>
            )}

            {wizardMode === "threshold" && (
              <div className="space-y-2">
                <p className="text-[11px] text-muted-foreground">
                  Split rows into classes by thresholding a fitted map parameter. Useful when classes
                  are defined by a physical quantity (e.g. I_D/I_G ratio, peak position, FWHM).
                </p>
                <div className="flex flex-wrap items-end gap-3">
                  <div className="min-w-[220px]">
                    <Label className="text-xs">Parameter</Label>
                    <Select value={thresholdParam} onValueChange={setThresholdParam}>
                      <SelectTrigger className="mt-1"><SelectValue placeholder="choose a parameter" /></SelectTrigger>
                      <SelectContent>
                        {availableParams.length === 0 && (
                          <SelectItem value="__none__" disabled>No map parameters available</SelectItem>
                        )}
                        {availableParams.map((p) => <SelectItem key={p} value={p}>{p}</SelectItem>)}
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="flex-1 min-w-[220px]">
                    <Label className="text-xs">Cut points (comma-separated)</Label>
                    <Input className="mt-1 h-8 text-xs font-mono" value={thresholdCuts} onChange={(e) => setThresholdCuts(e.target.value)} placeholder="e.g. 0.5, 1.2" />
                  </div>
                  <Button size="sm" onClick={applyThreshold} disabled={!thresholdParam}>
                    Assign classes
                  </Button>
                </div>
                <p className="text-[10px] text-muted-foreground">
                  N cut points produce N+1 classes.
                </p>
              </div>
            )}

            {wizardMode === "manual" && (
              <div className="space-y-2">
                <div className="flex gap-2">
                  <Input placeholder="class name" className="h-8 text-xs w-40" value={className} onChange={(e) => setClassName(e.target.value)} />
                  <Input
                    placeholder="row ids (e.g. 0-99, 150-200)"
                    className="h-8 text-xs flex-1 font-mono"
                    value={rowRange}
                    onChange={(e) => setRowRange(e.target.value)}
                  />
                  <Button size="sm" onClick={addManualClass} disabled={!className || !rowRange}>
                    <Plus className="h-3.5 w-3.5 mr-1" /> Add
                  </Button>
                </div>
                <p className="text-[11px] text-muted-foreground">
                  Rows are 0 to {Math.max(nRows - 1, 0)}. Use dashes for ranges, commas for multiple segments.
                </p>
              </div>
            )}

            {sup.classes.length > 0 && (
              <ul className="mt-1 space-y-1">
                {sup.classes.map((c) => (
                  <li key={c.id} className="flex items-center justify-between rounded bg-background px-2 py-1 text-xs">
                    <span className="flex items-center gap-2 min-w-0">
                      <span className="inline-block h-3 w-3 rounded shrink-0" style={{ background: c.color }} />
                      <span className="font-semibold truncate">{c.name}</span>
                      <span className="text-muted-foreground shrink-0">({c.row_ids.length} rows)</span>
                    </span>
                    <button onClick={() => removeClass(c.id)} className="p-0.5 hover:text-destructive">
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* CV + permutation */}
          <div className="grid grid-cols-4 gap-3">
            <LabeledNumber label="CV folds" value={sup.cv.folds} onChange={(v) => setSup({ cv: { folds: v } })} min={2} max={20} />
            <LabeledNumber label="CV repeats" value={sup.cv.repeats} onChange={(v) => setSup({ cv: { repeats: v } })} min={1} max={10} />
            <div className="flex items-center gap-2 pt-5">
              <Checkbox
                id="stratified"
                checked={sup.cv.stratified}
                onCheckedChange={(v) => setSup({ cv: { stratified: v === true } })}
              />
              <Label htmlFor="stratified" className="text-xs font-normal">Stratified CV</Label>
            </div>
            <div className="flex items-center gap-2 pt-5">
              <Checkbox
                id="perm"
                checked={sup.permutation.enabled}
                onCheckedChange={(v) => setSup({ permutation: { enabled: v === true } })}
              />
              <Label htmlFor="perm" className="text-xs font-normal">Permutation test</Label>
            </div>
            {sup.permutation.enabled && (
              <LabeledNumber label="n permutations" value={sup.permutation.n_permutations} onChange={(v) => setSup({ permutation: { n_permutations: v } })} min={20} max={2000} />
            )}
          </div>

          <div className="flex items-center gap-3">
            <Button onClick={() => runMut.mutate()} disabled={!featureId || runMut.isPending || job.isRunning || sup.classes.length < 2}>
              {(runMut.isPending || job.isRunning) ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" />{job.status?.message ?? "Running…"}</>
              ) : (
                <><Play className="h-4 w-4 mr-2" /> Run {METHODS.find((m) => m.value === method)?.label}</>
              )}
            </Button>
            {sup.classes.length < 2 && <p className="text-xs text-muted-foreground">Add at least two classes.</p>}
            {job.status?.status === "error" && <p className="text-xs text-destructive">{job.status.error}</p>}
          </div>
        </CardContent>
      </Card>

      {sup.model_id && <SupervisedResults modelId={sup.model_id} method={method} />}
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

function SupervisedResults({ modelId, method }: { modelId: string; method: MethodValue }) {
  const isPls = method === "plsda";
  const views = [
    ...(isPls ? [{ key: "scores", label: "Scores" }] : []),
    { key: "vip", label: isPls ? "VIP" : "Importance" },
    { key: "confusion_train", label: "Confusion (train)" },
    { key: "confusion_cv", label: "Confusion (CV)" },
    ...(isPls ? [{ key: "rmsecv", label: "RMSECV" }] : []),
    { key: "permutation", label: "Permutation" },
  ];
  const [view, setView] = useState(views[0].key);
  useEffect(() => setView(views[0].key), [modelId, method]);
  const { data, isFetching } = useQuery({
    queryKey: ["mva", "figure", modelId, view],
    queryFn: () => getFigure(modelId, view),
    retry: false,
  });
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Results</CardTitle>
        <CardDescription className="text-xs">
          <span className="font-mono">{method.toUpperCase()}</span> · model {modelId.slice(0, 8)}…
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
        <PlotlyChart figure={data as any} height={420} loading={isFetching} />
      </CardContent>
    </Card>
  );
}
