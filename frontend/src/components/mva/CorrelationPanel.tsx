import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Plus, Trash2, Play, Loader2, FileSpreadsheet } from "lucide-react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { PlotlyChart } from "@/components/charts/PlotlyChart";

import { useAppStore } from "@/store/appStore";
import { computeCorrelation, listModels } from "@/api/mva";
import { getMapResults } from "@/api/map";

/**
 * Correlation panel — rewritten for a visual-first UX.
 *
 * The original required typing asteval expressions for every target, which
 * was opaque when the map has 20+ fitted parameters. The new flow:
 *
 *   1. Pick the "feature source" X that gets correlated against targets
 *      (raw feature matrix, PCA scores, or explicit subset).
 *   2. Pick the targets as checkboxes from the list of map-fit parameters.
 *      Expressions are still available for derived targets, but in an
 *      "advanced" collapsible section.
 *   3. One-click shortcuts: "All parameters" (select every available column)
 *      or "None".
 */
export function CorrelationPanel() {
  const featureId = useAppStore((s) => s.mva.feature.result_summary?.feature_matrix_id);
  const fmSig = useAppStore((s) => s.mva.feature.result_summary?.signature);
  const corr = useAppStore((s) => s.mva.correlation);
  const setCorr = useAppStore((s) => s.setMvaCorrelation);
  const pre = useAppStore((s) => s.mva.preprocessing);

  // Available map-fit parameters to expose as correlation targets.
  const { data: mapResults } = useQuery({
    queryKey: ["map", "results"],
    queryFn: getMapResults,
    retry: false,
  });
  const availableParams = mapResults?.available_parameters ?? [];

  // Reduction models to allow "PCA/NMF/UMAP scores" as X source.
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
      .filter((m) => !fmSig || m.feature_matrix_sig === fmSig)
      .sort((a, b) => b.created_at - a.created_at);
  }, [allModels, fmSig]);

  const [srcModelId, setSrcModelId] = useState<string | null>(null);
  const [showExpressions, setShowExpressions] = useState(false);
  const [exprName, setExprName] = useState("");
  const [exprBody, setExprBody] = useState("");

  // Convenience: derive the set of parameters currently selected as targets,
  // based on corr.targets where kind == "raw_column".
  const selectedParams = useMemo(
    () => new Set(corr.targets.filter((t) => t.kind === "raw_column").map((t) => t.value)),
    [corr.targets],
  );
  const expressionTargets = corr.targets.filter((t) => t.kind === "expression");

  const toggleParam = (name: string) => {
    if (selectedParams.has(name)) {
      setCorr({ targets: corr.targets.filter((t) => !(t.kind === "raw_column" && t.value === name)) });
    } else {
      setCorr({
        targets: [
          ...corr.targets,
          { id: `t-${Date.now()}-${name}`, name, kind: "raw_column", value: name },
        ],
      });
    }
  };

  const selectAllParams = () => {
    const existing = new Set(corr.targets.filter((t) => t.kind === "raw_column").map((t) => t.value));
    const missing = availableParams.filter((p) => !existing.has(p));
    if (missing.length === 0) return;
    setCorr({
      targets: [
        ...corr.targets,
        ...missing.map((p) => ({ id: `t-${Date.now()}-${p}`, name: p, kind: "raw_column" as const, value: p })),
      ],
    });
  };

  const clearParams = () => {
    setCorr({ targets: corr.targets.filter((t) => t.kind !== "raw_column") });
  };

  const runMut = useMutation({
    mutationFn: () =>
      computeCorrelation({
        feature_matrix_id: featureId!,
        preprocessing: pre,
        feature_source_kind: corr.feature_source_kind,
        feature_source_model_id:
          corr.feature_source_kind === "pca"
            ? srcModelId ?? reductionModels[0]?.model_id
            : undefined,
        feature_cols: corr.feature_cols,
        targets: corr.targets,
        method: corr.method,
        fdr_correction: corr.fdr_correction,
      }),
    onSuccess: (res) => setCorr({ last_result: res }),
  });

  const heatmapFig = useMemo(() => {
    const r = corr.last_result;
    if (!r) return null;
    return {
      data: [
        {
          z: r.correlation,
          x: r.target_names,
          y: r.feature_names,
          type: "heatmap",
          colorscale: "RdBu",
          zmin: -1,
          zmax: 1,
          reversescale: true,
          colorbar: { title: "r", thickness: 14 },
          hovertemplate: "feature=%{y}<br>target=%{x}<br>r=%{z:.3f}<extra></extra>",
        },
      ],
      layout: {
        title: { text: "Correlation matrix", x: 0.02, xanchor: "left", font: { size: 14 } },
        margin: { t: 42, b: 80, l: 140, r: 20 },
        plot_bgcolor: "white",
        paper_bgcolor: "white",
        xaxis: { tickangle: -30, gridcolor: "#eee", linecolor: "#ccc", mirror: true },
        yaxis: { gridcolor: "#eee", linecolor: "#ccc", mirror: true, autorange: "reversed" },
      },
    };
  }, [corr.last_result]);

  // Top-|r| table
  const topCorr = useMemo(() => {
    const r = corr.last_result;
    if (!r) return [];
    const rows: { feature: string; target: string; r: number; p?: number; q?: number | null }[] = [];
    for (let i = 0; i < r.correlation.length; i++) {
      for (let j = 0; j < r.correlation[i].length; j++) {
        const rv = r.correlation[i][j];
        if (!Number.isFinite(rv)) continue;
        if (r.feature_names[i] === r.target_names[j]) continue; // skip self
        rows.push({
          feature: r.feature_names[i],
          target: r.target_names[j],
          r: rv,
          p: r.p_values?.[i]?.[j],
          q: r.q_values?.[i]?.[j] ?? null,
        });
      }
    }
    rows.sort((a, b) => Math.abs(b.r) - Math.abs(a.r));
    return rows.slice(0, 15);
  }, [corr.last_result]);

  const hasTargets = corr.targets.length > 0;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-base">5. Correlation analysis</CardTitle>
          <CardDescription>
            Correlate each feature (or PC score) against one or more targets.
            Targets are usually fitted peak parameters — pick them from the
            list below, no expressions needed.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Method + FDR */}
          <div className="grid grid-cols-3 gap-3">
            <div>
              <Label className="text-xs">Feature source</Label>
              <Select value={corr.feature_source_kind} onValueChange={(v) => setCorr({ feature_source_kind: v as any })}>
                <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="X">Feature matrix X</SelectItem>
                  <SelectItem value="pca" disabled={reductionModels.length === 0}>
                    Reduction model scores (PCA/NMF/UMAP/…)
                  </SelectItem>
                </SelectContent>
              </Select>
              {corr.feature_source_kind === "pca" && (
                <Select
                  value={srcModelId ?? reductionModels[0]?.model_id ?? ""}
                  onValueChange={(v) => setSrcModelId(v || null)}
                >
                  <SelectTrigger className="mt-1 h-8 text-xs"><SelectValue placeholder="(auto)" /></SelectTrigger>
                  <SelectContent>
                    {reductionModels.map((m) => (
                      <SelectItem key={m.model_id} value={m.model_id}>
                        {m.method.toUpperCase()} · {m.model_id.slice(0, 8)}…
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </div>
            <div>
              <Label className="text-xs">Method</Label>
              <Select value={corr.method} onValueChange={(v) => setCorr({ method: v as any })}>
                <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="pearson">Pearson (linear)</SelectItem>
                  <SelectItem value="spearman">Spearman (rank)</SelectItem>
                  <SelectItem value="kendall">Kendall τ</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div>
              <Label className="text-xs">FDR correction</Label>
              <Select value={corr.fdr_correction} onValueChange={(v) => setCorr({ fdr_correction: v as any })}>
                <SelectTrigger className="mt-1"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="none">None</SelectItem>
                  <SelectItem value="bh">Benjamini–Hochberg (q-values)</SelectItem>
                </SelectContent>
              </Select>
            </div>
          </div>

          {/* Target picker: checkboxes for map-fit parameters */}
          <div className="rounded-md border p-3 bg-muted/20">
            <div className="flex items-center justify-between mb-2">
              <div>
                <span className="text-xs font-semibold flex items-center gap-1">
                  <FileSpreadsheet className="h-3.5 w-3.5 text-primary" /> Targets
                </span>
                <p className="text-[11px] text-muted-foreground mt-0.5">
                  Click to toggle. Each selected parameter becomes a column of the correlation matrix.
                </p>
              </div>
              <div className="flex gap-1">
                <Button size="sm" variant="outline" onClick={selectAllParams} disabled={availableParams.length === 0}>
                  All ({availableParams.length})
                </Button>
                <Button size="sm" variant="ghost" onClick={clearParams} disabled={selectedParams.size === 0}>
                  Clear
                </Button>
              </div>
            </div>
            {availableParams.length === 0 ? (
              <p className="text-[11px] text-amber-700">
                No fitted parameters available. Run a map fit first to unlock targets,
                or use expression targets below.
              </p>
            ) : (
              <div className="flex flex-wrap gap-1">
                {availableParams.map((p) => {
                  const sel = selectedParams.has(p);
                  return (
                    <button
                      key={p}
                      type="button"
                      onClick={() => toggleParam(p)}
                      className={
                        "rounded border px-2 py-0.5 font-mono text-[11px] transition " +
                        (sel
                          ? "bg-primary text-primary-foreground border-primary"
                          : "bg-background hover:bg-muted")
                      }
                    >
                      {p}
                    </button>
                  );
                })}
              </div>
            )}

            {/* Advanced: expression targets */}
            <button
              type="button"
              className="mt-3 text-[11px] text-primary hover:underline"
              onClick={() => setShowExpressions((s) => !s)}
            >
              {showExpressions ? "Hide" : "+ Add"} derived expression target
            </button>
            {showExpressions && (
              <div className="mt-2 space-y-2">
                <div className="flex gap-2">
                  <Input
                    placeholder="name"
                    className="h-8 text-xs w-40"
                    value={exprName}
                    onChange={(e) => setExprName(e.target.value)}
                  />
                  <Input
                    placeholder="expression (e.g. peak1_amp / peak2_amp)"
                    className="h-8 text-xs flex-1 font-mono"
                    value={exprBody}
                    onChange={(e) => setExprBody(e.target.value)}
                  />
                  <Button
                    size="sm"
                    disabled={!exprName || !exprBody}
                    onClick={() => {
                      setCorr({
                        targets: [
                          ...corr.targets,
                          { id: `te-${Date.now()}`, name: exprName, kind: "expression", value: exprBody },
                        ],
                      });
                      setExprName("");
                      setExprBody("");
                    }}
                  >
                    <Plus className="h-3.5 w-3.5 mr-1" /> Add
                  </Button>
                </div>
                {expressionTargets.length > 0 && (
                  <ul className="space-y-1">
                    {expressionTargets.map((t) => (
                      <li key={t.id} className="flex items-center justify-between rounded bg-background px-2 py-1 text-xs">
                        <span>
                          <span className="font-mono font-semibold">{t.name}</span>{" "}
                          = <span className="font-mono">{t.value}</span>
                        </span>
                        <button
                          onClick={() => setCorr({ targets: corr.targets.filter((x) => x.id !== t.id) })}
                          className="p-0.5 hover:text-destructive"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>

          <div className="flex items-center gap-3">
            <Button onClick={() => runMut.mutate()} disabled={!featureId || runMut.isPending}>
              {runMut.isPending ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" /> Computing…</>
              ) : (
                <><Play className="h-4 w-4 mr-2" /> Compute correlation</>
              )}
            </Button>
            <p className="text-xs text-muted-foreground">
              {hasTargets
                ? `${corr.targets.length} target${corr.targets.length === 1 ? "" : "s"} selected`
                : "With no targets, the full feature-vs-feature matrix is computed."}
            </p>
          </div>
        </CardContent>
      </Card>

      {heatmapFig && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Correlation heatmap</CardTitle>
            <CardDescription className="text-xs">Red = positive, blue = negative.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <PlotlyChart figure={heatmapFig as any} height={480} />
            {topCorr.length > 0 && (
              <div>
                <p className="text-xs font-semibold mb-1">Top correlations</p>
                <div className="max-h-[220px] overflow-auto rounded border">
                  <table className="w-full text-xs">
                    <thead className="bg-muted/60 sticky top-0">
                      <tr>
                        <th className="text-left px-2 py-1 font-semibold">Feature</th>
                        <th className="text-left px-2 py-1 font-semibold">Target</th>
                        <th className="text-right px-2 py-1 font-semibold">r</th>
                        <th className="text-right px-2 py-1 font-semibold">p</th>
                        {corr.fdr_correction === "bh" && (
                          <th className="text-right px-2 py-1 font-semibold">q</th>
                        )}
                      </tr>
                    </thead>
                    <tbody>
                      {topCorr.map((row, i) => (
                        <tr key={i} className="odd:bg-muted/20">
                          <td className="px-2 py-1 font-mono">{row.feature}</td>
                          <td className="px-2 py-1 font-mono">{row.target}</td>
                          <td
                            className="px-2 py-1 text-right font-mono"
                            style={{
                              color:
                                row.r > 0 ? "#b91c1c" : "#1e40af",
                              fontWeight: Math.abs(row.r) > 0.5 ? 600 : 400,
                            }}
                          >
                            {row.r.toFixed(3)}
                          </td>
                          <td className="px-2 py-1 text-right font-mono">
                            {row.p != null ? row.p.toExponential(1) : "—"}
                          </td>
                          {corr.fdr_correction === "bh" && (
                            <td className="px-2 py-1 text-right font-mono">
                              {row.q != null ? row.q.toExponential(1) : "—"}
                            </td>
                          )}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
