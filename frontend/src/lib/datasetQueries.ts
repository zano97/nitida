import type { QueryClient } from "@tanstack/react-query";

/**
 * A new dataset (or a cleared session) invalidates every cached result of the previous one.
 *
 * Active queries (on the Data page: data info, spectrum preview) refetch in place. Inactive ones
 * are reset WITHOUT a refetch: `refetchQueries` re-runs inactive queries too, so the old fit plot
 * and heatmap were requested against the new session and surfaced "No fit results available" /
 * "No map results available" error toasts, and the Map page reopened on stale results.
 * The fit is reset everywhere: the Fit page must never show — or export — the old fit.
 */
export function resetDatasetQueries(qc: QueryClient): void {
  qc.resetQueries({ queryKey: ["fitting"] });
  for (const root of ["data", "viz", "map", "mva"]) {
    qc.resetQueries({ queryKey: [root], type: "inactive" });
    qc.refetchQueries({ queryKey: [root], type: "active" });
  }
}
