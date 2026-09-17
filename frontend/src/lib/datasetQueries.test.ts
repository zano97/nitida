import { describe, expect, it, vi } from "vitest";
import { QueryClient, QueryObserver } from "@tanstack/react-query";
import { resetDatasetQueries } from "./datasetQueries";

/** Seed a cached query; `active` attaches an observer (= a mounted component uses it). */
async function seed(qc: QueryClient, key: unknown[], active: boolean) {
  const fn = vi.fn(async () => ({ key }));
  await qc.fetchQuery({ queryKey: key, queryFn: fn });
  fn.mockClear();
  if (active) {
    const obs = new QueryObserver(qc, { queryKey: key, queryFn: fn, staleTime: Infinity });
    obs.subscribe(() => {});
  }
  return fn;
}

describe("resetDatasetQueries", () => {
  it("never re-requests results of the previous dataset that no page is showing", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const oldFitPlot = await seed(qc, ["viz", "fit-plot", true], false);
    const oldHeatmap = await seed(qc, ["viz", "heatmap-plot", { parameter: "peak1_pos" }], false);
    const oldMapResults = await seed(qc, ["map", "results"], false);
    const oldMva = await seed(qc, ["mva", "state"], false);

    resetDatasetQueries(qc);
    await new Promise((r) => setTimeout(r, 0));

    for (const fn of [oldFitPlot, oldHeatmap, oldMapResults, oldMva]) expect(fn).not.toHaveBeenCalled();
    // …and their stale data is gone, so reopening the page starts clean.
    expect(qc.getQueryData(["viz", "fit-plot", true])).toBeUndefined();
    expect(qc.getQueryData(["map", "results"])).toBeUndefined();
    expect(qc.getQueryData(["mva", "state"])).toBeUndefined();
  });

  it("refetches the queries the Data page is showing", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const info = await seed(qc, ["data", "info"], true);
    const preview = await seed(qc, ["viz", "spectrum-plot", "initial", true], true);

    resetDatasetQueries(qc);
    await new Promise((r) => setTimeout(r, 0));

    expect(info).toHaveBeenCalledTimes(1);
    expect(preview).toHaveBeenCalledTimes(1);
  });

  it("drops the old fit even while the Fit page is mounted", async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    await seed(qc, ["fitting", "results"], false);
    resetDatasetQueries(qc);
    expect(qc.getQueryData(["fitting", "results"])).toBeUndefined();
  });
});
