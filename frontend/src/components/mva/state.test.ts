/** What is left of the Multivariate page after a restart, after an update, and when the data change. */
import { describe, expect, it, vi } from "vitest";

import { INITIAL_MVA, type MvaSlice } from "./state";

const disk = new Map<string, string>();

/** A start of the app with what is in its storage. */
async function start() {
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => disk.get(key) ?? null,
    setItem: (key: string, value: string) => void disk.set(key, value),
    removeItem: (key: string) => void disk.delete(key),
  });
  vi.resetModules();
  return import("@/store/appStore");
}

const features = {
  feature_matrix_id: "features-1", n_rows: 12, n_cols: 200, has_xy: true, n_left_out: 0, left_out: [], notes: [],
  made_with: "bands ",
};
/** A job that gave a result, with these features first among its choices. */
const completed = (id: string, made_with = "bands 1") => ({ id, made_with, result: { id, made_with } });
const choices = {
  activeTab: "supervised", options: { pca: { n_components: 4 } },
  feature: { mode: "bands", bands: { submode: "custom", custom: [{ min: 380, max: 390, name: "E2g" }] } },
  supervised: { classes: [{ name: "A", row_ids: [0, 1] }, { name: "B", row_ids: [2, 3] }] },
} as const;
const runs = {
  pca: completed("pca-1"), correlation: completed("correlation-1", "peaks 1"),
  // This one was still running, and these were stopped: one after a result, one without.
  umap: { id: "umap-2", made_with: "bands 2", result: { id: "umap-1", made_with: "bands 1" } },
  mcr: { ...completed("mcr-1"), id: "mcr-2", failed: true }, nmf: { id: "nmf-1", made_with: "bands 1", failed: true },
};
/** Bands, two classes, and results. */
function work({ useAppStore }: Awaited<ReturnType<typeof start>>, done: MvaSlice["runs"] = runs) {
  useAppStore.getState().matchMvaResults(3, []);
  useAppStore.getState().setMva(JSON.parse(JSON.stringify({
    ...choices, feature: { ...choices.feature, built: features }, runs: done,
  })));
}

it("a restart keeps the choices and the results, until the server says which of them there are", async () => {
  disk.clear();
  work(await start());
  for (let restarts = 0; restarts < 2; restarts++) {
    const { mva } = (await start()).useAppStore.getState();
    expect(mva).toMatchObject({ ...choices, runs, lost: [], data_version: null });
    expect(mva.feature.built).toEqual(features);
  }
});

it("the workspace that is saved has them too", async () => {
  disk.clear();
  const store = await start();
  work(store);
  const opened = store.analysisFrom(JSON.parse(JSON.stringify(store.analysisState())));
  expect(opened.mva).toMatchObject({ ...choices, runs, data_version: null });
});

describe("of the results only the ones of the server stay", () => {
  const after = async (known: string[], done?: MvaSlice["runs"]) => {
    disk.clear();
    const store = await start();
    work(store, done);
    store.useAppStore.getState().matchMvaResults(4, known);
    const { mva } = store.useAppStore.getState();
    expect(mva).toMatchObject({ ...choices, data_version: 4 });
    return mva;
  };

  it("all of them, and nothing is said", async () => {
    const mva = await after(["pca-1", "correlation-1", "umap-1", "umap-2", "mcr-1"]);
    expect(mva).toMatchObject({ lost: [], feature: { built: features } });
    expect(mva.runs).toEqual({ ...runs, mcr: completed("mcr-1"), nmf: undefined });
  });

  it("in place of a job that has none, the result from before", async () => {
    const { runs: left, lost } = await after(["pca-1", "correlation-1", "umap-1", "mcr-1"]);
    expect([left.umap, lost]).toEqual([completed("umap-1"), []]);
  });

  it("the ones of the spectra after a new map, with their features", async () => {
    const mva = await after(["pca-1"]);
    expect(mva).toMatchObject({ lost: ["correlation", "umap", "mcr"], feature: { built: features } });
    expect(mva.runs).toEqual({ pca: runs.pca });
  });

  it("the ones of other features say nothing about these: they may have changed", async () => {
    expect((await after(["correlation-1"])).feature.built).toBeNull();
  });

  it("none after a change of the spectra", async () => {
    expect(await after([])).toMatchObject({
      lost: ["pca", "correlation", "umap", "mcr"], feature: { built: null }, runs: {},
    });
  });

  it("a job that was running when the program was closed is told", async () => {
    expect(await after([], { umap: { id: "umap-1", made_with: "bands 1" } })).toMatchObject({ lost: ["umap"], runs: {} });
  });

  it("one that had been stopped before is not", async () => {
    expect(await after([], { nmf: runs.nmf })).toMatchObject({ lost: [], runs: {} });
    expect(await after([], {})).toMatchObject({ lost: [], runs: {} });
  });
});

it("a change replaces lists and leaves its neighbours alone", async () => {
  disk.clear();
  const store = await start();
  work(store, { pca: runs.pca });
  store.useAppStore.getState().setMva({ supervised: { classes: [] }, runs: { nmf: { id: "nmf-1", made_with: "" } } });
  const { mva } = store.useAppStore.getState();
  expect(mva.supervised).toEqual({ ...INITIAL_MVA.supervised, classes: [] });
  expect(mva.runs).toEqual({ pca: runs.pca, nmf: { id: "nmf-1", made_with: "" } });
  expect(mva.feature.built).toEqual(features);
});

it("the choices of v2.1.6 are not taken over: its classes could be on the wrong pixels", async () => {
  disk.clear();
  const old = {
    materialName: "MoS2",
    mva: {
      activeTab: "supervised", feature: { mode: "bins", bins: { width: 20 } }, preprocessing: { row_norm: "none", scaling: "mean_center" },
      supervised: { classes: [{ name: "low", row_ids: [0, 5], color: "#fff" }], params: {} },
    },
  };
  disk.set("nitida.appStore", JSON.stringify({ state: old, version: 4 }));
  const state = (await start()).useAppStore.getState();
  expect(state.materialName).toBe("MoS2");
  expect(state.mva).toEqual(INITIAL_MVA);
});
