import { beforeEach, describe, expect, it, vi } from "vitest";
import { buildPeakModel } from "@/lib/peakModel";
import { DEFAULT_BG_PARAMS, type BackgroundParams } from "@/types/api";

const KEY = "nitida.appStore";

const disk = new Map<string, string>();

/** A fresh start of the app with this in its storage. */
async function start(saved?: { state: Record<string, unknown>; version: number }) {
  // Newer Node versions define their own, empty, localStorage: jsdom's never shows up.
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => disk.get(key) ?? null,
    setItem: (key: string, value: string) => void disk.set(key, value),
    removeItem: (key: string) => void disk.delete(key),
  });
  disk.clear();
  if (saved) disk.set(KEY, JSON.stringify(saved));
  vi.resetModules();
  return (await import("./appStore")).useAppStore;
}

// What v2.1.6 (store version 4) had saved for the tester's MoS2 film.
const v4 = {
  peakSelectionMode: "manual", numPeaks: 3, minPeakWidth: 5, peakSensitivity: 0.08,
  peakShape: "voigt", fitMethod: "curve_fit", useRigidConstraints: true,
  manualPeaks: [
    { amplitude: 1000, position: 383, width: 5 },
    { amplitude: 1000, position: 408, width: 6 },
    { amplitude: 200, position: 420, width: 10 },
  ],
  rigidConstraints: {
    0: { amplitude: [0, 3000], position: [380, 386], width: [2, 15] },
    // Only the position was typed: the other two are what the page proposed.
    1: { amplitude: [0, 1500], position: [400, 415], width: [3, 12] },
  },
  peakAssignments: ["E2g", "A1g"],
  backgroundParams: { method: "arPLS", lambda_val: 1000, ratio: 0.001 },
  csvDialect: "semicolon", peakColors: ["#123456"], selectedPeaks: [], globalBaseline: 0,
  heatmapParameter: "peak1_pos", surfaceParameter: "peak2_amp",
  publicationLegends: { data: "Dots", fit: "Total Fit", background: "Background" },
};

describe("opening the app after the update", () => {
  it("turns the old start values and limits into the peak table", async () => {
    const s = (await start({ state: v4, version: 4 })).getState();
    expect(s.peaks.map((p) => [p.position, p.width, p.label, p.enabled])).toEqual([
      [383, 5, "E2g", true], [408, 6, "A1g", true], [420, 10, "", true],
    ]);
    expect(s.peaks[0].limits).toEqual({ amplitude: [0, 3000], position: [380, 386], width: [2, 15] });
    expect(s.peaks[1].limits).toEqual({ amplitude: [null, null], position: [400, 415], width: [null, null] });
    expect(buildPeakModel(s).rigid_constraints?.["1"]).toEqual({ position: [400, 415], width: [3, 12] });
    expect(s).toMatchObject({
      peakShape: "voigt", fitMethod: "curve_fit", useRigidConstraints: true, peakSensitivity: 0.08,
      minPeakWidth: 0, detectCount: null, csvDialect: "semicolon", peakColors: ["#123456"],
    });
    expect(s.backgroundParams).toMatchObject({ method: "arPLS", lambda_val: 1e5 });
    expect(s.publicationLegends).toEqual({ data: "Dots", fit: "Total Fit", background: "" });
    for (const gone of ["manualPeaks", "heatmapParameter", "surfaceParameter"]) expect(s).not.toHaveProperty(gone);
  });

  it("in automatic mode keeps the number of peaks, but not the leftovers of the manual one", async () => {
    const auto = (await start({ state: { ...v4, peakSelectionMode: "auto", numPeaks: 8 }, version: 4 })).getState();
    expect([auto.peaks, auto.detectCount]).toEqual([[], 8]);
    const untouched = (await start({ state: { ...v4, peakSelectionMode: "auto", numPeaks: 2 }, version: 4 })).getState();
    expect(untouched.detectCount).toBeNull();
  });

  it("starts from any older or damaged state", async () => {
    for (const saved of [{ state: {}, version: 1 }, { state: { peakSelectionMode: "manual" }, version: 4 }]) {
      const s = (await start(saved)).getState();
      expect(s.peaks).toEqual([]);
      expect(s.mva.unsupervised.method).toBe("pca");
    }
  });
});

describe("the peak table", () => {
  let store: Awaited<ReturnType<typeof start>>;
  beforeEach(async () => {
    store = await start();
    store.getState().addPeak({ position: 383, width: 5 });
    store.getState().addPeak({ position: 408, width: 6 });
  });
  const positions = () => store.getState().peaks.map((p) => p.position);

  it("can undo every change, one at a time", () => {
    const [first] = store.getState().peaks;
    store.getState().updatePeak(first.id, { position: 390 });
    store.getState().removePeak(first.id);
    store.getState().setPeaks([]);
    const seen = [positions()];
    for (let i = 0; i < 6; i++) {
      store.getState().undoPeaks();
      seen.push(positions());
    }
    expect(seen).toEqual([[], [408], [390, 408], [383, 408], [383], [], []]);
  });

  it("is saved with the app, its history is not", () => {
    const saved = JSON.parse(disk.get(KEY)!).state;
    expect(saved.peaks).toHaveLength(2);
    expect(saved).not.toHaveProperty("peakHistory");
  });

  it("survives a new file, together with the fit options; the old file's crop and background do not", () => {
    store.setState({
      useRigidConstraints: true, peakShape: "gaussian", detectCount: 4, cropRange: [300, 500],
      backgroundParams: { ...DEFAULT_BG_PARAMS, method: "SNIP" }, cosmicRayRemoval: false,
      appliedBackground: { params: { ...DEFAULT_BG_PARAMS, method: "arPLS" }, excluded_regions: [[1, 2]], cosmic_ray_removal: false },
      lastFit: { ids: ["a"], fittedAt: "t" }, mapParameter: "peak1_pos", csvDialect: "comma",
    });
    store.getState().resetPipeline();
    expect(positions()).toEqual([383, 408]);
    expect(store.getState()).toMatchObject({
      useRigidConstraints: true, peakShape: "gaussian", detectCount: 4, csvDialect: "comma",
      cropRange: [null, null], lastFit: { ids: [], fittedAt: null }, mapParameter: null, mapTyped: {},
      // The server subtracts nothing from a new file, and that is what the page shows.
      backgroundParams: { method: "None" }, cosmicRayRemoval: true,
      appliedBackground: { params: { method: "None" }, excluded_regions: [], cosmic_ray_removal: true },
    });
  });
});

it("what was typed for one quantity of the map comes back with it", async () => {
  const store = await start();
  const s = store.getState();
  s.setMapParameter("peak1_pos", "row-1_pos");
  s.setHeatmapRange(382, 385);
  s.setHeatmapLabels({ title: "Strain", colorbarLabel: "Shift", xLabel: "X (mm)" });
  s.setSurfaceRange(380, null);
  s.setSurfaceLabels({ title: "Relief", zLabel: "Position", yLabel: "Y (mm)" });
  const typed = {
    heatmapMin: 382, heatmapMax: 385, surfaceCmin: 380, surfaceCmax: null,
    heatmapLabels: { title: "Strain", colorbarLabel: "Shift" }, surfaceLabels: { title: "Relief", zLabel: "Position" },
  };
  const nothing = {
    heatmapMin: null, heatmapMax: null, surfaceCmin: null, surfaceCmax: null,
    heatmapLabels: { title: "", colorbarLabel: "" }, surfaceLabels: { title: "", zLabel: "" },
  };
  // The names of the axes are the same for every quantity.
  const axes = { heatmapLabels: { xLabel: "X (mm)" }, surfaceLabels: { yLabel: "Y (mm)" } };
  expect(store.getState()).toMatchObject({ mapParameter: "peak1_pos", ...typed });
  s.setMapParameter("peak1_pos", "row-1_pos");
  expect(store.getState()).toMatchObject(typed);
  s.setMapParameter("peak2_amp", "row-2_amp");
  expect(store.getState()).toMatchObject({ mapParameter: "peak2_amp", ...nothing });
  expect(store.getState()).toMatchObject(axes);
  s.setHeatmapRange(0, 900);
  // The same quantity: the peak is the second one of another map.
  s.setMapParameter("peak2_pos", "row-1_pos");
  expect(store.getState()).toMatchObject({ mapParameter: "peak2_pos", ...typed });
  s.setMapParameter("peak1_amp", "row-2_amp");
  expect(store.getState()).toMatchObject({ ...nothing, heatmapMin: 0, heatmapMax: 900 });
  expect(store.getState()).toMatchObject(axes);
  // Where nothing is typed, there is nothing to keep.
  s.setHeatmapRange(null, null);
  s.setMapParameter("r_squared", "r_squared");
  s.setMapParameter("noise", "noise");
  expect(Object.keys(store.getState().mapTyped)).toEqual(["row-1_pos"]);
});

describe("taking over a settings file", () => {
  it("sets what the file contains and can undo the change of the table", async () => {
    const store = await start();
    store.getState().addPeak({ position: 100 });
    store.getState().hydrateSettings(
      {
        cosmic_ray_removal: false,
        background_subtraction: { enabled: true, params: { method: "SNIP", iterations: 30 }, excluded_regions: [[300, 320]] },
        spectrum_cropping: { enabled: true, params: [319.242, 502.593] },
      },
      {
        method: "lmfit", peak_shape: "voigt", max_shift: 5, use_rigid_constraints: true,
        detection: { prominence: 0.1, width: 2 },
        peaks: [{ position: 383, width: 5, enabled: true, label: null, limits: { position: [380, null] } }],
      },
    );
    const s = store.getState();
    expect(s).toMatchObject({
      cosmicRayRemoval: false, excludedRegions: [[300, 320]], cropRange: [319.242, 502.593],
      peakShape: "voigt", maxShift: 5, useRigidConstraints: true, peakSensitivity: 0.1, minPeakWidth: 2,
    });
    expect(s.backgroundParams).toMatchObject({ method: "SNIP", iterations: 30, num_points: 100 });
    expect(s.appliedBackground).toEqual({ params: s.backgroundParams, excluded_regions: [[300, 320]], cosmic_ray_removal: false });
    expect(s.peaks.map((p) => [p.position, p.label, p.limits.position])).toEqual([[383, "", [380, null]]]);
    s.undoPeaks();
    expect(store.getState().peaks.map((p) => p.position)).toEqual([100]);
  });

  it.each([
    ["SNIP", true, "SNIP"],
    ["polynomial", false, "None"],       // what the server writes for an analysis without a background
    ["None", false, "None"],
  ])("with the method %s, enabled %s: the page shows what is in use, %s", async (method, enabled, shown) => {
    const store = await start();
    store.getState().setBackgroundParams({ method: "arPLS" });
    store.getState().hydrateSettings({ background_subtraction: { enabled, params: { method } as BackgroundParams } });
    expect(store.getState()).toMatchObject({
      backgroundParams: { method: shown }, appliedBackground: { params: { method: shown }, cosmic_ray_removal: true },
    });
  });

  it("leaves alone what the file does not mention", async () => {
    const store = await start();
    const own = {
      cropRange: [300, 500] as [number, number], cosmicRayRemoval: false,
      appliedBackground: {
        params: { ...DEFAULT_BG_PARAMS, method: "SNIP" }, excluded_regions: [] as [number, number][], cosmic_ray_removal: false,
      },
      peakShape: "voigt", useRigidConstraints: true, maxShift: 3, detectCount: 6,
    } as const;
    store.setState(own);
    store.getState().addPeak({ position: 383, limits: { position: [380, 386] } });
    const { peaks } = store.getState();
    store.getState().hydrateSettings({ metadata: { name: "Silicon" } }, { method: "curve_fit", peaks: [] });
    expect(store.getState()).toMatchObject({ ...own, fitMethod: "curve_fit", peaks });
  });

  it("reads the crop of older files, and a file whose crop is off", async () => {
    const store = await start();
    store.getState().hydrateSettings({ spectrum_cropping: { enabled: true, params: { min: 300, max: 500 } } });
    expect(store.getState().cropRange).toEqual([300, 500]);
    store.getState().hydrateSettings({ spectrum_cropping: { enabled: false, params: {} } });
    expect(store.getState().cropRange).toEqual([null, null]);
  });
});
