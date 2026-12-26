import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  AppSettings,
  BackgroundParams,
  DataFormat,
  FitMethod,
  FitSettings,
  FontSizes,
  LimitName,
  PeakLimits,
  PeakShape,
} from "@/types/api";
import { DEFAULT_BG_PARAMS, DEFAULT_FONTS } from "@/types/api";
import type { BackgroundRequest } from "@/api/background";
import { INITIAL_MVA, onlyResults, type MvaSlice } from "@/components/mva/state";
import type { CsvDialectPreference } from "@/lib/csvDialect";
import {
  fromFitSettings,
  makePeak,
  type DetectionState,
  type FitModelState,
  type LastFit,
  type PeakRow,
  type PeakSeed,
} from "@/lib/peakModel";

/** What was typed for the quantity on the map: wrong for another one, so each has its own. */
interface MapTyped {
  heatmapMin: number | null;
  heatmapMax: number | null;
  heatmapLabels: { title: string; colorbarLabel: string };
  surfaceCmin: number | null;
  surfaceCmax: number | null;
  surfaceLabels: { title: string; zLabel: string };
}

export interface AppState extends FitModelState, DetectionState {
  /** The workspace (= session) all of this belongs to; null until the server has answered once. */
  workspaceId: string | null;
  /** Goes up with every save. The copy of the browser and the one of the server carry it: the higher
   *  number is the later copy. */
  saves: number;

  // Data
  dataFormat: DataFormat;
  materialName: string;
  sampleCoords: [number, number] | null;

  // Background
  backgroundParams: BackgroundParams;
  excludedRegions: [number, number][];
  cosmicRayRemoval: boolean;
  /** What the server works with, while the page may show something that is not applied yet. */
  appliedBackground: BackgroundRequest;

  // Crop
  cropRange: [number | null, number | null];

  /** CSV separator for every table export. "auto" follows the system locale —
   *  Excel here splits on ";" and reads "," as the decimal mark, there on ",".
   *  The user can pin it; the export panel always shows what it resolved to. */
  csvDialect: CsvDialectPreference;
  /** The assistant may search papers on the internet. */
  searchPapers: boolean;

  // Fitting: the peak table and its options come from FitModelState and DetectionState
  /** Earlier versions of the peak table, newest last (not persisted). */
  peakHistory: PeakRow[][];
  lastFit: LastFit;

  // Publication figure
  publicationLabels: { title: string; xLabel: string; yLabel: string };
  publicationFonts: FontSizes;
  publicationColors: { data: string; fit: string };
  /** Per-peak colors. Index maps to peak number; extra slots are ignored. */
  peakColors: string[];
  /** Opacity of the translucent area under each peak, 0..1.
   *  Plotly.js has no native vertical gradient for scatter fills, so
   *  instead of faking one we let the user dial the intensity directly. */
  peakFillOpacity: number;

  // Every view of the map
  /** The quantity they show: chosen in one of them, it is the one of all. */
  mapParameter: string | null;
  /** What it stands for (`quantityOf`), as far as a view of the map has looked. */
  mapQuantity: string | null;
  /** Ranges and names typed for the quantities that were shown before. */
  mapTyped: Record<string, MapTyped>;

  // Heatmap
  heatmapColorscale: string;
  heatmapLabels: { title: string; xLabel: string; yLabel: string; colorbarLabel: string };
  heatmapFonts: FontSizes;
  heatmapInterpolation: "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)";
  heatmapMin: number | null;
  heatmapMax: number | null;
  heatmapShowValues: boolean;
  heatmapFreeZoom: boolean;
  /** Leave the pixels where the peak cannot be told from the noise out of every figure of the map. */
  hideNoise: boolean;

  // 3D Surface
  surfaceColorscale: string;
  surfaceCameraPreset: string;
  surfaceEye: { x: number; y: number; z: number };
  surfaceShowContours: boolean;
  surfaceOpacity: number;
  surfaceDownsample: boolean;
  surfaceMaxPoints: number;
  surfaceLabels: { title: string; xLabel: string; yLabel: string; zLabel: string };
  surfaceFonts: FontSizes;
  surfaceCmin: number | null;
  surfaceCmax: number | null;

  // Publication legend (a peak is named by its label in the peak table)
  publicationLegends: { data: string; fit: string; background: string };

  // Multivariate analysis
  mva: MvaSlice;

  // Actions
  setDataFormat: (f: DataFormat) => void;
  setMaterialName: (s: string) => void;
  setSampleCoords: (c: [number, number] | null) => void;
  setBackgroundParams: (p: Partial<BackgroundParams>) => void;
  setExcludedRegions: (r: [number, number][]) => void;
  addExcludedRegion: (r: [number, number]) => void;
  removeExcludedRegion: (index: number) => void;
  clearExcludedRegions: () => void;
  setAppliedBackground: (applied: BackgroundRequest) => void;
  setCosmicRayRemoval: (b: boolean) => void;
  setCropRange: (r: [number | null, number | null]) => void;
  setCsvDialect: (d: CsvDialectPreference) => void;
  setSearchPapers: (b: boolean) => void;
  setFitMethod: (m: FitMethod) => void;
  setPeakShape: (s: PeakShape) => void;
  setDetection: (d: Partial<DetectionState>) => void;
  setUseRigidConstraints: (b: boolean) => void;
  setMaxShift: (n: number | null) => void;
  /** Replace the peak table. Every change of the table can be undone. */
  setPeaks: (p: PeakRow[]) => void;
  addPeak: (p: PeakSeed) => void;
  updatePeak: (id: string, patch: Partial<Omit<PeakRow, "id">>) => void;
  removePeak: (id: string) => void;
  undoPeaks: () => void;
  setLastFit: (f: LastFit) => void;
  /** Take over a settings file the server has just applied; what it lacks stays as it is. */
  hydrateSettings: (settings: AppSettings, fit?: Partial<FitSettings>) => void;
  setPublicationLabels: (l: Partial<AppState["publicationLabels"]>) => void;
  setPublicationFonts: (f: Partial<FontSizes>) => void;
  setPublicationColors: (c: Partial<AppState["publicationColors"]>) => void;
  setPeakColor: (index: number, color: string) => void;
  setPeakColors: (colors: string[]) => void;
  setPeakFillOpacity: (opacity: number) => void;
  applyPeakPalette: (palette: string[]) => void;
  setMapParameter: (parameter: string, quantity?: string) => void;
  setHeatmapColorscale: (c: string) => void;
  setHeatmapLabels: (l: Partial<AppState["heatmapLabels"]>) => void;
  setHeatmapFonts: (f: Partial<FontSizes>) => void;
  setHeatmapInterpolation: (i: AppState["heatmapInterpolation"]) => void;
  setHeatmapRange: (min: number | null, max: number | null) => void;
  setHideNoise: (hide: boolean) => void;
  setHeatmapAdvanced: (opts: Partial<{
    showValues: boolean;
    freeZoom: boolean;
  }>) => void;
  setSurfaceColorscale: (c: string) => void;
  setSurfaceCameraPreset: (p: string) => void;
  setSurfaceEye: (e: { x: number; y: number; z: number }) => void;
  setSurfaceShowContours: (b: boolean) => void;
  setSurfaceOpacity: (n: number) => void;
  setSurfaceDownsample: (b: boolean) => void;
  setSurfaceMaxPoints: (n: number) => void;
  setSurfaceLabels: (l: Partial<AppState["surfaceLabels"]>) => void;
  setSurfaceFonts: (f: Partial<FontSizes>) => void;
  setSurfaceRange: (cmin: number | null, cmax: number | null) => void;
  setPublicationLegends: (l: Partial<AppState["publicationLegends"]>) => void;
  /** A new file: forget what belongs to the old one, keep the peak table and the options. */
  resetPipeline: () => void;

  /** Change some choices of the Multivariate page. Lists are replaced, not merged. */
  setMva: (patch: DeepPartial<MvaSlice>) => void;
  /** Forget the multivariate results that the server does not have for this version of the data. */
  matchMvaResults: (version: number, known: string[]) => void;
}

// Tiny DeepPartial without pulling in extra deps
type DeepPartial<T> = { [P in keyof T]?: T[P] extends object ? DeepPartial<T[P]> : T[P] };

function deepMerge<T>(base: T, patch: DeepPartial<T> | undefined): T {
  if (!patch) return base;
  if (Array.isArray(base) || typeof base !== "object" || base === null) return (patch as unknown) as T;
  const out: any = { ...(base as any) };
  for (const k of Object.keys(patch as any)) {
    const pv = (patch as any)[k];
    const bv = (base as any)[k];
    if (pv && typeof pv === "object" && !Array.isArray(pv) && bv && typeof bv === "object") {
      out[k] = deepMerge(bv, pv);
    } else {
      out[k] = pv;
    }
  }
  return out;
}

/** The state without the actions. */
type AppStateData = {
  [K in keyof AppState as AppState[K] extends (...args: never[]) => unknown ? never : K]: AppState[K];
};

/** How to fit is the user's own work: it goes with them from one file to the next. */
export const FIT_KEYS = [
  "peaks", "peakHistory", "fitMethod", "peakShape", "useRigidConstraints", "maxShift",
  "peakSensitivity", "minPeakWidth", "detectCount",
] as const satisfies readonly (keyof AppStateData)[];

/** Not part of an analysis, the same in every workspace: the user's taste, and the number of saves. */
export const PREFERENCE_KEYS = [
  "csvDialect", "searchPapers", "publicationFonts", "heatmapFonts", "surfaceFonts", "publicationColors",
  "peakColors", "peakFillOpacity", "saves",
] as const satisfies readonly (keyof AppStateData)[];

function pick<K extends keyof AppStateData>(s: AppStateData, keys: readonly K[]): Pick<AppStateData, K> {
  return Object.fromEntries(keys.map((key) => [key, s[key]])) as Pick<AppStateData, K>;
}

const INITIAL: AppStateData = {
  workspaceId: null,
  saves: 0,
  dataFormat: "Auto",
  materialName: "",
  sampleCoords: null,
  backgroundParams: DEFAULT_BG_PARAMS,
  excludedRegions: [],
  cosmicRayRemoval: true,
  appliedBackground: { params: DEFAULT_BG_PARAMS, excluded_regions: [], cosmic_ray_removal: true },
  cropRange: [null, null],
  csvDialect: "auto",
  searchPapers: false,         // it sends names and positions to others: the user switches it on
  fitMethod: "lmfit",
  peakShape: "lorentzian",
  peaks: [],
  peakHistory: [],
  lastFit: { ids: [], fittedAt: null },
  peakSensitivity: 0.05,
  minPeakWidth: 0,
  detectCount: null,
  useRigidConstraints: false,
  maxShift: null,
  publicationLabels: { title: "", xLabel: "Raman shift (cm^-1)", yLabel: "Intensity (a.u.)" },
  publicationFonts: { ...DEFAULT_FONTS },
  publicationColors: { data: "#1f77b4", fit: "#d62728" },
  peakColors: [],              // empty = use palette / Plotly default
  peakFillOpacity: 0.22,       // default matches the old "solid" fill
  mapParameter: null,
  mapQuantity: null,
  mapTyped: {},
  heatmapColorscale: "Viridis",
  heatmapLabels: { title: "", xLabel: "X Position (μm)", yLabel: "Y Position (μm)", colorbarLabel: "" },
  heatmapFonts: { ...DEFAULT_FONTS },
  heatmapInterpolation: "None",
  heatmapMin: null,
  heatmapMax: null,
  heatmapShowValues: true,
  heatmapFreeZoom: false,
  hideNoise: false,
  surfaceColorscale: "Viridis",
  surfaceCameraPreset: "Publication (45°)",
  surfaceEye: { x: 1.5, y: 1.5, z: 1.2 },
  surfaceShowContours: false,
  surfaceOpacity: 1.0,
  surfaceDownsample: true,
  surfaceMaxPoints: 10000,
  surfaceLabels: { title: "", xLabel: "X Position (μm)", yLabel: "Y Position (μm)", zLabel: "" },
  surfaceFonts: { ...DEFAULT_FONTS },
  surfaceCmin: null,
  surfaceCmax: null,
  publicationLegends: {
    data: "Experimental Data",
    fit: "Total Fit",
    background: "",
  },
  mva: INITIAL_MVA,
};

export const fitOptions = (s: AppStateData) => pick(s, FIT_KEYS);

/** For a new file or a new workspace: what belongs to the old file is forgotten, the peak table
 *  and the options go along. */
export const freshAnalysis = (s: AppStateData): AppStateData => ({
  ...INITIAL, ...fitOptions(s), ...pick(s, PREFERENCE_KEYS), workspaceId: s.workspaceId,
});

const typedOnMap = (s: AppStateData): MapTyped => ({
  heatmapMin: s.heatmapMin, heatmapMax: s.heatmapMax, surfaceCmin: s.surfaceCmin, surfaceCmax: s.surfaceCmax,
  heatmapLabels: { title: s.heatmapLabels.title, colorbarLabel: s.heatmapLabels.colorbarLabel },
  surfaceLabels: { title: s.surfaceLabels.title, zLabel: s.surfaceLabels.zLabel },
});

/** A changed peak table, with the previous one kept for "Undo". */
const withPeaks = (s: AppState, peaks: PeakRow[]) => ({
  peaks,
  peakHistory: [...s.peakHistory, s.peaks].slice(-50),
});

/** v5: one peak table instead of a list of start values and a separate list of limits. */
function migrateToPeakTable(old: any): void {
  if (old.peakSelectionMode === "manual") {
    old.peaks = (old.manualPeaks ?? []).map((p: any, i: number) => {
      // Typing one limit also stored the others as the page proposed them.
      const proposed: PeakLimits = {
        amplitude: [0, p.amplitude * 1.5],
        position: [p.position - 10, p.position + 10],
        width: [p.width * 0.5, p.width * 2],
      };
      const typed = Object.entries((old.rigidConstraints?.[i] ?? {}) as PeakLimits).filter(
        ([name, pair]) => String(pair) !== String(proposed[name as LimitName]),
      );
      return makePeak({
        position: p.position,
        width: p.width,
        label: old.peakAssignments?.[i] ?? "",
        limits: Object.fromEntries(typed),
      });
    });
  } else if (old.numPeaks && old.numPeaks !== 2) {
    old.detectCount = old.numPeaks;     // 2 was the default, not a choice
  }
  for (const key of ["numPeaks", "peakSelectionMode", "manualPeaks", "selectedPeaks",
    "literaturePeaks", "rigidConstraints", "globalBaseline", "peakAssignments", "backgroundApplied"]) {
    delete old[key];
  }
  old.minPeakWidth = 0;                 // was a number of points, now a FWHM in cm⁻¹
  // The old default: empty now stands for the name of the method, e.g. "SNIP Background".
  if (old.publicationLegends?.background === "Background") old.publicationLegends.background = "";
  // The old default, chosen for an arPLS that did not work.
  if (old.backgroundParams?.lambda_val === 1000) old.backgroundParams.lambda_val = DEFAULT_BG_PARAMS.lambda_val;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      ...INITIAL,
      setDataFormat: (dataFormat) => set({ dataFormat }),
      setMaterialName: (materialName) => set({ materialName }),
      setSampleCoords: (sampleCoords) => set({ sampleCoords }),
      setBackgroundParams: (p) =>
        set((s) => ({ backgroundParams: { ...s.backgroundParams, ...p } })),
      setExcludedRegions: (excludedRegions) => set({ excludedRegions }),
      addExcludedRegion: (r) =>
        set((s) => ({ excludedRegions: [...s.excludedRegions, r] })),
      removeExcludedRegion: (index) =>
        set((s) => ({ excludedRegions: s.excludedRegions.filter((_, i) => i !== index) })),
      clearExcludedRegions: () => set({ excludedRegions: [] }),
      setAppliedBackground: (appliedBackground) => set({ appliedBackground }),
      setCosmicRayRemoval: (cosmicRayRemoval) => set({ cosmicRayRemoval }),
      setCropRange: (cropRange) => set({ cropRange }),
      setCsvDialect: (csvDialect) => set({ csvDialect }),
      setSearchPapers: (searchPapers) => set({ searchPapers }),
      setFitMethod: (fitMethod) => set({ fitMethod }),
      setPeakShape: (peakShape) => set({ peakShape }),
      setDetection: (detection) => set(detection),
      setUseRigidConstraints: (useRigidConstraints) => set({ useRigidConstraints }),
      setMaxShift: (maxShift) => set({ maxShift }),
      setPeaks: (peaks) => set((s) => withPeaks(s, peaks)),
      addPeak: (seed) => set((s) => withPeaks(s, [...s.peaks, makePeak(seed)])),
      updatePeak: (id, patch) =>
        set((s) => withPeaks(s, s.peaks.map((p) => (p.id === id ? { ...p, ...patch } : p)))),
      removePeak: (id) => set((s) => withPeaks(s, s.peaks.filter((p) => p.id !== id))),
      undoPeaks: () =>
        set((s) =>
          s.peakHistory.length
            ? { peaks: s.peakHistory[s.peakHistory.length - 1], peakHistory: s.peakHistory.slice(0, -1) }
            : {},
        ),
      setLastFit: (lastFit) => set({ lastFit }),
      hydrateSettings: (settings, fit) =>
        set((s) => {
          const { background_subtraction: background, spectrum_cropping: crop } = settings;
          const { peaks, ...options } = fit ? fromFitSettings(fit) : { peaks: undefined };
          const range = crop?.enabled ? crop.params : undefined;
          const [min, max] = Array.isArray(range) ? range : [range?.min, range?.max];
          const appliedBackground = {
            ...s.appliedBackground,
            ...(background
              ? {
                  // Switched off means that the spectra are used as they are, whatever method the file names.
                  params: {
                    ...DEFAULT_BG_PARAMS, ...background.params, ...(background.enabled ? {} : { method: "None" as const }),
                  },
                  excluded_regions: background.excluded_regions ?? [],
                }
              : {}),
            ...(settings.cosmic_ray_removal === undefined ? {} : { cosmic_ray_removal: settings.cosmic_ray_removal }),
          };
          return {
            ...options,
            ...(peaks ? withPeaks(s, peaks) : {}),
            appliedBackground,
            ...(background
              ? { backgroundParams: appliedBackground.params, excludedRegions: appliedBackground.excluded_regions }
              : {}),
            ...(crop ? { cropRange: [min ?? null, max ?? null] as [number | null, number | null] } : {}),
            ...(settings.cosmic_ray_removal === undefined ? {} : { cosmicRayRemoval: settings.cosmic_ray_removal }),
          };
        }),
      setPublicationLabels: (l) =>
        set((s) => ({ publicationLabels: { ...s.publicationLabels, ...l } })),
      setPublicationFonts: (f) =>
        set((s) => ({ publicationFonts: { ...s.publicationFonts, ...f } })),
      setPublicationColors: (c) =>
        set((s) => ({ publicationColors: { ...s.publicationColors, ...c } })),
      setPeakColor: (index, color) =>
        set((s) => {
          const next = [...s.peakColors];
          while (next.length <= index) next.push("");
          next[index] = color;
          return { peakColors: next };
        }),
      setPeakColors: (colors) => set({ peakColors: colors }),
      setPeakFillOpacity: (opacity) =>
        set({ peakFillOpacity: Math.max(0, Math.min(1, opacity)) }),
      applyPeakPalette: (palette) => set({ peakColors: [...palette] }),
      setMapParameter: (mapParameter, mapQuantity) =>
        set((s) => {
          const nothing = typedOnMap(INITIAL);
          const { [s.mapQuantity ?? ""]: _, ...mapTyped } = s.mapTyped;
          const typed = typedOnMap(s);
          if (s.mapQuantity && JSON.stringify(typed) !== JSON.stringify(nothing)) mapTyped[s.mapQuantity] = typed;
          const { heatmapLabels, surfaceLabels, ...ranges } = mapTyped[mapQuantity ?? ""] ?? nothing;
          return {
            mapParameter, mapQuantity: mapQuantity ?? null, mapTyped, ...ranges,
            heatmapLabels: { ...s.heatmapLabels, ...heatmapLabels },
            surfaceLabels: { ...s.surfaceLabels, ...surfaceLabels },
          };
        }),
      setHeatmapColorscale: (heatmapColorscale) => set({ heatmapColorscale }),
      setHeatmapLabels: (l) =>
        set((s) => ({ heatmapLabels: { ...s.heatmapLabels, ...l } })),
      setHeatmapFonts: (f) => set((s) => ({ heatmapFonts: { ...s.heatmapFonts, ...f } })),
      setHeatmapInterpolation: (heatmapInterpolation) => set({ heatmapInterpolation }),
      setHeatmapRange: (heatmapMin, heatmapMax) => set({ heatmapMin, heatmapMax }),
      setHideNoise: (hideNoise) => set({ hideNoise }),
      setHeatmapAdvanced: (opts) =>
        set((s) => ({
          heatmapShowValues: opts.showValues ?? s.heatmapShowValues,
          heatmapFreeZoom: opts.freeZoom ?? s.heatmapFreeZoom,
        })),
      setSurfaceColorscale: (surfaceColorscale) => set({ surfaceColorscale }),
      setSurfaceCameraPreset: (surfaceCameraPreset) => set({ surfaceCameraPreset }),
      setSurfaceEye: (surfaceEye) => set({ surfaceEye }),
      setSurfaceShowContours: (surfaceShowContours) => set({ surfaceShowContours }),
      setSurfaceOpacity: (surfaceOpacity) => set({ surfaceOpacity }),
      setSurfaceDownsample: (surfaceDownsample) => set({ surfaceDownsample }),
      setSurfaceMaxPoints: (surfaceMaxPoints) => set({ surfaceMaxPoints }),
      setSurfaceLabels: (l) => set((s) => ({ surfaceLabels: { ...s.surfaceLabels, ...l } })),
      setSurfaceFonts: (f) => set((s) => ({ surfaceFonts: { ...s.surfaceFonts, ...f } })),
      setSurfaceRange: (surfaceCmin, surfaceCmax) => set({ surfaceCmin, surfaceCmax }),
      setPublicationLegends: (l) =>
        set((s) => ({ publicationLegends: { ...s.publicationLegends, ...l } })),
      resetPipeline: () => set(freshAnalysis),

      setMva: (patch) => set((s) => ({ mva: deepMerge(s.mva, patch) })),
      matchMvaResults: (data_version, known) => set((s) => ({ mva: { ...onlyResults(s.mva, known), data_version } })),
    }),
    {
      name: "nitida.appStore",
      version: 6,
      migrate: (persisted: any, version) => {
        // v1 → v2: introduce peakShape (default lorentzian). Older saved state won't
        // have it so we inject the default explicitly instead of relying on TS default.
        if (version < 2 && persisted && typeof persisted === "object") {
          if (persisted.peakShape === undefined) persisted.peakShape = "lorentzian";
          if (persisted.cosmicRayRemoval === undefined) persisted.cosmicRayRemoval = true;
        }
        // v3 → v4: the CSV separator preference. Existing installs default to
        // "auto" (follow the locale), which is what they effectively had — except
        // that "auto" now actually looks at the locale instead of always writing
        // commas. resolveCsvDialect() treats a missing value the same way.
        if (version < 4 && persisted && typeof persisted === "object") {
          if (persisted.csvDialect === undefined) persisted.csvDialect = "auto";
        }
        if (version < 5 && persisted && typeof persisted === "object") migrateToPeakTable(persisted);
        // v6: other choices on the Multivariate page, one quantity for all the views of the map. The old
        // ones were for a file that has to be loaded again anyway, and its classes may be on the wrong pixels.
        if (version < 6 && persisted && typeof persisted === "object") {
          persisted.mva = INITIAL.mva;
          delete persisted.heatmapParameter;
          delete persisted.surfaceParameter;
        }
        return persisted;
      },
      partialize: (s) => {
        // Not the undo history. Which of the multivariate results there still are, the server will say.
        const { mva, peakHistory: _, ...rest } = s as any;
        return { ...rest, mva: { ...mva, data_version: null } } as any;
      },
    },
  ),
);

/** The analysis in this window, without the user's preferences, as the server keeps it with the workspace. */
export interface SavedAnalysis {
  version: number;
  state: Record<string, unknown>;
}

export function analysisState(): SavedAnalysis {
  const { partialize, version } = useAppStore.persist.getOptions();
  const state: Record<string, unknown> = { ...partialize!(useAppStore.getState()) };
  for (const key of [...PREFERENCE_KEYS, "workspaceId"]) delete state[key];
  return { version: version!, state };
}

/** A saved analysis as the state of this window; without one, an empty analysis. */
export function analysisFrom(saved?: SavedAnalysis): AppStateData {
  const { migrate, version } = useAppStore.persist.getOptions();
  const state = saved && saved.version !== version ? migrate!(saved.state, saved.version) : saved?.state;
  return { ...INITIAL, ...(state as Partial<AppStateData>) };
}
