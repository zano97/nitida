import { create } from "zustand";
import { persist } from "zustand/middleware";
import type {
  BackgroundParams,
  DataFormat,
  FitMethod,
  FontSizes,
  PeakInfo,
  PeakShape,
} from "@/types/api";
import { DEFAULT_BG_PARAMS, DEFAULT_FONTS } from "@/types/api";
import type { CsvDialectPreference } from "@/lib/csvDialect";

export interface ManualPeak {
  amplitude: number;
  position: number;
  width: number;
}

export interface RigidConstraints {
  amplitude: [number, number];
  position: [number, number];
  width: [number, number];
}

export type PeakSelectionMode = "auto" | "manual" | "literature";

// --- Multivariate analysis (new tab) -----------------------------------
export type MvaFeatureMode = "full_spectra" | "bands" | "peak_params";
export type MvaBandSubmode = "uniform" | "custom" | "keypoints";
export type MvaAggregator = "mean" | "median" | "sum" | "integral" | "max";

export interface MvaCustomBin { id: string; min: number; max: number; name?: string }
export interface MvaKeypoint  { shift: number; tolerance: number }
export interface MvaDerivedFeature { id: string; name: string; expression: string }
export interface MvaPLSDAClass { id: string; name: string; color: string; row_ids: number[] }

export interface MvaSlice {
  activeTab: "feature" | "preprocess" | "unsupervised" | "clustering" | "correlation" | "supervised";
  feature: {
    mode: MvaFeatureMode;
    full_spectra: {
      grid_mode: "auto" | "explicit";
      grid_min: number | null; grid_max: number | null; grid_n: number | null;
    };
    bands: {
      submode: MvaBandSubmode;
      aggregator: MvaAggregator;
      uniform: { start: number | null; stop: number | null; width: number | null };
      custom: MvaCustomBin[];
      keypoints: MvaKeypoint[];
    };
    peak_params: {
      selected: string[];
      derived: MvaDerivedFeature[];
    };
    reference_spectrum: "mean" | "median" | { kind: "pixel"; index: number };
    // runtime (not persisted)
    result_summary: null | {
      feature_matrix_id: string; signature: string; n_rows: number; n_cols: number;
      nan_row_count: number; feature_kind: string; has_xy: boolean; data_mode: string;
      feature_axis: (number | string)[];
    };
    draw_mode: boolean;
  };
  preprocessing: {
    scaling: "none" | "mean_center" | "autoscale" | "pareto" | "snv" | "msc" | "vector_norm";
    row_norm: "none" | "total_area" | "max" | "vector";
    nan_policy: "drop_row" | "impute_mean" | "impute_median" | "zero";
    enforce_nonneg: boolean;
  };
  unsupervised: {
    method: "pca" | "nmf" | "vca" | "mcr" | "umap" | "tsne";
    pca:  { n_components: number; svd_solver: "auto" | "randomized" | "full" };
    nmf:  { n_components: number; init: "nndsvd" | "random"; solver: "cd" | "mu"; beta_loss: "frobenius" | "kullback-leibler"; max_iter: number; alpha_W: number; alpha_H: number; l1_ratio: number };
    vca:  { n_components: number; snr_input: number | null };
    mcr:  { n_components: number; max_iter: number; tol_err: number };
    umap: { n_neighbors: number; min_dist: number; metric: string; n_components: 2 | 3; pca_preprocess: boolean; n_pcs: number };
    tsne: { perplexity: number; learning_rate: number | "auto"; init: "pca" | "random"; n_components: 2 | 3; pca_preprocess: boolean; n_pcs: number };
    random_state: number;
    // runtime (not persisted). `model_id` is the CURRENTLY ACTIVE model for
    // the selected `method`; `model_ids_by_method` remembers the last model
    // for each method so switching tabs doesn't discard previous results.
    model_id: string | null;
    active_job_id: string | null;
    model_ids_by_method: Partial<Record<"pca" | "nmf" | "vca" | "mcr" | "umap" | "tsne", string | null>>;
    active_jobs_by_method: Partial<Record<"pca" | "nmf" | "vca" | "mcr" | "umap" | "tsne", string | null>>;
  };
  clustering: {
    source: { kind: "X" | "pca" | "umap" | "tsne"; n_dims: number | null };
    algorithm: "kmeans" | "gmm" | "agglomerative" | "hdbscan" | "spectral";
    k: number;
    kmeans:         { n_init: number };
    gmm:            { covariance_type: "full" | "tied" | "diag" | "spherical" };
    agglomerative:  { linkage: "ward" | "average" | "complete" | "single"; metric: string };
    hdbscan:        { min_cluster_size: number; min_samples: number | null; metric: string };
    spectral:       { affinity: string; n_neighbors: number };
    k_sweep: { enabled: boolean; k_min: number; k_max: number };
    random_state: number;
    // runtime
    model_id: string | null;
    active_job_id: string | null;
  };
  correlation: {
    feature_source_kind: "X" | "pca" | "X_subset";
    feature_source_model_id: string | null;
    feature_cols: (number | string)[];
    targets: { id: string; name: string; kind: "raw_column" | "expression"; value: string }[];
    method: "pearson" | "spearman" | "kendall";
    fdr_correction: "none" | "bh";
    // runtime
    last_result: null | {
      feature_names: string[];
      target_names: string[];
      correlation: number[][];
      p_values: number[][];
      q_values: number[][] | null;
    };
  };
  supervised: {
    label_mode: "manual_table" | "spatial_selection";
    classes: MvaPLSDAClass[];
    n_components: number;
    cv: { folds: number; stratified: boolean; repeats: number };
    permutation: { enabled: boolean; n_permutations: number };
    random_state: number;
    // runtime
    model_id: string | null;
    active_job_id: string | null;
  };
}


interface AppState {
  // Data
  dataFormat: DataFormat;
  materialName: string;
  sampleCoords: [number, number] | null;

  // Background
  backgroundParams: BackgroundParams;
  excludedRegions: [number, number][];
  backgroundApplied: boolean;
  cosmicRayRemoval: boolean;

  // Crop
  cropRange: [number | null, number | null];

  /** CSV separator for every table export. "auto" follows the system locale —
   *  Excel here splits on ";" and reads "," as the decimal mark, there on ",".
   *  The user can pin it; the export panel always shows what it resolved to. */
  csvDialect: CsvDialectPreference;

  // Fitting
  fitMethod: FitMethod;
  peakShape: PeakShape;
  numPeaks: number;
  peakSelectionMode: PeakSelectionMode;
  peakSensitivity: number;
  minPeakWidth: number;
  manualPeaks: ManualPeak[];
  selectedPeaks: PeakInfo[];
  literaturePeaks: PeakInfo[];
  useRigidConstraints: boolean;
  rigidConstraints: Record<number, RigidConstraints>;
  globalBaseline: number;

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

  // Heatmap
  heatmapParameter: string | null;
  heatmapColorscale: string;
  heatmapLabels: { title: string; xLabel: string; yLabel: string; colorbarLabel: string };
  heatmapFonts: FontSizes;
  heatmapInterpolation: "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)";
  heatmapMin: number | null;
  heatmapMax: number | null;
  heatmapShowGrid: boolean;
  heatmapShowValues: boolean;
  heatmapHighRes: boolean;
  heatmapFreeZoom: boolean;

  // 3D Surface
  surfaceParameter: string | null;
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

  // Publication legend & peak assignments
  publicationLegends: { data: string; fit: string; background: string; peaks: string[] };
  peakAssignments: string[];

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
  setBackgroundApplied: (b: boolean) => void;
  setCosmicRayRemoval: (b: boolean) => void;
  setCropRange: (r: [number | null, number | null]) => void;
  setCsvDialect: (d: CsvDialectPreference) => void;
  setFitMethod: (m: FitMethod) => void;
  setPeakShape: (s: PeakShape) => void;
  setNumPeaks: (n: number) => void;
  setPeakSelectionMode: (m: PeakSelectionMode) => void;
  setPeakSensitivity: (n: number) => void;
  setMinPeakWidth: (n: number) => void;
  setManualPeaks: (p: ManualPeak[]) => void;
  setSelectedPeaks: (p: PeakInfo[]) => void;
  setLiteraturePeaks: (p: PeakInfo[]) => void;
  setUseRigidConstraints: (b: boolean) => void;
  setRigidConstraints: (r: Record<number, RigidConstraints>) => void;
  setGlobalBaseline: (n: number) => void;
  setPublicationLabels: (l: Partial<AppState["publicationLabels"]>) => void;
  setPublicationFonts: (f: Partial<FontSizes>) => void;
  setPublicationColors: (c: Partial<AppState["publicationColors"]>) => void;
  setPeakColor: (index: number, color: string) => void;
  setPeakColors: (colors: string[]) => void;
  setPeakFillOpacity: (opacity: number) => void;
  applyPeakPalette: (palette: string[]) => void;
  setHeatmapParameter: (p: string | null) => void;
  setHeatmapColorscale: (c: string) => void;
  setHeatmapLabels: (l: Partial<AppState["heatmapLabels"]>) => void;
  setHeatmapFonts: (f: Partial<FontSizes>) => void;
  setHeatmapInterpolation: (i: AppState["heatmapInterpolation"]) => void;
  setHeatmapRange: (min: number | null, max: number | null) => void;
  setHeatmapAdvanced: (opts: Partial<{
    showGrid: boolean;
    showValues: boolean;
    highRes: boolean;
    freeZoom: boolean;
  }>) => void;
  setSurfaceParameter: (p: string | null) => void;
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
  setPeakAssignment: (index: number, name: string) => void;
  setPeakAssignments: (names: string[]) => void;
  resetPipeline: () => void;

  // Multivariate setters
  setMvaActiveTab: (t: MvaSlice["activeTab"]) => void;
  setMvaFeature: (p: DeepPartial<MvaSlice["feature"]>) => void;
  addMvaCustomBin: (b: MvaCustomBin) => void;
  removeMvaCustomBin: (id: string) => void;
  clearMvaCustomBins: () => void;
  addMvaKeypoint: (k: MvaKeypoint) => void;
  removeMvaKeypoint: (index: number) => void;
  addMvaDerivedFeature: (d: MvaDerivedFeature) => void;
  removeMvaDerivedFeature: (id: string) => void;
  setMvaPreprocessing: (p: Partial<MvaSlice["preprocessing"]>) => void;
  setMvaUnsupervised: (p: DeepPartial<MvaSlice["unsupervised"]>) => void;
  setMvaClustering: (p: DeepPartial<MvaSlice["clustering"]>) => void;
  setMvaCorrelation: (p: DeepPartial<MvaSlice["correlation"]>) => void;
  setMvaSupervised: (p: DeepPartial<MvaSlice["supervised"]>) => void;
  addMvaClass: (c: MvaPLSDAClass) => void;
  removeMvaClass: (id: string) => void;
  clearMvaRuntime: () => void;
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

type AppStateData = Omit<AppState,
  | "setDataFormat" | "setMaterialName" | "setSampleCoords" | "setBackgroundParams"
  | "setExcludedRegions" | "addExcludedRegion" | "removeExcludedRegion" | "clearExcludedRegions"
  | "setBackgroundApplied" | "setCosmicRayRemoval" | "setCropRange" | "setCsvDialect" | "setFitMethod" | "setPeakShape" | "setNumPeaks" | "setPeakSelectionMode"
  | "setPeakSensitivity" | "setMinPeakWidth" | "setManualPeaks" | "setSelectedPeaks"
  | "setLiteraturePeaks" | "setUseRigidConstraints" | "setRigidConstraints" | "setGlobalBaseline"
  | "setPublicationLabels" | "setPublicationFonts" | "setPublicationColors"
  | "setPeakColor" | "setPeakColors" | "setPeakFillOpacity" | "applyPeakPalette"
  | "setHeatmapParameter"
  | "setHeatmapColorscale" | "setHeatmapLabels" | "setHeatmapFonts" | "setHeatmapInterpolation"
  | "setHeatmapRange" | "setHeatmapAdvanced" | "setSurfaceParameter" | "setSurfaceColorscale"
  | "setSurfaceCameraPreset" | "setSurfaceEye" | "setSurfaceShowContours" | "setSurfaceOpacity"
  | "setSurfaceDownsample" | "setSurfaceMaxPoints" | "setSurfaceLabels" | "setSurfaceFonts"
  | "setSurfaceRange" | "setPublicationLegends" | "setPeakAssignment" | "setPeakAssignments"
  | "resetPipeline"
  // Multivariate setters — excluded from persisted data type
  | "setMvaActiveTab" | "setMvaFeature" | "addMvaCustomBin" | "removeMvaCustomBin"
  | "clearMvaCustomBins" | "addMvaKeypoint" | "removeMvaKeypoint"
  | "addMvaDerivedFeature" | "removeMvaDerivedFeature" | "setMvaPreprocessing"
  | "setMvaUnsupervised" | "setMvaClustering" | "setMvaCorrelation"
  | "setMvaSupervised" | "addMvaClass" | "removeMvaClass" | "clearMvaRuntime"
>;

const INITIAL: AppStateData = {
  dataFormat: "Auto",
  materialName: "",
  sampleCoords: null,
  backgroundParams: DEFAULT_BG_PARAMS,
  excludedRegions: [],
  backgroundApplied: false,
  cosmicRayRemoval: true,
  cropRange: [null, null],
  csvDialect: "auto",
  fitMethod: "lmfit",
  peakShape: "lorentzian",
  numPeaks: 2,
  peakSelectionMode: "auto",
  peakSensitivity: 0.05,
  minPeakWidth: 5,
  manualPeaks: [],
  selectedPeaks: [],
  literaturePeaks: [],
  useRigidConstraints: false,
  rigidConstraints: {},
  globalBaseline: 0,
  publicationLabels: { title: "", xLabel: "Raman shift (cm^-1)", yLabel: "Intensity (a.u.)" },
  publicationFonts: { ...DEFAULT_FONTS },
  publicationColors: { data: "#1f77b4", fit: "#d62728" },
  peakColors: [],              // empty = use palette / Plotly default
  peakFillOpacity: 0.22,       // default matches the old "solid" fill
  heatmapParameter: null,
  heatmapColorscale: "Viridis",
  heatmapLabels: { title: "", xLabel: "X Position (μm)", yLabel: "Y Position (μm)", colorbarLabel: "" },
  heatmapFonts: { ...DEFAULT_FONTS },
  heatmapInterpolation: "None",
  heatmapMin: null,
  heatmapMax: null,
  heatmapShowGrid: true,
  heatmapShowValues: true,
  heatmapHighRes: true,
  heatmapFreeZoom: false,
  surfaceParameter: null,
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
    background: "Background",
    peaks: [],
  },
  peakAssignments: [],
  mva: {
    activeTab: "feature",
    feature: {
      mode: "full_spectra",
      full_spectra: { grid_mode: "auto", grid_min: null, grid_max: null, grid_n: null },
      bands: {
        submode: "uniform",
        aggregator: "mean",
        uniform: { start: null, stop: null, width: null },
        custom: [],
        keypoints: [],
      },
      peak_params: { selected: [], derived: [] },
      reference_spectrum: "mean",
      result_summary: null,
      draw_mode: false,
    },
    preprocessing: {
      scaling: "autoscale",
      row_norm: "none",
      nan_policy: "drop_row",
      enforce_nonneg: false,
    },
    unsupervised: {
      method: "pca",
      pca:  { n_components: 5, svd_solver: "auto" },
      nmf:  { n_components: 3, init: "nndsvd", solver: "cd", beta_loss: "frobenius", max_iter: 500, alpha_W: 0, alpha_H: 0, l1_ratio: 0 },
      vca:  { n_components: 3, snr_input: null },
      mcr:  { n_components: 3, max_iter: 100, tol_err: 1e-6 },
      // pca_preprocess=true by default: on Raman spectra (500-dim typical),
      // reducing to 50 PCs preserves ~99% variance but makes UMAP ~10×
      // faster. Chemometrics standard practice. Users can disable in the
      // Advanced panel if they need to UMAP raw spectra.
      umap: { n_neighbors: 15, min_dist: 0.1, metric: "euclidean", n_components: 2, pca_preprocess: true, n_pcs: 50 },
      tsne: { perplexity: 30, learning_rate: "auto", init: "pca", n_components: 2, pca_preprocess: true, n_pcs: 50 },
      random_state: 42,
      model_id: null,
      active_job_id: null,
      model_ids_by_method: {},
      active_jobs_by_method: {},
    },
    clustering: {
      source: { kind: "X", n_dims: null },
      algorithm: "kmeans",
      k: 3,
      kmeans:        { n_init: 10 },
      gmm:           { covariance_type: "full" },
      agglomerative: { linkage: "ward", metric: "euclidean" },
      hdbscan:       { min_cluster_size: 15, min_samples: null, metric: "euclidean" },
      spectral:      { affinity: "nearest_neighbors", n_neighbors: 10 },
      k_sweep: { enabled: false, k_min: 2, k_max: 10 },
      random_state: 42,
      model_id: null,
      active_job_id: null,
    },
    correlation: {
      feature_source_kind: "X",
      feature_source_model_id: null,
      feature_cols: [],
      targets: [],
      method: "pearson",
      fdr_correction: "none",
      last_result: null,
    },
    supervised: {
      label_mode: "manual_table",
      classes: [],
      n_components: 3,
      cv: { folds: 5, stratified: true, repeats: 1 },
      permutation: { enabled: false, n_permutations: 100 },
      random_state: 42,
      model_id: null,
      active_job_id: null,
    },
  },
};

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
      setBackgroundApplied: (backgroundApplied) => set({ backgroundApplied }),
      setCosmicRayRemoval: (cosmicRayRemoval) => set({ cosmicRayRemoval }),
      setCropRange: (cropRange) => set({ cropRange }),
      setCsvDialect: (csvDialect) => set({ csvDialect }),
      setFitMethod: (fitMethod) => set({ fitMethod }),
      setPeakShape: (peakShape) => set({ peakShape }),
      setNumPeaks: (numPeaks) => set({ numPeaks }),
      setPeakSelectionMode: (peakSelectionMode) => set({ peakSelectionMode }),
      setPeakSensitivity: (peakSensitivity) => set({ peakSensitivity }),
      setMinPeakWidth: (minPeakWidth) => set({ minPeakWidth }),
      setManualPeaks: (manualPeaks) => set({ manualPeaks }),
      setSelectedPeaks: (selectedPeaks) => set({ selectedPeaks }),
      setLiteraturePeaks: (literaturePeaks) => set({ literaturePeaks }),
      setUseRigidConstraints: (useRigidConstraints) => set({ useRigidConstraints }),
      setRigidConstraints: (rigidConstraints) => set({ rigidConstraints }),
      setGlobalBaseline: (globalBaseline) => set({ globalBaseline }),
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
      setHeatmapParameter: (heatmapParameter) => set({ heatmapParameter }),
      setHeatmapColorscale: (heatmapColorscale) => set({ heatmapColorscale }),
      setHeatmapLabels: (l) =>
        set((s) => ({ heatmapLabels: { ...s.heatmapLabels, ...l } })),
      setHeatmapFonts: (f) => set((s) => ({ heatmapFonts: { ...s.heatmapFonts, ...f } })),
      setHeatmapInterpolation: (heatmapInterpolation) => set({ heatmapInterpolation }),
      setHeatmapRange: (heatmapMin, heatmapMax) => set({ heatmapMin, heatmapMax }),
      setHeatmapAdvanced: (opts) =>
        set((s) => ({
          heatmapShowGrid: opts.showGrid ?? s.heatmapShowGrid,
          heatmapShowValues: opts.showValues ?? s.heatmapShowValues,
          heatmapHighRes: opts.highRes ?? s.heatmapHighRes,
          heatmapFreeZoom: opts.freeZoom ?? s.heatmapFreeZoom,
        })),
      setSurfaceParameter: (surfaceParameter) => set({ surfaceParameter }),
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
      setPeakAssignment: (index, name) =>
        set((s) => {
          const cp = [...s.peakAssignments];
          cp[index] = name;
          return { peakAssignments: cp };
        }),
      setPeakAssignments: (peakAssignments) => set({ peakAssignments }),
      resetPipeline: () =>
        set((s) => ({
          ...INITIAL,
          // keep user-configured presentation settings across reload
          csvDialect: s.csvDialect,
          publicationFonts: s.publicationFonts,
          heatmapFonts: s.heatmapFonts,
          surfaceFonts: s.surfaceFonts,
          publicationColors: s.publicationColors,
          peakColors: s.peakColors,
          peakFillOpacity: s.peakFillOpacity,
        })),

      // ---------------- Multivariate setters ----------------
      setMvaActiveTab: (t) => set((s) => ({ mva: { ...s.mva, activeTab: t } })),
      setMvaFeature: (p) => set((s) => ({ mva: { ...s.mva, feature: deepMerge(s.mva.feature, p) } })),
      addMvaCustomBin: (b) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, bands: { ...s.mva.feature.bands, custom: [...s.mva.feature.bands.custom, b] } } },
      })),
      removeMvaCustomBin: (id) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, bands: { ...s.mva.feature.bands, custom: s.mva.feature.bands.custom.filter((x) => x.id !== id) } } },
      })),
      clearMvaCustomBins: () => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, bands: { ...s.mva.feature.bands, custom: [] } } },
      })),
      addMvaKeypoint: (k) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, bands: { ...s.mva.feature.bands, keypoints: [...s.mva.feature.bands.keypoints, k] } } },
      })),
      removeMvaKeypoint: (i) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, bands: { ...s.mva.feature.bands, keypoints: s.mva.feature.bands.keypoints.filter((_, idx) => idx !== i) } } },
      })),
      addMvaDerivedFeature: (d) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, peak_params: { ...s.mva.feature.peak_params, derived: [...s.mva.feature.peak_params.derived, d] } } },
      })),
      removeMvaDerivedFeature: (id) => set((s) => ({
        mva: { ...s.mva, feature: { ...s.mva.feature, peak_params: { ...s.mva.feature.peak_params, derived: s.mva.feature.peak_params.derived.filter((x) => x.id !== id) } } },
      })),
      setMvaPreprocessing: (p) => set((s) => ({ mva: { ...s.mva, preprocessing: { ...s.mva.preprocessing, ...p } } })),
      setMvaUnsupervised: (p) => set((s) => ({ mva: { ...s.mva, unsupervised: deepMerge(s.mva.unsupervised, p) } })),
      setMvaClustering: (p) => set((s) => ({ mva: { ...s.mva, clustering: deepMerge(s.mva.clustering, p) } })),
      setMvaCorrelation: (p) => set((s) => ({ mva: { ...s.mva, correlation: deepMerge(s.mva.correlation, p) } })),
      setMvaSupervised: (p) => set((s) => ({ mva: { ...s.mva, supervised: deepMerge(s.mva.supervised, p) } })),
      addMvaClass: (c) => set((s) => ({ mva: { ...s.mva, supervised: { ...s.mva.supervised, classes: [...s.mva.supervised.classes, c] } } })),
      removeMvaClass: (id) => set((s) => ({ mva: { ...s.mva, supervised: { ...s.mva.supervised, classes: s.mva.supervised.classes.filter((c) => c.id !== id) } } })),
      clearMvaRuntime: () => set((s) => ({
        mva: {
          ...s.mva,
          feature:      { ...s.mva.feature, result_summary: null, draw_mode: false },
          unsupervised: {
            ...s.mva.unsupervised,
            model_id: null, active_job_id: null,
            model_ids_by_method: {}, active_jobs_by_method: {},
          },
          clustering:   { ...s.mva.clustering, model_id: null, active_job_id: null },
          correlation:  { ...s.mva.correlation, last_result: null },
          supervised:   { ...s.mva.supervised, model_id: null, active_job_id: null },
        },
      })),
    }),
    {
      name: "nitida.appStore",
      version: 4,
      migrate: (persisted: any, version) => {
        // v1 → v2: introduce peakShape (default lorentzian). Older saved state won't
        // have it so we inject the default explicitly instead of relying on TS default.
        if (version < 2 && persisted && typeof persisted === "object") {
          if (persisted.peakShape === undefined) persisted.peakShape = "lorentzian";
          if (persisted.cosmicRayRemoval === undefined) persisted.cosmicRayRemoval = true;
        }
        // v2 → v3: add the multivariate analysis slice. Shallow-merge defaults
        // so existing users keep their prior state untouched.
        if (version < 3 && persisted && typeof persisted === "object") {
          if (!persisted.mva || typeof persisted.mva !== "object") {
            persisted.mva = INITIAL.mva;
          } else {
            persisted.mva = deepMerge(INITIAL.mva, persisted.mva);
          }
        }
        // v3 → v4: the CSV separator preference. Existing installs default to
        // "auto" (follow the locale), which is what they effectively had — except
        // that "auto" now actually looks at the locale instead of always writing
        // commas. resolveCsvDialect() treats a missing value the same way.
        if (version < 4 && persisted && typeof persisted === "object") {
          if (persisted.csvDialect === undefined) persisted.csvDialect = "auto";
        }
        return persisted;
      },
      partialize: (s) => {
        // Persist everything except MVA runtime-only fields (model_ids, jobs,
        // result summaries). User-intent fields (modes, bins, keypoints,
        // derived features, class labels, parameter selections) DO persist.
        const { mva, ...rest } = s as any;
        const trimmed = {
          ...mva,
          feature: { ...mva.feature, result_summary: null, draw_mode: false },
          unsupervised: {
            ...mva.unsupervised,
            model_id: null, active_job_id: null,
            model_ids_by_method: {}, active_jobs_by_method: {},
          },
          clustering:   { ...mva.clustering, model_id: null, active_job_id: null },
          correlation:  { ...mva.correlation, last_result: null },
          supervised:   { ...mva.supervised, model_id: null, active_job_id: null },
        };
        return { ...rest, mva: trimmed } as any;
      },
    },
  ),
);
