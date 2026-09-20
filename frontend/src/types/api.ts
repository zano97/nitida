// Type definitions mirroring backend/models/schemas.py

export type BackgroundMethod = "polynomial" | "arPLS" | "rolling_ball" | "rubberband" | "SNIP" | "None";
export type FitMethod = "lmfit" | "curve_fit";
export type PeakShape = "lorentzian" | "gaussian" | "voigt";
export type DataFormat = "Auto" | "Standard" | "Leuven" | "Custom";
export type ExportFormat = "csv" | "excel" | "json";
export type FigureFormat = "png" | "svg" | "html";

export interface BackgroundParams {
  method: BackgroundMethod;
  degree: number;
  lambda_val: number;
  ratio: number;
  iterations: number;
  window_size: number;
  num_points: number;
  smoothing: boolean;
  non_negative: boolean;
}

export const DEFAULT_BG_PARAMS: BackgroundParams = {
  method: "None",
  degree: 3,
  lambda_val: 1000,
  ratio: 0.001,
  iterations: 10,
  window_size: 50,
  num_points: 100,
  smoothing: true,
  non_negative: false,
};

export type DataMode = "map" | "single" | "collection";

export interface DataInfoResponse {
  loaded: boolean;
  num_points?: number;
  num_spectra?: number;
  x_range?: [number, number];
  y_range?: [number, number];
  shift_range?: [number, number];
  data_format?: string;
  data_mode?: DataMode;
  sample_coords?: [number, number] | null;
  background_subtracted?: boolean;
  has_crop?: boolean;
  has_fit?: boolean;
  has_map_results?: boolean;
  mva_version?: number;
}

export interface SpectrumResponse {
  raman_shift: number[];
  intensity: number[];
  x: number;
  y: number;
}

export interface PeakInfo {
  position: number;
  height?: number;
  width?: number;
  assignment?: string;
}

export interface PeakDetectionRequest {
  prominence: number;
  width: number;
  adaptive: boolean;
  snr_threshold: number;
}

export interface DetectedPeak {
  position: number;
  height: number;
  width: number;
  prominence: number;
  snr?: number;
}

export interface FitRequest {
  num_peaks: number;
  method: FitMethod;
  peak_shape?: PeakShape;
  initial_params?: number[];
  peaks?: PeakInfo[];
  use_rigid_constraints?: boolean;
  rigid_constraints?: Record<string, unknown>;
  max_iterations?: number;
}

/**
 * What a fit was run ON and WITH, recorded by the backend when the fit ran
 * (POST /fitting/fit) and returned with every fit result. The method / peak-shape
 * selectors and the sample point can all be changed afterwards without refitting,
 * so anything that labels fit results (CSV / JSON / XLSX export) reads this.
 */
export interface FitContext {
  /** Engine that actually ran (lmfit falls back to curve_fit when not installed). */
  method: FitMethod;
  peak_shape: PeakShape;
  /** (x, y) of the fitted spectrum — the snapped pixel, not the requested position. */
  sample_coords: [number, number] | null;
  /** true = no sample was picked, the fit ran on the map centre. */
  sample_is_default?: boolean;
  data_mode?: string | null;
  /** ISO 8601, UTC. */
  fitted_at?: string;
}

/** Optional client metadata for POST /fitting/export-results (the .xlsx export). */
export interface FitResultsExportRequest {
  /** User-entered peak assignments, indexed like `peaks`. */
  labels?: (string | null)[];
  /** Fallbacks only — the backend's own fit-time record wins. */
  method?: FitMethod;
  peak_shape?: PeakShape;
  sample_coords?: [number, number] | null;
  /** File name / sample label shown in the "Fit info" sheet. */
  data_label?: string | null;
}

export interface FitResultResponse {
  success: boolean;
  /** Absent only for results produced by an older backend. */
  fit_context?: FitContext | null;
  popt: number[];
  num_peaks: number;
  r_squared?: number;
  redchi?: number;
  peaks: Array<{
    /** 1-based peak number. */
    index?: number;
    amplitude: number;
    position: number;
    /** Raw width slot: HWHM γ (lorentzian), σ (gaussian), FWHM (voigt). */
    sigma?: number;
    fwhm: number;
    /** Raw 4th slot: vestigial 0 for lorentzian/gaussian, η for voigt. */
    baseline?: number;
    /** Lorentzian fraction η: 1 (lorentzian), 0 (gaussian), fitted (voigt). */
    eta?: number;
    assignment?: string;
  }>;
  stats?: Record<string, number>;
  raman_shift: number[];
  intensity: number[];
  fitted: number[];
  components: number[][];
  residuals: number[];
  message?: string;
}

export interface MapAnalysisRequest {
  num_peaks: number;
  method: FitMethod;
  peak_shape?: PeakShape;
  initial_params?: number[];
  use_reference_point?: boolean;
  background_params?: BackgroundParams;
  excluded_regions?: [number, number][];
  crop_min?: number;
  crop_max?: number;
  use_rigid_constraints?: boolean;
  rigid_constraints?: Record<string, unknown>;
}

export interface MapStatusResponse {
  status: "running" | "completed" | "error" | "idle";
  progress: number;
  message?: string;
}

export interface MapResultsResponse {
  available_parameters: string[];
  num_points: number;
  x_values: number[];
  y_values: number[];
  /**
   * Monotonic counter that increments on every mutation of the map pivot
   * tables (refits, custom parameters, reverts). Used as a cache-buster in
   * heatmap / surface plot query keys so those queries ALWAYS refetch after
   * a mutation, independent of invalidation behaviour.
   */
  map_results_version?: number;
}

export interface FontSizes {
  title: number;
  axes: number;
  ticks: number;
  legend: number;
  colorbar: number;
}

export const DEFAULT_FONTS: FontSizes = {
  title: 20,
  axes: 16,
  ticks: 12,
  legend: 14,
  colorbar: 14,
};

export interface HeatmapPlotRequest {
  parameter: string;
  colorscale: string;
  min_val?: number;
  max_val?: number;
  // Optional because the backend model (HeatmapPlotRequest in
  // backend/models/schemas.py) defaults them: interpolation="None",
  // high_res=False, free_zoom=False. Callers that only want a plain
  // heatmap — e.g. <RoiPickerDialog> — omit them instead of restating
  // the server defaults and risking drift.
  interpolation?: "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)";
  title?: string;
  x_label?: string;
  y_label?: string;
  colorbar_label?: string;
  fonts?: FontSizes;
  show_grid: boolean;
  show_values: boolean;
  high_res?: boolean;
  free_zoom?: boolean;
}

export interface Surface3DPlotRequest {
  parameter: string;
  colorscale: string;
  camera_preset: string;
  camera_eye?: { x: number; y: number; z: number };
  show_contours: boolean;
  opacity: number;
  title?: string;
  x_label?: string;
  y_label?: string;
  z_label?: string;
  fonts?: FontSizes;
  downsample: boolean;
  max_points: number;
  cmin?: number;
  cmax?: number;
  x_range?: [number, number];
  y_range?: [number, number];
  z_range?: [number, number];
}

export type ProfileCutMode = "vertical" | "horizontal" | "mean_x" | "mean_y";

export interface ProfileCutPlotRequest {
  parameter: string;
  mode?: ProfileCutMode;
  coord?: number;
  points?: [number, number][];
  num_samples?: number;
  title?: string;
  x_label?: string;
  y_label?: string;
  /** Restrict the mean to a rectangular ROI; ignored by `vertical`/`horizontal`. */
  x_range?: [number, number];
  y_range?: [number, number];
  /** Drop pixels whose value falls outside these thresholds before averaging. */
  value_min?: number;
  value_max?: number;
}

export interface CustomParameterRequest {
  expression: string;
  name?: string;
}

export interface RefitPointRequest {
  x: number;
  y: number;
  num_peaks: number;
  method: FitMethod;
  peak_shape?: PeakShape;
  initial_params?: number[];
  use_rigid_constraints?: boolean;
  rigid_constraints?: Record<string, unknown>;
}

export interface AIStatusResponse {
  ollama_available: boolean;
  ollama_installed: boolean;
  model_loaded: boolean;
  model_name: string;
  model_pulled: boolean;
  chat_history_length: number;
}

export interface AIChatRequest {
  message: string;
  attach_spectrum?: boolean;
  attach_heatmap?: boolean;
  heatmap_parameter?: string;
  attach_peaks?: boolean;
  material_name?: string;
}

export interface SystemStatusResponse {
  lmfit_available: boolean;
  ai_available: boolean;
  cpu_cores: number;
  session_id: string;
}

export interface SettingsResponse {
  success: boolean;
  message: string;
  settings?: Record<string, unknown>;
}

export interface PlotlyJSON {
  data: unknown[];
  layout: Record<string, unknown>;
  config?: Record<string, unknown>;
  metrics?: Record<string, number>;
}
