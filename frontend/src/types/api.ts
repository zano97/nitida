// Type definitions mirroring backend/models/schemas.py

export type BackgroundMethod = "polynomial" | "arPLS" | "rolling_ball" | "rubberband" | "SNIP" | "None";
export type FitMethod = "lmfit" | "curve_fit";
export type PeakShape = "lorentzian" | "gaussian" | "voigt";
export type DataFormat = "Auto" | "Standard" | "Leuven" | "Custom";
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
  lambda_val: 1e5,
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
  /** Name of the loaded file. */
  file?: string | null;
  /** Columns and rows of a map. */
  grid?: [number, number] | null;
  num_points?: number;
  num_spectra?: number;
  x_range?: [number, number];
  y_range?: [number, number];
  shift_range?: [number, number];
  data_format?: string;
  data_mode?: DataMode;
  sample_coords?: [number, number] | null;
  /** How the file calls the spectra of a collection, by their numbers. */
  spectrum_names?: string[] | null;
  background_subtracted?: boolean;
  has_crop?: boolean;
  has_fit?: boolean;
  has_map_results?: boolean;
  /** Another number: the spectra or the map changed, and the multivariate results made of them are gone. */
  mva_version?: number;
  /** The multivariate results that there are, and those that are being made. */
  mva_results?: string[];
}

export interface SpectrumResponse {
  raman_shift: number[];
  intensity: number[];
  x: number;
  y: number;
}

/** A peak to start from. `width` is the full width at half maximum, cm⁻¹. */
export interface PeakInfo {
  position: number;
  height?: number;
  width?: number;
  assignment?: string;
}

export interface PeakDetectionRequest {
  /** Smallest peak, as a fraction of the tallest one (0 to 1). */
  prominence: number;
  /** Smallest FWHM, cm⁻¹. */
  width: number;
  /** Exactly this many peaks; null = as many as there are. */
  num_peaks?: number | null;
  peak_shape?: PeakShape;
}

export interface DetectedPeak {
  position: number;
  /** Above the local background. */
  height: number;
  /** FWHM, cm⁻¹. */
  width: number;
  /** The spectrum itself at the peak. */
  intensity: number;
}

export type LimitName = "amplitude" | "position" | "width";
/** [min, max]; null leaves that end open. A width limit is a FWHM. */
export type LimitPair = [number | null, number | null];
export type PeakLimits = Partial<Record<LimitName, LimitPair>>;

/** What to fit. The fit, its preview, the comparison, the map and a pixel refit all take this. */
export interface PeakModel {
  num_peaks: number;
  method: FitMethod;
  peak_shape: PeakShape;
  /** Where the peaks start. Without them the server detects `num_peaks` peaks. */
  peaks?: PeakInfo[];
  use_rigid_constraints?: boolean;
  /** Keyed by the index in `peaks`: "0", "1", … */
  rigid_constraints?: Record<string, PeakLimits>;
  /** How far (± cm⁻¹) a peak without position limits may move; null = automatic. */
  max_shift?: number | null;
}

/** What a fit really used, as the server recorded it. */
export interface FitSpec {
  num_peaks: number;
  method: FitMethod;
  peak_shape: PeakShape;
  peaks: { position: number; width: number }[];
  labels: (string | null)[];
  use_rigid_constraints: boolean;
  rigid_constraints: Record<string, PeakLimits>;
  max_shift: number | null;
}

/** The curve a fit would start from, on the scale of the processed spectrum. */
export interface FitPreview {
  raman_shift: number[];
  /** The sum of the components (the peaks alone) and of the baseline. */
  total: number[];
  components: number[][];
  baseline: number;
  /** What was subtracted: add it to draw over the original data. */
  background: number[] | null;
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
  /** The rows of the peak table, when a map made this fit and not the Fit page. */
  rows?: string[];
  /** A map began with this fit: the next map replaces it. */
  of_map?: boolean;
}

/** Optional client metadata for POST /fitting/export-results (the .xlsx export). */
export interface FitResultsExportRequest {
  /** Peak names, indexed like `peaks`. */
  labels?: (string | null)[];
  /** File name / sample label shown in the "Fit info" sheet. */
  data_label?: string | null;
}

export interface FitResultResponse {
  success: boolean;
  fit_context: FitContext;
  popt: number[];
  num_peaks: number;
  r_squared?: number;
  redchi?: number;
  peaks: FittedPeak[];
  stats?: Record<string, number | boolean>;
  raman_shift: number[];
  intensity: number[];
  fitted: number[];
  components: number[][];
  residuals: number[];
  message?: string | null;
  /** What the user should know about this fit, ready to show. */
  warnings: string[];
  spec: FitSpec;
  /** true = background, crop or sample point changed after this fit. */
  stale: boolean;
}

export interface FittedLimit {
  min: number;
  /** null = follows the height of each spectrum of a map. */
  max: number | null;
  /** Typed by the user (true) or automatic. */
  user: boolean;
}
export type FittedLimits = Record<"amplitude" | "position" | "fwhm", FittedLimit>;

export interface FittedPeak {
  /** 1-based peak number. */
  index?: number;
  amplitude: number;
  position: number;
  fwhm: number;
  /** Raw width slot: HWHM γ (lorentzian), σ (gaussian), FWHM (voigt). */
  sigma?: number;
  /** Lorentzian fraction η: 1 (lorentzian), 0 (gaussian), fitted (voigt). */
  eta?: number;
  area?: number;
  assignment?: string;
  /** Standard errors; null when the fit cannot tell. */
  stderr?: Partial<Record<"amplitude" | "position" | "fwhm" | "eta", number | null>>;
  limits?: FittedLimits;
  /** The quantities that stopped at one of their limits. */
  at_limit?: string[];
  /** false = the peak is not taller than the noise. */
  above_noise?: boolean;
}

/** Without `num_peaks` / `peaks` the map repeats the last fit of the Fit page. The
 *  background, excluded regions and crop are always the applied ones. */
export interface MapAnalysisRequest extends PeakModel {
  /** Also try the solution of the neighbouring pixels. */
  use_reference_point?: boolean;
  /** The rows of the peak table these peaks are. */
  rows?: string[];
}

export interface MapStatusResponse {
  job_id: string | null;
  status: "idle" | "running" | "completed" | "cancelled" | "error";
  /** 0 to 1 */
  progress: number;
  message?: string | null;
}

type MapLimit = FittedLimit & { pixels_at_limit: number };
/** `pixels_at_zero`: where the height is 0, so that there is no such peak. `pixels_off_scale`: of those at a limit, where it
 *  is the highest that any fit allows, five times the range of the spectrum: only a spike between two points gets there. */
export type MapLimits = Record<"position" | "fwhm", MapLimit> & {
  amplitude: MapLimit & { pixels_at_zero: number; pixels_off_scale: number };
};

/** How a map was fitted and how it went. */
export interface MapRunInfo {
  spec: FitSpec;
  engine: string;
  use_neighbours: boolean;
  /** The pixel fitted first; its solution starts all the others. */
  reference: {
    x: number;
    y: number;
    r_squared: number;
    peaks: { index: number; position: number; amplitude: number; fwhm: number; eta: number }[];
  };
  /** One entry per peak. */
  limits: MapLimits[];
  /** Pixels where the baseline went as far below the spectrum as it may. */
  baseline_at_limit?: number;
  warnings: string[];
  /** The rows of the peak table it was made with, in the order of the peaks. */
  rows?: string[];
  /** One per peak; a peak that was in the last map already has the same one. */
  peak_ids: string[];
  /** What became of the formulas of the user on this map, where it is not the same as before. */
  own_parameters?: string[];
  pixels: number;
  pixels_fitted: number;
  pixels_failed: number;
  /** Reason → number of pixels. */
  failure_reasons: Record<string, number>;
  /** [x, y] of the first 1000. */
  failed_pixels: [number, number][];
  r_squared_median: number | null;
  r_squared_min: number | null;
  seconds: number;
  fitted_at: string;
}

export interface MapResultsResponse {
  available_parameters: string[];
  /** How a formula refers to each of them: "I(D) / I(G)" is I_D____I_G_. */
  formula_names: string[];
  /** The parameters the user made: name → formula. */
  own_formulas?: Record<string, string>;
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
  info?: MapRunInfo;
  /** Pixels refitted by hand. */
  refitted_pixels?: number;
  /** true = background, crop or cosmic rays changed after this map. */
  stale?: boolean;
}

/** The fit of one map pixel. `fitted: false` → `reason` says why, `popt` is null. */
export interface MapPointParams {
  x: number;
  y: number;
  fitted: boolean;
  reason: string | null;
  popt: number[] | null;
  num_peaks: number;
  peak_shape: PeakShape;
  method: FitMethod;
  /** Empty when the pixel has no fit. */
  peaks: {
    amplitude: number; position: number; fwhm: number; eta: number; sigma: number;
    /** What stopped at a limit of the map, or of the refit of this pixel. */
    at_limit: string[];
  }[];
  warnings: string[];
  /** The reference pixel's peaks: the start to propose for a pixel without a fit. */
  reference: { position: number; fwhm: number; amplitude: number }[];
  limits: MapLimits[];
  r_squared: number | null;
  /** Refitted by hand; `original` then has the values of the map run. */
  refitted: boolean;
  /** Without the limits of the map: the automatic ones of any fit remain. */
  without_limits: boolean;
  original: ({ r_squared: number | null; refit_count: number } & Record<string, unknown>) | null;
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
  /** Leave out the pixels where the peak cannot be told from the noise. */
  hide_noise?: boolean;
  colorscale: string;
  min_val?: number;
  max_val?: number;
  // What is left out gets the default of HeatmapPlotRequest in backend/models/schemas.py.
  interpolation?: "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)";
  title?: string;
  x_label?: string;
  y_label?: string;
  colorbar_label?: string;
  fonts?: FontSizes;
  /** The label at the mouse. */
  show_values: boolean;
  /** x and y each fill the space, with different scales. */
  free_zoom?: boolean;
}

export interface Surface3DPlotRequest {
  parameter: string;
  hide_noise?: boolean;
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
  hide_noise?: boolean;
  mode: ProfileCutMode;
  coord?: number;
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

/** The peak shape and the number of peaks must be the ones of the map. */
export interface RefitPointRequest extends PeakModel {
  x: number;
  y: number;
}

export interface RefitPointResponse {
  success: boolean;
  popt: number[];
  peaks: FittedPeak[];
  r_squared: number | null;
  warnings: string[];
  raman_shift: number[];
  intensity: number[];
  fitted: number[];
  map_results_version: number;
}

export interface SystemStatusResponse {
  lmfit_available: boolean;
  cpu_cores: number;
  session_id: string;
}

/** One row of the peak table in a settings file. Widths are FWHM. */
export interface PresetPeak {
  position: number;
  width: number;
  amplitude?: number | null;
  enabled: boolean;
  label?: string | null;
  limits?: PeakLimits | null;
}

/** The fit part of a settings file. */
export interface FitSettings {
  method: FitMethod;
  peak_shape: PeakShape;
  num_peaks?: number | null;
  max_shift?: number | null;
  use_rigid_constraints: boolean;
  detection: { prominence: number; width: number };
  peaks: PresetPeak[];
}

/** A settings file ("preset"). A missing section leaves that part of the analysis alone. */
export interface AppSettings {
  metadata?: { name?: string; material?: string; version?: string; export_date?: string };
  cosmic_ray_removal?: boolean;
  background_subtraction?: {
    enabled?: boolean;
    params?: Partial<BackgroundParams>;
    excluded_regions?: [number, number][];
  };
  spectrum_cropping?: {
    enabled?: boolean;
    params?: [number, number] | { min?: number; max?: number };
  };
  [section: string]: unknown;
}

export interface SettingsResponse {
  success: boolean;
  message: string;
  settings: AppSettings;
  /** What the peak table must become. */
  /** What the file does not say is not there. */
  fit: Partial<FitSettings> & Pick<FitSettings, "peaks">;
  /** What the user should know about the file, ready to show. */
  notes: string[];
}

export interface PlotlyJSON {
  data: unknown[];
  layout: Record<string, unknown>;
  config?: Record<string, unknown>;
  metrics?: Record<string, number>;
}
