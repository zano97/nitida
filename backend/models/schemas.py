"""
Pydantic models for Nitida API requests and responses.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Dict, Any, Literal, Optional, Tuple
from enum import Enum


# ---- Enums ----

class BackgroundMethod(str, Enum):
    polynomial = "polynomial"
    arPLS = "arPLS"
    rolling_ball = "rolling_ball"
    rubberband = "rubberband"
    SNIP = "SNIP"
    none = "None"


class FitMethod(str, Enum):
    lmfit = "lmfit"
    curve_fit = "curve_fit"


class PeakShape(str, Enum):
    lorentzian = "lorentzian"
    gaussian = "gaussian"
    voigt = "voigt"


class DataFormat(str, Enum):
    auto = "Auto"
    standard = "Standard"
    leuven = "Leuven"
    custom = "Custom"


class ExportFormat(str, Enum):
    csv = "csv"
    excel = "excel"
    json = "json"


class FigureFormat(str, Enum):
    png = "png"
    svg = "svg"
    html = "html"


# ---- Request Models ----

class LoadPathRequest(BaseModel):
    file_path: str
    data_format: DataFormat = DataFormat.auto
    max_lines: Optional[int] = None
    downsample: Optional[int] = None
    # Layout override for coordinate-less "Frame N" series (Renishaw text
    # export); ignored for every other file type. "auto": perfect-square
    # frame count (>= 4x4) → map, else collection. "map" + frame_map_width=W
    # → W columns x (frames / W) rows.
    frame_layout: Literal["auto", "collection", "map"] = "auto"
    frame_map_width: Optional[int] = Field(default=None, ge=1)

    @field_validator("frame_layout", mode="before")
    @classmethod
    def _normalize_frame_layout(cls, v):
        if v is None:
            return "auto"
        if isinstance(v, str):
            return v.strip().lower() or "auto"
        return v


class SpectrumRequest(BaseModel):
    x: float
    y: float


class SetSampleRequest(BaseModel):
    x: float
    y: float


class BackgroundParams(BaseModel):
    method: BackgroundMethod = BackgroundMethod.polynomial
    degree: int = 3
    lambda_val: float = 1000
    ratio: float = 0.001
    iterations: int = 10
    window_size: int = 50
    num_points: int = 100
    smoothing: bool = True
    non_negative: bool = True


class BackgroundRequest(BaseModel):
    params: BackgroundParams
    excluded_regions: List[List[float]] = []
    spectrum_x: Optional[float] = None
    spectrum_y: Optional[float] = None
    cosmic_ray_removal: bool = True


class PeakDetectionRequest(BaseModel):
    prominence: float = 0.1
    width: int = 3
    adaptive: bool = True
    snr_threshold: float = 3.0


class PeakInfo(BaseModel):
    position: float
    height: Optional[float] = None
    width: Optional[float] = None
    assignment: Optional[str] = None


class FitRequest(BaseModel):
    num_peaks: int
    method: FitMethod = FitMethod.lmfit
    peak_shape: PeakShape = PeakShape.lorentzian
    initial_params: Optional[List[float]] = None
    peaks: Optional[List[PeakInfo]] = None
    use_rigid_constraints: bool = False
    rigid_constraints: Optional[Dict[str, Any]] = None
    max_iterations: int = 5


class CropRequest(BaseModel):
    min_shift: float
    max_shift: float


class MapAnalysisRequest(BaseModel):
    num_peaks: int
    method: FitMethod = FitMethod.lmfit
    peak_shape: PeakShape = PeakShape.lorentzian
    initial_params: Optional[List[float]] = None
    use_reference_point: bool = True
    background_params: Optional[BackgroundParams] = None
    excluded_regions: List[List[float]] = []
    crop_min: Optional[float] = None
    crop_max: Optional[float] = None
    use_rigid_constraints: bool = False
    rigid_constraints: Optional[Dict[str, Any]] = None


class HeatmapRequest(BaseModel):
    parameter: str
    colorscale: str = "Viridis"
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    z_label: Optional[str] = None
    z_min: Optional[float] = None
    z_max: Optional[float] = None
    aspect_ratio: Optional[str] = None


class ProfileCutRequest(BaseModel):
    points: List[List[float]]  # [[x1,y1], [x2,y2], ...]
    parameter: str
    num_samples: int = 100


class CustomParameterRequest(BaseModel):
    expression: str
    name: Optional[str] = None


class RefitPointRequest(BaseModel):
    x: float
    y: float
    num_peaks: int
    method: FitMethod = FitMethod.lmfit
    peak_shape: PeakShape = PeakShape.lorentzian
    initial_params: Optional[List[float]] = None
    use_rigid_constraints: bool = False
    rigid_constraints: Optional[Dict[str, Any]] = None


class Surface3DRequest(BaseModel):
    parameter: str
    colorscale: str = "Viridis"
    title: Optional[str] = None
    z_label: Optional[str] = None


# ---- Visualization plot requests (new router) ----

class FontSizes(BaseModel):
    title: int = 20
    axes: int = 16
    ticks: int = 12
    legend: int = 14
    colorbar: int = 14


class LabelsConfig(BaseModel):
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    z_label: Optional[str] = None
    colorbar_label: Optional[str] = None


class SpectrumPlotRequest(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    show_processed: bool = False
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    fonts: Optional[FontSizes] = None


class BackgroundPlotRequest(BaseModel):
    params: BackgroundParams
    excluded_regions: List[List[float]] = []
    spectrum_x: Optional[float] = None
    spectrum_y: Optional[float] = None


class FitPlotRequest(BaseModel):
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    fonts: Optional[FontSizes] = None
    data_color: str = "#1f77b4"
    fit_color: str = "#d62728"
    component_colors: Optional[List[str]] = None
    show_components: bool = True
    show_residuals: bool = True
    variant: str = "standard"  # "standard" | "publication"


class HeatmapPlotRequest(BaseModel):
    parameter: str
    colorscale: str = "Viridis"
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    interpolation: str = "None"  # "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)"
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    colorbar_label: Optional[str] = None
    fonts: Optional[FontSizes] = None
    show_grid: bool = True
    show_values: bool = True
    high_res: bool = False
    free_zoom: bool = False


class Surface3DPlotRequest(BaseModel):
    parameter: str
    colorscale: str = "Viridis"
    camera_preset: str = "Publication (45°)"
    camera_eye: Optional[Dict[str, float]] = None
    show_contours: bool = False
    opacity: float = 1.0
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    z_label: Optional[str] = None
    fonts: Optional[FontSizes] = None
    downsample: bool = True
    max_points: int = 10000
    cmin: Optional[float] = None
    cmax: Optional[float] = None
    x_range: Optional[List[float]] = None
    y_range: Optional[List[float]] = None
    z_range: Optional[List[float]] = None


class ProfileCutPlotRequest(BaseModel):
    parameter: str
    # New API: mode-driven cuts using real coordinates.
    #   "vertical"  — cut along Y at fixed X=coord (plot x-axis: Y, μm)
    #   "horizontal" — cut along X at fixed Y=coord (plot x-axis: X, μm)
    #   "mean_x"    — for each Y, mean over all X (plot x-axis: Y, μm)
    #   "mean_y"    — for each X, mean over all Y (plot x-axis: X, μm)
    mode: Optional[str] = None
    coord: Optional[float] = None
    # Legacy API: free-form path through points. Kept for backward compat.
    points: Optional[List[List[float]]] = None
    num_samples: int = 100
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None

    # --- Region of interest / noise exclusion ----------------------------
    # Restrict the mean (mean_x / mean_y) to a rectangular sub-region of the
    # map and/or clip outlier values. All fields are optional: leaving them
    # None preserves today's behaviour (average the full map).
    x_range: Optional[List[float]] = None       # [x_min, x_max] in μm
    y_range: Optional[List[float]] = None       # [y_min, y_max] in μm
    value_min: Optional[float] = None           # drop pixels below this value
    value_max: Optional[float] = None           # drop pixels above this value


class FittedSpectrumRequest(BaseModel):
    x: float
    y: float
    num_peaks: int
    popt_override: Optional[List[float]] = None
    mode: str = "fitted"  # "original" | "processed" | "fitted"


class ExportDataRequest(BaseModel):
    format: ExportFormat = ExportFormat.csv
    scope: str = "current"  # "current" | "all"
    parameter: Optional[str] = None
    parameters: Optional[List[str]] = None


class ExportFigureRequest(BaseModel):
    plot_type: str  # "spectrum" | "fit" | "publication_fit" | "heatmap" | "surface" | "profile"
    format: FigureFormat = FigureFormat.png
    width: int = 1200
    height: int = 800
    scale: float = 2.0
    request_body: Dict[str, Any] = {}


class SettingsImportRequest(BaseModel):
    settings: Dict[str, Any]


class PresetRequest(BaseModel):
    preset_name: str


class AIChatRequest(BaseModel):
    message: str
    attach_spectrum: bool = False
    attach_heatmap: bool = False
    heatmap_parameter: str = "r_squared"
    attach_peaks: bool = False
    material_name: Optional[str] = None


# ---- Response Models ----

class SessionResponse(BaseModel):
    session_id: str


class DataInfoResponse(BaseModel):
    loaded: bool
    num_points: Optional[int] = None
    num_spectra: Optional[int] = None
    x_range: Optional[List[float]] = None
    y_range: Optional[List[float]] = None
    shift_range: Optional[List[float]] = None
    data_format: Optional[str] = None
    data_mode: Optional[str] = None  # "map" | "single" | "collection"
    sample_coords: Optional[List[float]] = None
    background_subtracted: bool = False
    has_crop: bool = False
    has_fit: bool = False
    has_map_results: bool = False
    mva_version: int = 0


class SpectrumResponse(BaseModel):
    raman_shift: List[float]
    intensity: List[float]
    x: float
    y: float


class BackgroundResponse(BaseModel):
    raman_shift: List[float]
    original: List[float]
    background: List[float]
    subtracted: List[float]


class PeakDetectionResponse(BaseModel):
    peaks: List[Dict[str, Any]]


class FitResultResponse(BaseModel):
    success: bool
    popt: List[float]
    num_peaks: int
    r_squared: Optional[float] = None
    redchi: Optional[float] = None
    peaks: List[Dict[str, Any]] = []
    stats: Optional[Dict[str, Any]] = None
    raman_shift: List[float] = []
    intensity: List[float] = []
    fitted: List[float] = []
    components: List[List[float]] = []
    residuals: List[float] = []
    message: Optional[str] = None


class MapStatusResponse(BaseModel):
    status: str  # "running", "completed", "error"
    progress: float = 0.0
    message: Optional[str] = None


class MapResultsResponse(BaseModel):
    available_parameters: List[str]
    num_points: int
    x_values: List[float]
    y_values: List[float]
    # Monotonic counter that increments on every mutation of map_results
    # (refits, custom-parameter additions, etc.). Used by the frontend as a
    # cache-buster so heatmap / surface plots always refetch after a mutation.
    map_results_version: int = 0


class HeatmapDataResponse(BaseModel):
    x: List[float]
    y: List[float]
    z: List[List[Optional[float]]]
    parameter: str
    colorscale: str
    title: str
    x_label: str
    y_label: str
    z_label: str
    z_min: Optional[float] = None
    z_max: Optional[float] = None


class ProfileCutResponse(BaseModel):
    distances: List[float]
    values: List[float]
    coordinates: List[List[float]]


class SettingsResponse(BaseModel):
    success: bool
    message: str
    settings: Optional[Dict[str, Any]] = None


class PresetListResponse(BaseModel):
    presets: Dict[str, Any]


class AIResultResponse(BaseModel):
    analysis: Optional[str] = None
    peaks: List[Dict[str, Any]] = []
    publications: List[Dict[str, Any]] = []
    success: bool = True
    message: Optional[str] = None


class SystemStatusResponse(BaseModel):
    lmfit_available: bool
    ai_available: bool
    cpu_cores: int
    session_id: str


class AIStatusResponse(BaseModel):
    ollama_available: bool = False            # server reachable on :11434
    ollama_installed: bool = False            # python SDK (ollama pip package) importable
    ollama_binary_installed: bool = False     # Ollama app/binary present on this OS
    model_loaded: bool = False                # model warm-loaded into Ollama RAM
    model_name: str = ""
    model_pulled: bool = False                # model file on disk
    chat_history_length: int = 0
    platform: str = ""                        # "darwin" | "win32" | "linux"
    download_url: str = ""                    # best-guess URL to fetch Ollama installer for this OS


class AISourceResponse(BaseModel):
    title: str = ""
    authors: str = ""
    year: str = ""
    doi: Optional[str] = None
    url: Optional[str] = None
    has_abstract: bool = False


class FigureJSONResponse(BaseModel):
    data: List[Any] = []
    layout: Dict[str, Any] = {}
    config: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Multivariate analysis (new /api/mva/* endpoints)
# ---------------------------------------------------------------------------


class MvaCapabilitiesResponse(BaseModel):
    sklearn: Optional[str] = None
    umap: bool = False
    pymcr: bool = False
    hdbscan: bool = False
    msgpack: bool = False
    asteval: bool = False
    # Import-error messages keyed by package name; populated when a library
    # failed to import (typical inside a Nuitka bundle: missing data file,
    # broken .so, etc.). Empty in a healthy dev venv.
    errors: Dict[str, str] = {}


class MvaShiftGridHint(BaseModel):
    mode: str = "auto"          # "auto" | "explicit"
    grid_min: Optional[float] = None
    grid_max: Optional[float] = None
    grid_n: Optional[int] = None


class MvaCustomBin(BaseModel):
    id: str
    min: float
    max: float
    name: Optional[str] = None


class MvaKeypoint(BaseModel):
    shift: float
    tolerance: float = 5.0


class MvaDerivedFeature(BaseModel):
    id: str
    name: str
    expression: str


class MvaFullSpectraOptions(BaseModel):
    shift_grid: Optional[MvaShiftGridHint] = None


class MvaBandsOptions(BaseModel):
    submode: str                # "uniform" | "custom" | "keypoints"
    aggregator: str = "mean"    # mean|median|sum|integral|max
    uniform_start: Optional[float] = None
    uniform_stop: Optional[float] = None
    uniform_width: Optional[float] = None
    custom: Optional[List[MvaCustomBin]] = None
    keypoints: Optional[List[MvaKeypoint]] = None


class MvaPeakParamsOptions(BaseModel):
    parameters: List[str]
    derived: Optional[List[MvaDerivedFeature]] = None


class FeatureMatrixRequest(BaseModel):
    mode: str                   # "full_spectra" | "bands" | "peak_params"
    full_spectra: Optional[MvaFullSpectraOptions] = None
    bands: Optional[MvaBandsOptions] = None
    peak_params: Optional[MvaPeakParamsOptions] = None


class FeatureMatrixSummary(BaseModel):
    feature_matrix_id: str
    signature: str
    n_rows: int
    n_cols: int
    nan_row_count: int
    feature_axis: List[Any]
    feature_kind: str                         # "shift" | "band" | "param"
    preprocess_signature: str
    data_mode: str
    has_xy: bool


class MvaPreprocessing(BaseModel):
    scaling: str = "none"
    row_norm: str = "none"
    nan_policy: str = "drop_row"
    enforce_nonneg: bool = False


class PCARequest(BaseModel):
    feature_matrix_id: str
    preprocessing: MvaPreprocessing = MvaPreprocessing()
    n_components: int = 5
    svd_solver: str = "auto"
    random_state: int = 42


class DecompositionRequest(BaseModel):
    feature_matrix_id: str
    method: str                 # "nmf" | "vca" | "mcr"
    preprocessing: MvaPreprocessing = MvaPreprocessing()
    n_components: int = 3
    nmf_init: str = "nndsvd"
    nmf_solver: str = "cd"
    nmf_beta_loss: str = "frobenius"
    nmf_max_iter: int = 500
    nmf_alpha_W: float = 0.0
    nmf_alpha_H: float = 0.0
    nmf_l1_ratio: float = 0.0
    vca_snr_input: Optional[float] = None
    mcr_max_iter: int = 100
    mcr_tol_err: float = 1e-6
    random_state: int = 42


class EmbeddingRequest(BaseModel):
    feature_matrix_id: str
    method: str                 # "umap" | "tsne"
    preprocessing: MvaPreprocessing = MvaPreprocessing()
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_metric: str = "euclidean"
    umap_n_components: int = 2
    tsne_perplexity: float = 30.0
    tsne_learning_rate: Any = "auto"
    tsne_init: str = "pca"
    tsne_n_components: int = 2
    pca_preprocess: bool = True
    n_pcs: int = 50
    random_state: int = 42


class ClusteringRequest(BaseModel):
    source_kind: str = "X"      # "X" | "pca" | "umap" | "tsne"
    source_model_id: Optional[str] = None
    n_dims: Optional[int] = None
    feature_matrix_id: str
    preprocessing: MvaPreprocessing = MvaPreprocessing()
    algorithm: str              # "kmeans" | "gmm" | "agglomerative" | "hdbscan" | "spectral"
    k: Optional[int] = None
    kmeans_n_init: int = 10
    gmm_covariance_type: str = "full"
    agglomerative_linkage: str = "ward"
    agglomerative_metric: str = "euclidean"
    hdbscan_min_cluster_size: int = 15
    hdbscan_min_samples: Optional[int] = None
    hdbscan_metric: str = "euclidean"
    spectral_affinity: str = "nearest_neighbors"
    spectral_n_neighbors: int = 10
    k_sweep_enabled: bool = False
    k_min: int = 2
    k_max: int = 10
    random_state: int = 42


class CorrelationTarget(BaseModel):
    id: str
    name: str
    kind: str                   # "raw_column" | "expression"
    value: str


class CorrelationRequest(BaseModel):
    feature_matrix_id: str
    preprocessing: MvaPreprocessing = MvaPreprocessing()
    feature_source_kind: str = "X"   # "X" | "pca" | "X_subset"
    feature_source_model_id: Optional[str] = None
    feature_cols: Optional[List[Any]] = None
    targets: List[CorrelationTarget] = []
    method: str = "pearson"          # pearson|spearman|kendall|mutual_info
    fdr_correction: str = "none"     # "none" | "bh"


class PLSDAClass(BaseModel):
    id: str
    name: str
    color: Optional[str] = None
    row_ids: List[int]


class PLSDARequest(BaseModel):
    feature_matrix_id: str
    preprocessing: MvaPreprocessing = MvaPreprocessing(scaling="autoscale")
    classes: List[PLSDAClass]
    # Supervised method dispatch — everything else is method-specific kwargs.
    method: str = "plsda"   # plsda | svm | random_forest | logistic_regression | knn | gradient_boosting
    n_components: int = 3           # PLS-DA latent variables
    classifier_params: Dict[str, Any] = {}
    cv_folds: int = 5
    cv_stratified: bool = True
    cv_repeats: int = 1
    permutation_test: Optional[int] = None
    random_state: int = 42


class MvaJobResponse(BaseModel):
    job_id: str


class MvaJobStatus(BaseModel):
    job_id: str
    status: str                 # "pending" | "running" | "completed" | "error"
    progress: float = 0.0
    message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class MvaModelSummary(BaseModel):
    model_id: str
    method: str
    feature_matrix_sig: str
    model_sig: str
    created_at: float


class ReferenceSpectrumResponse(BaseModel):
    shifts: List[float]
    intensities: List[float]
    kind: str


class MvaInvalidationStatus(BaseModel):
    mva_version: int
