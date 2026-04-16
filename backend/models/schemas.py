"""
Pydantic models for RamanLab Pro API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Tuple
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
    data_format: DataFormat = DataFormat.standard
    max_lines: Optional[int] = None
    downsample: Optional[int] = None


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
    ollama_available: bool = False
    ollama_installed: bool = False
    model_loaded: bool = False
    model_name: str = ""
    model_pulled: bool = False
    chat_history_length: int = 0


class AISourceResponse(BaseModel):
    title: str = ""
    authors: str = ""
    year: str = ""
    doi: Optional[str] = None
    url: Optional[str] = None
    has_text: bool = False
    has_pdf: bool = False


class FigureJSONResponse(BaseModel):
    data: List[Any] = []
    layout: Dict[str, Any] = {}
    config: Dict[str, Any] = {}
