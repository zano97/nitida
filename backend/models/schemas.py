"""
Pydantic models for Nitida API requests and responses.
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union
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


# ---- Request Models ----

class LoadPathRequest(BaseModel):
    file_path: str
    data_format: DataFormat = DataFormat.auto
    max_lines: Optional[int] = None
    downsample: Optional[int] = None
    # Layout override for spectra without coordinates ("Frame N" series of
    # Renishaw, tables with one spectrum per column); ignored for every other
    # file. "auto": perfect-square frame count (>= 4x4) → map, else
    # collection. "map" + frame_map_width=W → W columns x (spectra / W) rows.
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


class SetSampleRequest(BaseModel):
    x: float
    y: float


class BackgroundParams(BaseModel):
    """The limits are what the methods can work with; the sliders of the page stay well inside."""
    model_config = ConfigDict(allow_inf_nan=False)
    method: BackgroundMethod = BackgroundMethod.polynomial
    degree: int = Field(default=3, ge=0, le=15)
    lambda_val: float = Field(default=1e5, ge=1, le=1e12)
    ratio: float = Field(default=0.001, gt=0, lt=1)
    iterations: int = Field(default=10, ge=1, le=2000)
    window_size: int = Field(default=50, ge=1, le=10_000)
    num_points: int = Field(default=100, ge=2, le=100_000)
    smoothing: bool = True
    non_negative: bool = True

    @model_validator(mode="before")
    @classmethod
    def _own_start_values(cls, values: Any) -> Any:
        """These two mean something else to each method: 10 iterations are plenty for arPLS, with so
        few SNIP takes a part of every peak away, and with 100 it leaves the humps of the background."""
        if not isinstance(values, dict):
            return values
        start = {"rolling_ball": {"iterations": 3}, "SNIP": {"iterations": 30, "window_size": 5}}
        return {**start.get(str(values.get("method")), {}), **values}


class BackgroundRequest(BaseModel):
    params: BackgroundParams
    excluded_regions: List[List[float]] = []
    spectrum_x: Optional[float] = None
    spectrum_y: Optional[float] = None
    cosmic_ray_removal: bool = True


class PeakDetectionRequest(BaseModel):
    prominence: float = Field(default=0.05, ge=0, le=1)   # smallest peak, as a fraction of the tallest
    width: float = Field(default=0, ge=0)                 # smallest FWHM (cm^-1)
    num_peaks: Optional[int] = Field(default=None, ge=1, le=30)   # exactly this many; None = all of them
    peak_shape: PeakShape = PeakShape.lorentzian


class PeakInfo(BaseModel):
    """A peak to start from; ``width`` is its FWHM (cm^-1), the height is only informative."""
    position: float
    height: Optional[float] = None
    width: Optional[float] = None
    assignment: Optional[str] = None


class PeakModel(BaseModel):
    """What to fit. The Fit page, the map and the refit of a pixel all send this."""
    num_peaks: int
    method: FitMethod = FitMethod.lmfit
    peak_shape: PeakShape = PeakShape.lorentzian
    # Where the peaks start: a list (preferred) or a stored popt (4N + 1 numbers).
    # With neither, they are detected.
    peaks: Optional[List[PeakInfo]] = None
    initial_params: Optional[List[float]] = None
    # {"0": {"amplitude": [min, max], "position": [min, max], "width": [min, max]}}, width = FWHM;
    # null instead of a number leaves that end open
    use_rigid_constraints: bool = False
    rigid_constraints: Optional[Dict[str, Any]] = None
    # How far (+- cm^-1) a peak without position limits may move; None = automatic
    max_shift: Optional[float] = Field(default=None, ge=0)


class FitRequest(PeakModel):
    pass


class MapAnalysisRequest(PeakModel):
    """Without ``peaks`` or ``initial_params`` the map repeats the fit of the Fit page.
    The background, excluded regions and crop are the applied ones unless given here."""
    num_peaks: Optional[int] = None
    use_reference_point: bool = True      # also try each neighbour's solution
    rows: List[str] = []                  # the rows of the peak table, for the page: names given later belong to them
    background_params: Optional[BackgroundParams] = None
    excluded_regions: Optional[List[List[float]]] = None
    crop_min: Optional[float] = None
    crop_max: Optional[float] = None


class CustomParameterRequest(BaseModel):
    expression: str
    name: Optional[str] = None


class RefitPointRequest(PeakModel):
    x: float
    y: float


# ---- Visualization plot requests (new router) ----

class FontSizes(BaseModel):
    title: int = 20
    axes: int = 16
    ticks: int = 12
    legend: int = 14
    colorbar: int = 14


class SpectrumPlotRequest(BaseModel):
    x: Optional[float] = None
    y: Optional[float] = None
    show_processed: bool = False
    whole_range: bool = False       # with what the crop leaves out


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
    # Leave out the pixels where the peak cannot be told from the noise.
    hide_noise: bool = False
    colorscale: str = "Viridis"
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    interpolation: str = "None"  # "None" | "Smooth (Bicubic)" | "Smooth (Gaussian)"
    title: Optional[str] = None
    x_label: Optional[str] = None
    y_label: Optional[str] = None
    colorbar_label: Optional[str] = None
    fonts: Optional[FontSizes] = None
    show_values: bool = True
    free_zoom: bool = False


class Surface3DPlotRequest(BaseModel):
    parameter: str
    hide_noise: bool = False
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
    hide_noise: bool = False
    #   vertical    the pixels along Y nearest to X = coord
    #   horizontal  the pixels along X nearest to Y = coord
    #   mean_x      for each Y, the mean over X
    #   mean_y      for each X, the mean over Y
    mode: Literal["vertical", "horizontal", "mean_x", "mean_y"]
    coord: Optional[float] = None
    y_label: Optional[str] = None
    # Which pixels a mean is made of; None = all.
    x_range: Optional[Tuple[float, float]] = None       # μm
    y_range: Optional[Tuple[float, float]] = None       # μm
    value_min: Optional[float] = None
    value_max: Optional[float] = None


class FittedSpectrumRequest(BaseModel):
    x: float
    y: float
    num_peaks: int
    popt_override: Optional[List[Optional[float]]] = None
    mode: str = "fitted"  # "original" | "processed" | "fitted"


class ExportDataRequest(BaseModel):
    format: ExportFormat = ExportFormat.csv
    scope: str = "current"  # "current" | "all"
    parameter: Optional[str] = None
    parameters: Optional[List[str]] = None


class ExportFigureRequest(BaseModel):
    data: List[Dict[str, Any]]
    layout: Dict[str, Any] = {}
    config: Optional[Dict[str, Any]] = None


class PeakRow(BaseModel):
    """One row of the peak table. ``width`` and the width limits are FWHM (cm^-1)."""
    model_config = ConfigDict(allow_inf_nan=False)
    position: float
    width: float = Field(default=10.0, gt=0)
    amplitude: Optional[float] = None      # only to draw the start: the fit computes it
    enabled: bool = True
    label: Optional[str] = None
    # An end that is None is automatic (it follows the start).
    limits: Optional[Dict[Literal["amplitude", "position", "width"],
                          Tuple[Optional[float], Optional[float]]]] = None


class DetectionSettings(BaseModel):
    prominence: float = Field(default=0.05, ge=0, le=1)
    width: float = Field(default=0, ge=0)


class FitSettings(BaseModel):
    """The fit configuration of the interface, as it is stored in a settings file."""
    method: FitMethod = FitMethod.lmfit
    peak_shape: PeakShape = PeakShape.lorentzian
    num_peaks: Optional[int] = Field(default=None, ge=1, le=30)
    max_shift: Optional[float] = Field(default=None, ge=0)
    use_rigid_constraints: bool = False
    detection: DetectionSettings = DetectionSettings()
    peaks: List[PeakRow] = []


class CurrentSettingsRequest(BaseModel):
    fit: Optional[FitSettings] = None      # None: the last fit
    name: Optional[str] = None


class ApplySettingsRequest(BaseModel):
    settings: Any      # any JSON file: what is wrong in it is said by settings_manager


class AssistantScreen(BaseModel):
    """What only the page knows: the material, and the names the peaks have on it."""
    material: str = Field("", max_length=200)
    fit_names: List[str] = Field([], max_length=30)
    map_names: List[str] = Field([], max_length=30)
    papers: bool = False                # they may be searched on the internet


class AssistantAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    screen: AssistantScreen = AssistantScreen()


class AssistantAbout(BaseModel):
    """What a button is about: see ``ai.question.About``."""
    peaks: List[Annotated[int, Field(ge=0)]] = Field([], max_length=30)
    place: Optional[float] = None
    quantity: Literal["", "pos", "fwhm", "amp", "area", "distance", "ratio"] = ""
    parameter: str = Field("", max_length=300)
    materials: List[str] = Field([], max_length=10)
    words: str = Field("", max_length=300)


class AssistantRunRequest(BaseModel):
    """A button: a function by its name, with what it is about or the question it was chosen for."""
    function: str
    question: str = Field("", max_length=2000)
    about: Optional[AssistantAbout] = None
    others: List[str] = Field([], max_length=3)
    instead_of: str = ""                # the result it takes the place of
    screen: AssistantScreen = AssistantScreen()


# ---- Response Models ----

class DataInfoResponse(BaseModel):
    loaded: bool
    file: Optional[str] = None
    num_points: Optional[int] = None
    num_spectra: Optional[int] = None
    grid: Optional[List[int]] = None  # columns and rows of a map
    x_range: Optional[List[float]] = None
    y_range: Optional[List[float]] = None
    shift_range: Optional[List[float]] = None
    data_format: Optional[str] = None
    data_mode: Optional[str] = None  # "map" | "single" | "collection"
    sample_coords: Optional[List[float]] = None
    spectrum_names: Optional[List[str]] = None      # of a table with one spectrum per column
    background_subtracted: bool = False
    has_crop: bool = False
    has_fit: bool = False
    has_map_results: bool = False
    mva_version: int = 0
    mva_results: List[str] = []  # what the Multivariate page can ask for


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
    warnings: List[str] = []
    # How it was obtained: the request, the starting peaks and where they came from.
    spec: Optional[Dict[str, Any]] = None
    start: List[Dict[str, Any]] = []
    start_source: Optional[str] = None
    # The sample, background or crop changed after this fit.
    stale: bool = False
    # Method, shape, sample point and time of the fit. Every selector of the page can
    # change without a new fit, so whatever labels the results must read this.
    fit_context: Optional[Dict[str, Any]] = None


class MapStatusResponse(BaseModel):
    job_id: Optional[str] = None
    status: str  # "idle", "running", "completed", "cancelled", "error"
    progress: float = 0.0
    message: Optional[str] = None


class MapResultsResponse(BaseModel):
    available_parameters: List[str]
    # How a formula refers to each of them, see core.expressions.identifier.
    formula_names: List[str]
    # The parameters the user made, with their formulas.
    own_formulas: Dict[str, str] = {}
    num_points: int
    x_values: List[float]
    y_values: List[float]
    # Monotonic counter that increments on every mutation of map_results
    # (refits, custom-parameter additions, etc.). Used by the frontend as a
    # cache-buster so heatmap / surface plots always refetch after a mutation.
    map_results_version: int = 0
    info: Optional[Dict[str, Any]] = None    # see core.map_analysis.MapFit.info
    refitted_pixels: int = 0
    # Background, crop or cosmic rays were changed after this map was made.
    stale: bool = False


class SettingsResponse(BaseModel):
    success: bool
    message: str
    settings: Dict[str, Any]
    fit: Dict[str, Any]    # the entries of FitSettings that the file has: what the Fit page must become
    notes: List[str] = []


# ---------------------------------------------------------------------------
# Multivariate analysis (/api/mva/*)
#
# Limits of the numbers are not given here: they depend on the data, and the core
# explains them in a sentence.
# ---------------------------------------------------------------------------


class MvaBody(BaseModel):
    # An option with a wrong name is an error, not an option that is silently not used.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MvaCustomBand(MvaBody):
    min: float
    max: float
    name: Optional[str] = None


class MvaKeypoint(MvaBody):
    shift: float
    tolerance: float = 5.0


class MvaBandsOptions(MvaBody):
    submode: Literal["uniform", "custom", "keypoints"] = "uniform"
    aggregator: Literal["mean", "median", "sum", "integral", "max"] = "mean"
    uniform_start: Optional[float] = None       # None: where the spectra start, and where they stop
    uniform_stop: Optional[float] = None
    uniform_size: Optional[float] = None
    custom: List[MvaCustomBand] = []
    keypoints: List[MvaKeypoint] = []


class MvaDerivedFeature(MvaBody):
    name: str
    expression: str


class MvaPeakParamsOptions(MvaBody):
    parameters: List[str] = []
    derived: List[MvaDerivedFeature] = []
    labels: Dict[str, str] = {}               # parameter -> how the screen calls it


class FeatureMatrixRequest(MvaBody):
    mode: Literal["full_spectra", "bands", "peak_params"]
    bands: MvaBandsOptions = MvaBandsOptions()
    peak_params: MvaPeakParamsOptions = MvaPeakParamsOptions()


class MvaLeftOut(BaseModel):
    reason: str
    count: int


class FeatureMatrixSummary(BaseModel):
    feature_matrix_id: str
    n_rows: int
    n_cols: int
    has_xy: bool                              # the rows have a place on a map
    n_left_out: int
    left_out: List[MvaLeftOut]
    notes: List[str]


class MvaPreprocessing(MvaBody):
    row_norm: Literal["none", "total_area", "max", "vector", "snv", "msc"] = "none"
    scaling: Literal["none", "autoscale", "pareto"] = "none"


class MvaRequest(MvaBody):
    feature_matrix_id: str
    preprocessing: MvaPreprocessing = MvaPreprocessing()


class PCARequest(MvaRequest):
    n_components: int = 5


class DecompositionRequest(MvaRequest):
    method: Literal["nmf", "vca", "mcr"]
    n_components: int = 3
    nmf_init: Literal["nndsvd", "random"] = "nndsvd"
    nmf_beta_loss: Literal["frobenius", "kullback-leibler"] = "frobenius"
    nmf_max_iter: int = 500
    mcr_max_iter: int = 100
    mcr_tol_err: float = 1e-6


class EmbeddingRequest(MvaRequest):
    method: Literal["umap", "tsne"]
    n_components: Literal[2, 3] = 2
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    tsne_perplexity: float = 30.0
    tsne_init: Literal["pca", "random"] = "pca"


class MvaSourceRequest(MvaRequest):
    # The scores of this result instead of the features, which it then brings along.
    source_model_id: Optional[str] = None
    feature_matrix_id: Optional[str] = None


class ClusteringRequest(MvaSourceRequest):
    algorithm: Literal["kmeans", "gmm", "agglomerative", "hdbscan", "spectral"]
    k: int = 3
    k_sweep_enabled: bool = False
    k_min: int = 2
    k_max: int = 10
    gmm_covariance_type: Literal["full", "tied", "diag", "spherical"] = "full"
    agglomerative_linkage: Literal["ward", "average", "complete", "single"] = "ward"
    hdbscan_min_cluster_size: int = 15
    hdbscan_min_samples: Optional[int] = None
    hdbscan_metric: Literal["euclidean", "manhattan"] = "euclidean"


class CorrelationTarget(MvaBody):
    name: str
    value: str                                # a map parameter, or an expression of them


class CorrelationRequest(MvaSourceRequest):
    targets: List[CorrelationTarget] = []
    method: Literal["pearson", "spearman", "kendall"] = "pearson"
    fdr_correction: Literal["none", "bh"] = "none"


class PLSDAClass(MvaBody):
    name: str
    color: Optional[str] = None
    row_ids: List[int]                        # pixel numbers


class SvmParams(MvaBody):
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = "rbf"
    C: float = 1.0


class RandomForestParams(MvaBody):
    n_estimators: int = 200
    max_depth: Optional[int] = None
    min_samples_leaf: int = 1


class LogisticRegressionParams(MvaBody):
    C: float = 1.0
    penalty: Literal["l2", "l1"] = "l2"
    max_iter: int = 500


class KnnParams(MvaBody):
    n_neighbors: int = 5
    weights: Literal["uniform", "distance"] = "uniform"
    metric: Literal["euclidean", "manhattan", "cosine"] = "euclidean"


class GradientBoostingParams(MvaBody):
    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3


class PLSDARequest(MvaRequest):
    classes: List[PLSDAClass]
    method: Literal["plsda", "svm", "random_forest", "logistic_regression", "knn", "gradient_boosting"] = "plsda"
    n_components: int = 3                     # latent variables of PLS-DA
    svm: SvmParams = SvmParams()
    random_forest: RandomForestParams = RandomForestParams()
    logistic_regression: LogisticRegressionParams = LogisticRegressionParams()
    knn: KnnParams = KnnParams()
    gradient_boosting: GradientBoostingParams = GradientBoostingParams()
    cv_folds: int = 5
    cv_repeats: int = 1
    permutation_test: int = 0                 # how many permutations; 0 = no test


class MvaJobResponse(BaseModel):
    job_id: str                               # its result has the same number


class MvaJobStatus(BaseModel):
    status: Literal["running", "completed", "cancelled", "error"]
    message: str                              # what is being done right now
    error: Optional[str] = None


class MvaFact(BaseModel):
    label: str
    value: str


class MvaModelSummary(BaseModel):
    views: List[str]                          # what GET /figure can draw
    facts: List[MvaFact]
    notes: List[str]


MvaTable = List[List[Optional[float]]]          # a row per feature, a column per target; None: no value


class MvaCorrelation(BaseModel):
    feature_names: List[str]
    target_names: List[str]
    feature_axis: Optional[List[float]]       # the Raman shifts, when the features are the points of the spectra
    correlation: MvaTable
    p_values: MvaTable
    q_values: Optional[MvaTable]
    n: List[int]                              # spectra with a value, for every target


class MvaPointValue(BaseModel):
    name: str
    value: Union[float, str]


class MvaPoint(BaseModel):
    shifts: List[float]
    intensities: List[float]
    values: List[MvaPointValue]
    left_out: Optional[str] = None            # why the spectrum has no part in the result
