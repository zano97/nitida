"""
Map analysis API routes: heatmaps, profile cuts, parameter calculator.
"""

import numpy as np
import pandas as pd
import threading
import uuid
from fastapi import APIRouter, Request, HTTPException

from models.schemas import (
    MapAnalysisRequest, MapStatusResponse, MapResultsResponse,
    HeatmapRequest, HeatmapDataResponse,
    ProfileCutRequest, ProfileCutResponse,
    CustomParameterRequest, RefitPointRequest,
)
from core.peak_detection import remove_cosmic_rays
from core.background import subtract_background
from core.fitting import (
    multi_lorentzian, multi_peak,
    compute_fwhm, eta_for_shape,
    robust_multi_peak_fit_lmfit, fit_multi_peaks,
    LMFIT_AVAILABLE,
)
from api.routes_data import get_spectrum_from_point

router = APIRouter()

# Store for running map jobs
_map_jobs = {}


def _run_map_analysis(session, body, job_id):
    """Run map analysis in a background thread."""
    try:
        session.map_running = True
        session.map_progress = 0.0
        session.map_error = None

        data = session.data
        if data is None:
            session.map_running = False
            session.map_error = "No data loaded"
            return

        num_peaks = body.num_peaks
        initial_params = np.array(body.initial_params) if body.initial_params else session.fit_params

        if initial_params is None:
            session.map_running = False
            session.map_error = "No fit parameters available. Run a single-spectrum fit first."
            return

        # Build background params
        bg_params = None
        if body.background_params:
            bg_params = body.background_params.model_dump()
        elif session.background_subtracted:
            bg_params = session.background_params.copy()

        # Thread cosmic-ray-removal setting into background_params dict so the
        # multiprocessing map workers (which don't have access to session) can
        # check it.
        if bg_params is None:
            bg_params = {}
        bg_params['cosmic_ray_removal'] = getattr(session, 'cosmic_ray_removal', True)

        excluded_regions = [tuple(r) for r in body.excluded_regions] if body.excluded_regions else session.excluded_regions

        # Do NOT pre-crop data here! The analysis functions must apply
        # background subtraction on the FULL spectrum first, then crop.
        # Pre-cropping changes the polynomial background → wrong results.
        working_data = data.copy()
        crop_p = (body.crop_min, body.crop_max) if body.crop_min is not None else None

        use_lmfit = body.method.value == 'lmfit' and LMFIT_AVAILABLE
        peak_shape = body.peak_shape.value

        def progress_callback(progress):
            session.map_progress = progress

        from core.map_analysis import analyze_multi_peak_map_lmfit, analyze_multi_peak_map

        if use_lmfit:
            results = analyze_multi_peak_map_lmfit(
                working_data, initial_params, num_peaks,
                _progress_callback=progress_callback,
                use_reference_point=body.use_reference_point,
                background_params=bg_params,
                excluded_regions=excluded_regions,
                crop_params=crop_p,
                peak_shape=peak_shape,
            )
        else:
            results = analyze_multi_peak_map(
                working_data, initial_params, num_peaks,
                _progress_callback=progress_callback,
                background_params=bg_params,
                excluded_regions=excluded_regions,
                use_parallel=True,
                use_lmfit=False,
                crop_params=crop_p,
                use_rigid_constraints=body.use_rigid_constraints,
                rigid_constraints=body.rigid_constraints if body.rigid_constraints else None,
                peak_shape=peak_shape,
            )

        session.map_results = results
        session.peak_shape = peak_shape
        session.map_progress = 1.0
        session.map_running = False

        # Register the auto-generated peak amplitude ratios as expressions
        # so `_recalc_custom_at_pixel` refreshes them after refit/revert.
        # `core.map_analysis._process_single_spectrum` computes
        # `ratio_pJ_pK = peakJ_amp / peakK_amp` for every unique pair
        # (lines 281-290 of map_analysis.py). Without registering the
        # expression here, those pivots stay frozen at their map-analysis
        # values and heatmap refits leave derived-ratio pixels unchanged.
        if not hasattr(session, "custom_parameter_expressions") or \
                session.custom_parameter_expressions is None:
            session.custom_parameter_expressions = {}
        for j in range(num_peaks):
            for k in range(j + 1, num_peaks):
                key = f"ratio_p{j + 1}_p{k + 1}"
                if key in results:
                    session.custom_parameter_expressions[key] = (
                        f"peak{j + 1}_amp / peak{k + 1}_amp"
                    )

        # A fresh map fit replaces everything — bump so heatmap/surface
        # query keys change and stale previous-map plots get evicted.
        session.map_results_version += 1
        # Also invalidate peak-parameter MVA feature matrices.
        session.invalidate_mva("fit")

    except Exception as e:
        import traceback
        traceback.print_exc()
        session.map_running = False
        session.map_progress = 0.0
        session.map_error = str(e)


@router.post("/analyze")
async def start_map_analysis(request: Request, body: MapAnalysisRequest):
    """Start map analysis (runs in background thread)."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    if session.map_running:
        raise HTTPException(status_code=409, detail="Map analysis already running")

    job_id = str(uuid.uuid4())
    session.map_job_id = job_id

    # Launch in background thread
    thread = threading.Thread(target=_run_map_analysis, args=(session, body, job_id))
    thread.daemon = True
    thread.start()

    return {"job_id": job_id, "message": "Map analysis started"}


@router.get("/status/{job_id}")
async def get_map_status(request: Request, job_id: str):
    """Get map analysis progress."""
    session = request.state.session

    if session.map_job_id != job_id:
        raise HTTPException(status_code=404, detail="Job not found")

    if session.map_running:
        return MapStatusResponse(
            status="running",
            progress=session.map_progress,
        )
    elif session.map_results is not None:
        return MapStatusResponse(
            status="completed",
            progress=1.0,
        )
    else:
        return MapStatusResponse(
            status="error",
            progress=0.0,
            message=getattr(session, 'map_error', None) or "Analysis failed",
        )


@router.get("/results")
async def get_map_results(request: Request):
    """Get map analysis results summary."""
    session = request.state.session

    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")

    results = session.map_results
    available_params = [k for k in results.keys() if k != "popt_json"]

    # Get coordinate lists
    first_key = available_params[0] if available_params else list(results.keys())[0]
    pivot = results[first_key]
    x_values = [float(x) for x in pivot.columns.tolist()]
    y_values = [float(y) for y in pivot.index.tolist()]

    return MapResultsResponse(
        available_parameters=available_params,
        num_points=len(x_values) * len(y_values),
        x_values=x_values,
        y_values=y_values,
        map_results_version=int(getattr(session, 'map_results_version', 0)),
    )


def _lookup_pivot_raw(pivot, x: float, y: float):
    """Look up a raw cell value (may be string, float, or NaN)."""
    if pivot is None:
        return None
    try:
        cols = np.asarray(pivot.columns, dtype=float)
        rows = np.asarray(pivot.index, dtype=float)
        x_idx = int(np.argmin(np.abs(cols - x)))
        y_idx = int(np.argmin(np.abs(rows - y)))
        return pivot.iloc[y_idx, x_idx]
    except Exception:
        return None


@router.get("/point-params")
async def get_point_params(request: Request, x: float, y: float):
    """Return the REAL fit parameters for this map point."""
    session = request.state.session

    num_peaks = session.num_peaks
    if num_peaks == 0:
        raise HTTPException(status_code=400, detail="No fit configured")
    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")

    # Try to get the REAL popt from popt_json (string like "1.2,3.4,5.6,...")
    popt = None
    cell = _lookup_pivot_raw(session.map_results.get("popt_json"), x, y)
    if isinstance(cell, str) and "," in cell:
        try:
            popt = [float(v) for v in cell.split(",")]
        except (ValueError, AttributeError):
            pass

    # Fallback: reconstruct from amp/pos/fwhm + baselines from global fit
    if popt is None:
        popt = []
        global_fit = session.fit_params
        for j in range(num_peaks):
            amp = _lookup_pivot(session.map_results.get(f"peak{j + 1}_amp"), x, y)
            pos = _lookup_pivot(session.map_results.get(f"peak{j + 1}_pos"), x, y)
            fwhm = _lookup_pivot(session.map_results.get(f"peak{j + 1}_fwhm"), x, y)
            # Use individual baseline from global fit if available
            d = float(global_fit[j * 4 + 3]) if global_fit is not None and j * 4 + 3 < len(global_fit) else 0.0
            popt.extend([amp, pos, max(0.1, fwhm / 2), d])
        # Use global baseline from fit if available
        bl = float(global_fit[-1]) if global_fit is not None and len(global_fit) > 0 else 0.0
        popt.append(bl)

    peaks = []
    for j in range(num_peaks):
        if j * 4 + 3 < len(popt):
            peaks.append({
                "amplitude": float(popt[j * 4]),
                "position": float(popt[j * 4 + 1]),
                "sigma": float(popt[j * 4 + 2]),
                "fwhm": 2 * abs(float(popt[j * 4 + 2])),
            })

    r_sq = _lookup_pivot(session.map_results.get("r_squared"), x, y)

    point_key = f"{x},{y}"
    refitted = point_key in session.refitted_points
    original = session.refitted_points.get(point_key) if refitted else None

    return {
        "popt": popt,
        "num_peaks": num_peaks,
        "peaks": peaks,
        "r_squared": float(r_sq),
        "refitted": refitted,
        "original": original,
    }


def _lookup_pivot(pivot, x: float, y: float) -> float:
    """Look up a value in a pivot table by nearest coordinate."""
    if pivot is None:
        return 0.0
    try:
        cols = np.asarray(pivot.columns, dtype=float)
        rows = np.asarray(pivot.index, dtype=float)
        x_idx = int(np.argmin(np.abs(cols - x)))
        y_idx = int(np.argmin(np.abs(rows - y)))
        val = float(pivot.iloc[y_idx, x_idx])
        return val if not np.isnan(val) else 0.0
    except Exception:
        return 0.0


def _locate_in_pivot(pivot, x: float, y: float):
    """Return (y_idx, x_idx) of the nearest cell in a pivot table."""
    idx_arr = np.asarray(pivot.index, dtype=float)
    col_arr = np.asarray(pivot.columns, dtype=float)
    return int(np.argmin(np.abs(idx_arr - y))), int(np.argmin(np.abs(col_arr - x)))


# ---------------------------------------------------------------------------
# Custom parameter expression evaluation
# ---------------------------------------------------------------------------
#
# Custom parameters (e.g. "ratio_p1_p2 = peak1_amp / peak2_amp") are user-
# authored expressions saved via POST /api/map/custom-parameter. They are
# evaluated ONCE at creation time and stored as a pivot in session.map_results.
# Without further care, any refit that changes the underlying peak pivots
# would leave the derived custom pivot STALE — the user refits a pixel,
# peak1_amp updates, but the ratio heatmap still shows the old color because
# ratio_p1_p2 was frozen at creation.
#
# Fix: remember the original expression string in
# session.custom_parameter_expressions, and after any single-pixel mutation
# (refit / revert), re-evaluate each expression JUST at that (yi, xi) cell
# — not the whole 121×121 grid, which would be wasteful. The expression is
# element-wise numpy, so the per-pixel scalar result is exactly what a
# full-grid recomputation would produce at that cell.

_SAFE_NUMPY_NAMES = [
    # constants
    'pi', 'e', 'inf', 'nan',
    # core arithmetic
    'sqrt', 'cbrt', 'square', 'abs', 'absolute',
    'exp', 'exp2', 'expm1', 'log', 'log2', 'log10', 'log1p',
    'power', 'sign', 'floor', 'ceil', 'round', 'rint', 'trunc',
    # trig
    'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan', 'arctan2',
    'sinh', 'cosh', 'tanh', 'deg2rad', 'rad2deg',
    # element-wise reducers / selection
    'maximum', 'minimum', 'clip', 'where',
    # array-reducing
    'mean', 'median', 'std', 'var', 'sum', 'prod', 'min', 'max',
    'nanmean', 'nanmedian', 'nanstd', 'nanvar', 'nansum', 'nanprod',
    'nanmax', 'nanmin',
]


def _normalize_expression(expression: str) -> str:
    """Pre-process user expression: unicode math → ASCII, ^ → ** ."""
    unicode_map = {
        'π': 'pi', 'Π': 'pi',
        '×': '*', '·': '*', '−': '-', '–': '-', '—': '-',
        '÷': '/',
        '∞': 'inf',
    }
    for src, dst in unicode_map.items():
        expression = expression.replace(src, dst)
    return expression.replace('^', '**')


def _build_expression_namespace(map_values_at_cell: dict) -> dict:
    """Build the eval namespace for a custom expression.

    `map_values_at_cell` is a dict of scalar floats like
    {"peak1_amp": 1018.46, "peak2_amp": 315.19, ...} when evaluating for
    a single pixel, OR a dict of 2D numpy arrays when evaluating full-map.
    Both forms work because numpy math is polymorphic scalar/array.
    """
    ns: dict = {}
    for key, val in map_values_at_cell.items():
        if key == "popt_json":
            continue
        safe_key = key.replace(' ', '_').replace('-', '_')
        ns[safe_key] = val
        ns[key] = val
    safe_funcs = {name: getattr(np, name) for name in _SAFE_NUMPY_NAMES if hasattr(np, name)}
    ns.update(safe_funcs)
    ns['np'] = type('np', (), safe_funcs)()
    ns.setdefault('ln', np.log)
    return ns


def _recalc_custom_at_pixel(session, x: float, y: float) -> None:
    """Re-evaluate every stored custom expression at the single (yi, xi)
    cell matching (x, y), updating session.map_results[param_name] in place.

    Skipped silently if the session has no stored expressions — older
    sessions created before this field existed just won't auto-refresh,
    which matches the historical behavior (no regression).
    """
    exprs = getattr(session, "custom_parameter_expressions", None)
    if not exprs:
        return
    # Build a scalar namespace by sampling every BASE pivot at (yi, xi).
    base_vals: dict = {}
    first_param = None
    for key, pivot in session.map_results.items():
        if key in exprs:
            continue  # skip custom params — we're about to overwrite these
        if key == "popt_json":
            continue
        try:
            yi, xi = _locate_in_pivot(pivot, x, y)
            base_vals[key] = float(pivot.iloc[yi, xi])
        except Exception:  # noqa: BLE001
            continue
        if first_param is None:
            first_param = key

    if first_param is None:
        return

    ns = _build_expression_namespace(base_vals)
    # Use the first base pivot's indexing to resolve (yi, xi) for writes.
    write_pivot_ref = session.map_results[first_param]
    yi, xi = _locate_in_pivot(write_pivot_ref, x, y)

    for param_name, expr in exprs.items():
        try:
            normalized = _normalize_expression(expr)
            scalar = eval(normalized, {"__builtins__": {}}, ns)
            pivot = session.map_results.get(param_name)
            if pivot is None:
                continue
            old = pivot.iloc[yi, xi]
            pivot.iloc[yi, xi] = float(scalar) if scalar is not None else float("nan")
            session.map_results[param_name] = pivot  # explicit re-bind
            print(
                f"[custom-recalc] {param_name} at (yi={yi}, xi={xi}): "
                f"{old!r} -> {pivot.iloc[yi, xi]!r}  (expr={expr!r})",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            # Don't block the refit on a single bad expression; log and skip.
            print(f"[custom-recalc] SKIP {param_name} ({expr!r}): {exc}",
                  flush=True)


@router.post("/revert-point")
async def revert_point(request: Request, x: float, y: float):
    """Revert a refitted point back to its original map analysis values."""
    session = request.state.session
    point_key = f"{x},{y}"

    if point_key not in session.refitted_points:
        raise HTTPException(status_code=404, detail="This point was not refitted")
    if session.map_results is None:
        raise HTTPException(status_code=400, detail="No map results")

    orig = session.refitted_points[point_key]
    num_peaks = session.num_peaks

    # Restore every per-peak parameter that was snapshotted on first refit.
    # `eta` was missing previously — that's why the shape factor got stuck on
    # the refitted value. `popt_json` is restored below (single row).
    try:
        for j in range(num_peaks):
            for suffix in ("amp", "pos", "fwhm", "eta"):
                key = f"peak{j + 1}_{suffix}"
                if key in session.map_results and key in orig and orig[key] is not None:
                    pivot = session.map_results[key]
                    yi, xi = _locate_in_pivot(pivot, x, y)
                    pivot.iloc[yi, xi] = orig[key]
        if "r_squared" in orig and "r_squared" in session.map_results and orig["r_squared"] is not None:
            pivot = session.map_results["r_squared"]
            yi, xi = _locate_in_pivot(pivot, x, y)
            pivot.iloc[yi, xi] = orig["r_squared"]
        if "popt_json" in orig and "popt_json" in session.map_results and orig["popt_json"] is not None:
            pivot = session.map_results["popt_json"]
            yi, xi = _locate_in_pivot(pivot, x, y)
            pivot.iloc[yi, xi] = orig["popt_json"]
    except Exception as exc:  # noqa: BLE001
        # Surface the real cause — "Revert failed" toast in the frontend used
        # to hide whether it was a lookup error, a type error, etc.
        import logging as _logging
        _logging.getLogger(__name__).exception("revert-point failed")
        raise HTTPException(status_code=500, detail=f"Revert failed: {exc}")

    del session.refitted_points[point_key]

    # After restoring the BASE pivots, re-evaluate any derived custom
    # parameter at this pixel so ratio/ratio-like heatmaps reflect the
    # reverted values too. Without this, a user who has a custom "ratio"
    # active would see the refit color disappear (peaks reverted) but the
    # custom param still showing the refit-era value → confusing.
    _recalc_custom_at_pixel(session, x, y)

    session.map_results_version += 1

    return {
        "success": True,
        "message": "Reverted to original fit",
        "map_results_version": int(session.map_results_version),
    }


@router.post("/heatmap")
async def get_heatmap_data(request: Request, body: HeatmapRequest):
    """Get heatmap data for a specific parameter."""
    session = request.state.session

    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")

    if body.parameter not in session.map_results:
        raise HTTPException(status_code=404, detail=f"Parameter '{body.parameter}' not found")

    pivot = session.map_results[body.parameter]

    # Convert to lists for JSON serialization
    z_data = []
    for _, row in pivot.iterrows():
        z_row = []
        for val in row:
            z_row.append(float(val) if pd.notna(val) else None)
        z_data.append(z_row)

    return HeatmapDataResponse(
        x=[float(x) for x in pivot.columns.tolist()],
        y=[float(y) for y in pivot.index.tolist()],
        z=z_data,
        parameter=body.parameter,
        colorscale=body.colorscale,
        title=body.title or body.parameter,
        x_label=body.x_label or "X Position",
        y_label=body.y_label or "Y Position",
        z_label=body.z_label or body.parameter,
        z_min=body.z_min,
        z_max=body.z_max,
    )


@router.post("/profile-cut")
async def get_profile_cut(request: Request, body: ProfileCutRequest):
    """Extract a profile cut along a path on the map."""
    session = request.state.session

    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")

    if body.parameter not in session.map_results:
        raise HTTPException(status_code=404, detail=f"Parameter '{body.parameter}' not found")

    pivot = session.map_results[body.parameter]

    if len(body.points) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 points for profile cut")

    # Interpolate along the path
    from scipy.interpolate import RegularGridInterpolator

    x_vals = np.array(pivot.columns, dtype=float)
    y_vals = np.array(pivot.index, dtype=float)
    z_vals = pivot.values.astype(float)

    # Replace NaN with 0 for interpolation
    z_vals = np.nan_to_num(z_vals, nan=0.0)

    try:
        interp = RegularGridInterpolator((y_vals, x_vals), z_vals, method='linear', bounds_error=False, fill_value=0.0)
    except Exception:
        raise HTTPException(status_code=500, detail="Could not create interpolator")

    # Generate sample points along the path
    distances = [0.0]
    total_distance = 0.0
    for i in range(1, len(body.points)):
        dx = body.points[i][0] - body.points[i - 1][0]
        dy = body.points[i][1] - body.points[i - 1][1]
        total_distance += np.sqrt(dx**2 + dy**2)
        distances.append(total_distance)

    # Create evenly spaced samples
    sample_distances = np.linspace(0, total_distance, body.num_samples)
    sample_coords = []
    sample_values = []

    for sd in sample_distances:
        # Find which segment this distance falls in
        for i in range(1, len(distances)):
            if sd <= distances[i]:
                frac = (sd - distances[i - 1]) / (distances[i] - distances[i - 1]) if distances[i] != distances[i - 1] else 0
                x = body.points[i - 1][0] + frac * (body.points[i][0] - body.points[i - 1][0])
                y = body.points[i - 1][1] + frac * (body.points[i][1] - body.points[i - 1][1])
                sample_coords.append([x, y])
                val = float(interp((y, x)))
                sample_values.append(val)
                break

    return ProfileCutResponse(
        distances=sample_distances.tolist(),
        values=sample_values,
        coordinates=sample_coords,
    )


@router.post("/custom-parameter")
async def calculate_custom_parameter(request: Request, body: CustomParameterRequest):
    """Calculate a custom parameter expression from map results."""
    session = request.state.session

    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")

    results = session.map_results
    # Normalize once here; the SAME normalized string is what we save, so
    # the per-pixel recalc later uses the exact user-intended expression.
    expression = _normalize_expression(body.expression)

    # Build a full-map namespace (2D numpy arrays). numpy math is element-
    # wise so the result is a 2D array we pivot straight back.
    map_arrays: dict = {}
    for key, pivot in results.items():
        if key == "popt_json":
            continue
        try:
            map_arrays[key] = pivot.values.astype(float)
        except (ValueError, TypeError):
            continue
    namespace = _build_expression_namespace(map_arrays)

    try:
        result_array = eval(expression, {"__builtins__": {}}, namespace)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Expression error: {str(e)}")

    # Create a pivot table from the result
    first_key = list(results.keys())[0]
    template = results[first_key]
    result_pivot = pd.DataFrame(result_array, index=template.index, columns=template.columns)

    # Store in map results + bump version so heatmap/surface queries refetch.
    param_name = body.name or f"custom_{len(results)}"
    session.map_results[param_name] = result_pivot

    # CRUCIAL: remember the expression so refit/revert can auto-recompute
    # this pixel later. Without this, the custom pivot goes stale on every
    # subsequent refit and the heatmap color stops reflecting the fit.
    if not hasattr(session, "custom_parameter_expressions") or \
            session.custom_parameter_expressions is None:
        session.custom_parameter_expressions = {}
    session.custom_parameter_expressions[param_name] = expression

    session.map_results_version += 1

    # Return as heatmap data
    z_data = []
    for _, row in result_pivot.iterrows():
        z_row = [float(val) if pd.notna(val) else None for val in row]
        z_data.append(z_row)

    return {
        "parameter": param_name,
        "x": [float(x) for x in template.columns.tolist()],
        "y": [float(y) for y in template.index.tolist()],
        "z": z_data,
        "map_results_version": int(session.map_results_version),
    }


@router.post("/refit-point")
async def refit_single_point(request: Request, body: RefitPointRequest):
    """Re-fit a single spectrum in the map."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    point_data = get_spectrum_from_point(session.data, body.x, body.y)
    if point_data.empty:
        raise HTTPException(status_code=404, detail=f"No data at ({body.x}, {body.y})")

    raman_shift = point_data['Raman_shift'].values.astype(float)
    intensity = point_data['Intensity'].values.astype(float)

    # Cosmic rays first, on the raw spectrum — the same order as the map workers
    # (core/map_analysis.py), so a refit sees exactly what the map fit saw.
    if getattr(session, 'cosmic_ray_removal', True):
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

    # Apply background subtraction
    if session.background_subtracted:
        bg_params = {k: v for k, v in session.background_params.items() if k != 'method'}
        method = session.background_params.get('method', 'polynomial')
        excluded = session.excluded_regions if session.excluded_regions else None
        _, intensity = subtract_background(raman_shift, intensity, method=method,
                                           exclude_regions=excluded, **bg_params)

    # Apply crop
    if session.crop_min is not None and session.crop_max is not None:
        mask = (raman_shift >= session.crop_min) & (raman_shift <= session.crop_max)
        raman_shift = raman_shift[mask]
        intensity = intensity[mask]

    # If the caller switched peak shape after the initial map fit, don't trust
    # slot 4 of the stored popt — it means something different under a new shape.
    prev_shape = getattr(session, 'peak_shape', 'lorentzian')
    peak_shape = body.peak_shape.value
    if body.initial_params:
        initial_params = np.array(body.initial_params)
    elif session.fit_params is not None and peak_shape == prev_shape:
        initial_params = session.fit_params
    elif session.fit_params is not None:
        # Reset slot 4 to a sane default for the new shape (0.5 for Voigt η, 0 else)
        reseeded = np.array(session.fit_params, dtype=float, copy=True)
        default_d = 0.5 if peak_shape == 'voigt' else 0.0
        for j in range(body.num_peaks):
            if j * 4 + 3 < len(reseeded):
                reseeded[j * 4 + 3] = default_d
        initial_params = reseeded
    else:
        initial_params = None

    use_lmfit = body.method.value == 'lmfit' and LMFIT_AVAILABLE

    rigid = body.rigid_constraints if body.use_rigid_constraints else None

    try:
        if use_lmfit:
            popt, fit_info = robust_multi_peak_fit_lmfit(
                raman_shift, intensity,
                initial_params=initial_params,
                num_peaks=body.num_peaks,
                use_rigid_constraints=body.use_rigid_constraints,
                rigid_constraints=rigid,
                peak_shape=peak_shape,
            )
        else:
            popt, fit_info = fit_multi_peaks(
                raman_shift, intensity,
                initial_params=initial_params,
                num_peaks=body.num_peaks,
                use_rigid_constraints=body.use_rigid_constraints,
                rigid_constraints=rigid,
                peak_shape=peak_shape,
            )

        session.peak_shape = peak_shape
        fitted = multi_peak(raman_shift, peak_shape, *popt)

        # Update map results for this point if available (tolerance lookup)
        if session.map_results:
            # Save original values BEFORE overwriting (only on first refit)
            point_key = f"{body.x},{body.y}"
            if point_key not in session.refitted_points:
                orig = {}
                for j in range(body.num_peaks):
                    orig[f"peak{j + 1}_amp"] = _lookup_pivot(session.map_results.get(f"peak{j + 1}_amp"), body.x, body.y)
                    orig[f"peak{j + 1}_pos"] = _lookup_pivot(session.map_results.get(f"peak{j + 1}_pos"), body.x, body.y)
                    orig[f"peak{j + 1}_fwhm"] = _lookup_pivot(session.map_results.get(f"peak{j + 1}_fwhm"), body.x, body.y)
                    orig[f"peak{j + 1}_eta"] = _lookup_pivot(session.map_results.get(f"peak{j + 1}_eta"), body.x, body.y)
                orig["r_squared"] = _lookup_pivot(session.map_results.get("r_squared"), body.x, body.y)
                # popt_json is a comma-joined string, NOT a float. _lookup_pivot
                # would try `float(...)` and discard the value; use the raw
                # variant to preserve the string so revert can restore it.
                orig["popt_json"] = _lookup_pivot_raw(session.map_results.get("popt_json"), body.x, body.y)
                orig["refit_count"] = 0
                session.refitted_points[point_key] = orig
            session.refitted_points[point_key]["refit_count"] = session.refitted_points[point_key].get("refit_count", 0) + 1

            def _write_cell(key: str, value) -> None:
                """Write a single cell into session.map_results[key].

                Under pandas 3.0 Copy-on-Write, `iloc` writes on a local
                reference still propagate for plain dict-held DataFrames
                (confirmed by test), but we re-assign the key explicitly
                afterwards as belt-and-suspenders — if a future pandas or
                a weird object chain ever broke in-place mutation, the
                re-assignment guarantees the dict sees the new value.

                The log includes `id(session)` and `id(session.map_results)`
                so we can cross-check against the heatmap-read log and
                confirm we're mutating the same object the reader sees —
                this nails down whether Nuitka creates duplicate session
                instances (a documented failure mode for bundled apps).
                """
                pivot = session.map_results[key]
                yi, xi = _locate_in_pivot(pivot, body.x, body.y)
                old = pivot.iloc[yi, xi]
                pivot.iloc[yi, xi] = value
                session.map_results[key] = pivot  # explicit re-bind
                print(
                    f"[refit-write] sid={id(session):x} mid={id(session.map_results):x} "
                    f"{key} at (yi={yi}, xi={xi}): {old!r} -> {value!r}",
                    flush=True,
                )

            for j in range(body.num_peaks):
                c_slot = float(popt[j * 4 + 2])
                d_slot = float(popt[j * 4 + 3])
                if f'peak{j + 1}_pos' in session.map_results:
                    _write_cell(f'peak{j + 1}_pos', float(popt[j * 4 + 1]))
                if f'peak{j + 1}_amp' in session.map_results:
                    _write_cell(f'peak{j + 1}_amp', float(popt[j * 4]))
                if f'peak{j + 1}_fwhm' in session.map_results:
                    _write_cell(f'peak{j + 1}_fwhm', compute_fwhm(peak_shape, c_slot, d_slot))
                if f'peak{j + 1}_eta' in session.map_results:
                    _write_cell(f'peak{j + 1}_eta', eta_for_shape(peak_shape, d_slot))
            if "r_squared" in session.map_results and fit_info.get("r_squared") is not None:
                _write_cell("r_squared", float(fit_info["r_squared"]))
            # Store full popt so the real fit can be displayed later
            if "popt_json" in session.map_results:
                _write_cell("popt_json", ",".join(str(float(v)) for v in popt))

            # Re-evaluate every stored custom parameter expression at THIS
            # pixel only. This is what makes derived heatmaps (like
            # "peak1_amp / peak2_amp") refresh after a refit — previously
            # the custom pivot was frozen at creation and a refit would
            # update peak1_amp but leave the ratio visually unchanged.
            # Per-pixel, not full-map, because the expression is element-
            # wise so only this one cell can have changed.
            _exprs_state = getattr(session, "custom_parameter_expressions", None)
            # Also handle the case where map_results contains a param that's
            # NOT in base peaks (i.e. it's user-derived) but we don't have an
            # expression stored for it — means it was created before the new
            # code path. In that case, warn loudly so the user knows to
            # recreate it.
            _base_keys = {
                k for k in session.map_results.keys()
                if k in ("popt_json", "r_squared")
                or k.startswith("peak")
            }
            _custom_keys = [k for k in session.map_results.keys()
                            if k not in _base_keys]
            _missing = [k for k in _custom_keys
                        if not _exprs_state or k not in _exprs_state]
            print(
                f"[refit-recalc] exprs_stored={list(_exprs_state) if _exprs_state else []} "
                f"custom_in_map={_custom_keys} missing_expressions={_missing}",
                flush=True,
            )
            if _missing:
                print(
                    f"[refit-recalc] WARNING: {_missing} were created before "
                    "expressions were tracked — delete and re-create them via "
                    "the Custom Parameter Calculator so auto-recalc works.",
                    flush=True,
                )
            _recalc_custom_at_pixel(session, body.x, body.y)

            session.map_results_version += 1

        peaks_info = []
        for i in range(body.num_peaks):
            c_slot = float(popt[i * 4 + 2])
            d_slot = float(popt[i * 4 + 3])
            peaks_info.append({
                'index': i + 1,
                'amplitude': float(popt[i * 4]),
                'position': float(popt[i * 4 + 1]),
                'sigma': abs(c_slot),
                'fwhm': compute_fwhm(peak_shape, c_slot, d_slot),
                'eta': eta_for_shape(peak_shape, d_slot),
            })

        return {
            "success": True,
            "popt": popt.tolist(),
            "peaks": peaks_info,
            "r_squared": fit_info.get('r_squared'),
            "raman_shift": raman_shift.tolist(),
            "intensity": intensity.tolist(),
            "fitted": fitted.tolist(),
            # Echo the post-refit version so the frontend can push it
            # directly into its ["map","results"] cache via setQueryData
            # without needing a second round-trip. Eliminates the race where
            # the heatmap re-fetches BEFORE the /map/results GET has landed
            # with the bumped version.
            "map_results_version": int(getattr(session, 'map_results_version', 0)),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
