"""
Map analysis for Raman spectra.

Ported from app.py (lines 1710-2115 for the lmfit variant with PeakTracker,
and 3943-4157 for the curve_fit variant + _process_single_spectrum helper).

Streamlit-free: all progress reporting goes through a `_progress_callback(progress)`
parameter, and all configuration flows through explicit function arguments.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.background import subtract_background
from core.peak_detection import remove_cosmic_rays, detect_peaks
from core.fitting import (
    create_lmfit_model,
    initialize_lmfit_params,
    convert_popt_to_lmfit_params,
    convert_lmfit_result_to_popt,
    robust_multi_peak_fit_lmfit,
    fit_multi_peaks,
    compute_fwhm,
    eta_for_shape,
    LMFIT_AVAILABLE,
)

try:
    from core.peak_tracker import PeakTracker
    PEAK_TRACKER_AVAILABLE = True
except ImportError:
    PEAK_TRACKER_AVAILABLE = False
    PeakTracker = None  # type: ignore

logger = logging.getLogger(__name__)

__all__ = [
    "analyze_multi_peak_map",
    "analyze_multi_peak_map_lmfit",
    "_process_single_spectrum",
]


# ---------------------------------------------------------------------------
# Helper: lmfit single-spectrum worker (top-level for multiprocessing spawn)
# ---------------------------------------------------------------------------

def _fit_lmfit_worker(args: Tuple) -> Dict[str, Any]:
    """Fit one spectrum with lmfit. Top-level function for multiprocessing.

    Args tuple order (keep in sync with the caller):
        (x, y, raman_shift, intensity, initial_params, num_peaks,
         bg_params, excluded_regions, crop_params, peak_shape)
    """
    (x, y, raman_shift, intensity, initial_params, num_peaks,
     bg_params, excluded_regions, crop_params, peak_shape) = args

    def _empty(reason_eta: float = 1.0) -> Dict[str, Any]:
        pk: Dict[str, float] = {}
        for j in range(num_peaks):
            pk[f"peak{j + 1}_pos"] = 0.0
            pk[f"peak{j + 1}_amp"] = 0.0
            pk[f"peak{j + 1}_fwhm"] = 0.0
            pk[f"peak{j + 1}_eta"] = reason_eta
        return {"x": x, "y": y, **pk, "fit_redchi": 999.0, "r_squared": 0.0,
                "_popt": None, "_quality": 999.0}

    if bg_params is None or bg_params.get("cosmic_ray_removal", True):
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

    if bg_params and bg_params.get("method") not in (None, "None", "none"):
        bg_method = bg_params.get("method")
        bg_p = {k: v for k, v in bg_params.items() if k not in ("method", "cosmic_ray_removal")}
        try:
            _, intensity = subtract_background(
                raman_shift, intensity, bg_method,
                exclude_regions=excluded_regions, **bg_p,
            )
        except Exception:
            pass

    if crop_params:
        mask = (raman_shift >= crop_params[0]) & (raman_shift <= crop_params[1])
        raman_shift, intensity = raman_shift[mask], intensity[mask]

    if len(raman_shift) < 10:
        return _empty(eta_for_shape(peak_shape, 0.0))

    try:
        popt, fit_info = robust_multi_peak_fit_lmfit(
            raman_shift, intensity, initial_params, num_peaks, max_iterations=3,
            peak_shape=peak_shape,
        )

        pk: Dict[str, float] = {}
        for j in range(num_peaks):
            if j * 4 + 3 < len(popt):
                c_slot = float(popt[j * 4 + 2])
                d_slot = float(popt[j * 4 + 3])
                pk[f"peak{j + 1}_pos"] = float(popt[j * 4 + 1])
                pk[f"peak{j + 1}_amp"] = float(popt[j * 4])
                pk[f"peak{j + 1}_fwhm"] = compute_fwhm(peak_shape, c_slot, d_slot)
                pk[f"peak{j + 1}_eta"] = eta_for_shape(peak_shape, d_slot)

        redchi = float(
            fit_info.get("redchi",
                         fit_info.get("stats", {}).get("redchi", 999.0))
        )
        r_sq = float(fit_info.get("r_squared", 0.0))
        quality = (redchi + max(0.0, 1.0 - r_sq) * 10) / 2 if r_sq > 0 else redchi

        result: Dict[str, Any] = {"x": x, "y": y, **pk,
                                  "fit_redchi": redchi, "r_squared": r_sq}
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j + 1, num_peaks):
                    j_a = pk.get(f"peak{j + 1}_amp", 0.0)
                    k_a = pk.get(f"peak{k + 1}_amp", 0.0)
                    result[f"ratio_p{j + 1}_p{k + 1}"] = j_a / k_a if k_a != 0 else float("nan")

        result["_popt"] = popt.tolist()
        result["_quality"] = quality
        return result

    except Exception:
        return _empty(eta_for_shape(peak_shape, 0.0))


# ---------------------------------------------------------------------------
# Helper: single-spectrum processor (top-level for multiprocessing picklability)
# ---------------------------------------------------------------------------

def _process_single_spectrum(args: Tuple) -> Dict[str, Any]:
    """Process one (x, y) spectrum.

    Args tuple order (keep in sync with the caller):
        (x, y, raman_shift, intensity, peak_params, num_peaks,
         background_params, excluded_regions, use_lmfit,
         crop_params, use_rigid_constraints, rigid_constraints,
         peak_shape)

    Preserves the legacy "sort peaks by position" behavior so the resulting
    heatmaps stay consistent across the map.
    """
    (
        x, y, raman_shift, intensity, peak_params, num_peaks,
        background_params, excluded_regions, use_lmfit,
        crop_params, use_rigid_constraints, rigid_constraints,
        peak_shape,
    ) = args

    default_eta = eta_for_shape(peak_shape, 0.0)

    def empty_result() -> Dict[str, Any]:
        peak_info: Dict[str, float] = {}
        for j in range(num_peaks):
            peak_info[f"peak{j + 1}_pos"] = 0.0
            peak_info[f"peak{j + 1}_amp"] = 0.0
            peak_info[f"peak{j + 1}_fwhm"] = 0.0
            peak_info[f"peak{j + 1}_eta"] = default_eta
        result: Dict[str, Any] = {"x": x, "y": y, **peak_info, "r_squared": 0.0}
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j + 1, num_peaks):
                    result[f"ratio_p{j + 1}_p{k + 1}"] = 0.0
        return result

    try:
        # 1. Cosmic ray removal (if enabled — the flag is piggybacked in background_params)
        if background_params is None or background_params.get("cosmic_ray_removal", True):
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

        # 2. Background subtraction (if requested)
        if background_params and background_params.get("method") not in (None, "None", "none"):
            bg_method = background_params.get("method")
            bg_params = {k: v for k, v in background_params.items() if k not in ("method", "cosmic_ray_removal")}
            _, intensity = subtract_background(
                raman_shift, intensity, bg_method,
                exclude_regions=excluded_regions, **bg_params,
            )

        # 3. Cropping (AFTER background)
        if crop_params:
            min_shift, max_shift = crop_params
            mask = (raman_shift >= min_shift) & (raman_shift <= max_shift)
            raman_shift = raman_shift[mask]
            intensity = intensity[mask]
            if len(raman_shift) < 10:
                return empty_result()

        # 4. Fit
        if use_lmfit and LMFIT_AVAILABLE:
            popt, fit_info = robust_multi_peak_fit_lmfit(
                raman_shift, intensity, peak_params, num_peaks,
                max_iterations=5,
                use_rigid_constraints=use_rigid_constraints,
                rigid_constraints=rigid_constraints,
                peak_shape=peak_shape,
            )
        else:
            popt, fit_info = fit_multi_peaks(
                raman_shift, intensity, peak_params, num_peaks,
                use_rigid_constraints=use_rigid_constraints,
                rigid_constraints=rigid_constraints,
                peak_shape=peak_shape,
            )

        has_peak_data = (
            fit_info is not None
            and "peaks" in fit_info
            and len(fit_info["peaks"]) > 0
        )
        fit_success = fit_info.get("success", True) if fit_info else (popt is not None)

        if popt is None or (not fit_success and not has_peak_data):
            return empty_result()

        # 5. Extract peaks, sort by position
        peak_data_list: List[Dict[str, float]] = []
        for j in range(num_peaks):
            if fit_info and "peaks" in fit_info and j < len(fit_info["peaks"]):
                pd_entry = fit_info["peaks"][j]
                amplitude = float(pd_entry["amplitude"])
                position = float(pd_entry["position"])
                fwhm = float(pd_entry["fwhm"])
                eta_val = float(pd_entry.get("eta", default_eta))
                # Keep the raw 3rd/4th slot values from popt so we can reconstruct
                # the original popt after sorting without losing shape-specific meaning.
                c_slot = float(popt[j * 4 + 2]) if (popt is not None and j * 4 + 2 < len(popt)) else 0.0
                d_slot = float(popt[j * 4 + 3]) if (popt is not None and j * 4 + 3 < len(popt)) else 0.0
            else:
                amplitude = float(popt[j * 4])
                position = float(popt[j * 4 + 1])
                c_slot = float(popt[j * 4 + 2])
                d_slot = float(popt[j * 4 + 3])
                fwhm = compute_fwhm(peak_shape, c_slot, d_slot)
                eta_val = eta_for_shape(peak_shape, d_slot)
            peak_data_list.append({
                "amplitude": amplitude,
                "position": position,
                "fwhm": fwhm,
                "eta": eta_val,
                "_c": c_slot,
                "_d": d_slot,
            })

        # Sort by position — preserves legacy behavior from app.py:4044
        peak_data_list.sort(key=lambda p: p["position"])

        peak_info: Dict[str, float] = {}
        for j, pd_entry in enumerate(peak_data_list):
            peak_info[f"peak{j + 1}_pos"] = pd_entry["position"]
            peak_info[f"peak{j + 1}_amp"] = pd_entry["amplitude"]
            peak_info[f"peak{j + 1}_fwhm"] = pd_entry["fwhm"]
            peak_info[f"peak{j + 1}_eta"] = pd_entry["eta"]

        result: Dict[str, Any] = {"x": x, "y": y, **peak_info}

        # Build sorted popt matching the sorted peak order — preserve the original
        # 3rd/4th slots so the saved popt can be replayed exactly.
        if popt is not None:
            sorted_popt = []
            for pd_entry in peak_data_list:
                sorted_popt.extend([
                    pd_entry["amplitude"], pd_entry["position"],
                    pd_entry["_c"], pd_entry["_d"],
                ])
            sorted_popt.append(float(popt[-1]) if len(popt) > num_peaks * 4 else 0.0)
            result["popt_json"] = ",".join(str(v) for v in sorted_popt)

        if fit_info and "r_squared" in fit_info:
            result["r_squared"] = float(fit_info["r_squared"])
        else:
            result["r_squared"] = 0.0

        # 6. Ratios between every unique pair
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j + 1, num_peaks):
                    j_amp = peak_info[f"peak{j + 1}_amp"]
                    k_amp = peak_info[f"peak{k + 1}_amp"]
                    if k_amp != 0:
                        result[f"ratio_p{j + 1}_p{k + 1}"] = j_amp / k_amp
                    else:
                        result[f"ratio_p{j + 1}_p{k + 1}"] = float("nan")

        return result

    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Fit failure at (%s, %s): %s", x, y, exc)
        return empty_result()


# ---------------------------------------------------------------------------
# Public API: curve_fit / lmfit unified map analyzer
# ---------------------------------------------------------------------------

def analyze_multi_peak_map(
    data: pd.DataFrame,
    peak_params: np.ndarray,
    num_peaks: int,
    _progress_callback: Optional[Callable[[float], None]] = None,
    background_params: Optional[dict] = None,
    excluded_regions: Optional[list] = None,
    use_parallel: bool = True,
    use_lmfit: bool = False,
    crop_params: Optional[Tuple[float, float]] = None,
    use_rigid_constraints: bool = False,
    rigid_constraints: Optional[dict] = None,
    peak_shape: str = "lorentzian",
) -> Dict[str, pd.DataFrame]:
    """Analyze a whole Raman map by fitting ``num_peaks`` Lorentzians at each point.

    All points use the same initial parameters (no neighbor propagation).
    When ``use_parallel=True``, uses a multiprocessing Pool on all CPU cores.
    """
    import os
    import multiprocessing as mp

    # Prepare tasks — each point gets the SAME peak_params
    total_points = len(data.groupby(["x", "y"]))
    tasks: List[Tuple] = []
    for (x, y), group in data.groupby(["x", "y"]):
        point_data = group.sort_values("Raman_shift")
        raman_shift = point_data["Raman_shift"].values
        intensity = point_data["Intensity"].values
        tasks.append((
            x, y, raman_shift, intensity, peak_params, num_peaks,
            background_params, excluded_regions, use_lmfit,
            crop_params, use_rigid_constraints, rigid_constraints,
            peak_shape,
        ))

    results_list: List[Dict[str, Any]] = []

    if use_parallel and total_points > 10:
        n_workers = os.cpu_count() or 4
        logger.info("Processing %d spectra in parallel (workers=%d)", total_points, n_workers)
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(_process_single_spectrum, tasks)):
                results_list.append(result)
                if _progress_callback:
                    _progress_callback((i + 1) / total_points)
    else:
        logger.info("Processing %d spectra sequentially", total_points)
        for i, task in enumerate(tasks):
            result = _process_single_spectrum(task)
            results_list.append(result)
            if _progress_callback and i % max(1, total_points // 20) == 0:
                _progress_callback(i / total_points)

    if _progress_callback:
        _progress_callback(1.0)

    # Build pivot tables
    results_df = pd.DataFrame(results_list)
    pivot_tables: Dict[str, pd.DataFrame] = {}
    for col in results_df.columns:
        if col in ("x", "y"):
            continue
        pivot_tables[col] = results_df.pivot(index="y", columns="x", values=col)

    return pivot_tables


# ---------------------------------------------------------------------------
# Public API: lmfit-only variant with PeakTracker propagation
# ---------------------------------------------------------------------------

def analyze_multi_peak_map_lmfit(
    data: pd.DataFrame,
    peak_params: np.ndarray,
    num_peaks: int,
    _progress_callback: Optional[Callable[[float], None]] = None,
    use_reference_point: bool = True,
    background_params: Optional[dict] = None,
    excluded_regions: Optional[list] = None,
    peak_sensitivity: float = 0.05,
    crop_params: Optional[Tuple[float, float]] = None,
    peak_shape: str = "lorentzian",
) -> Dict[str, pd.DataFrame]:
    """lmfit map analysis with wave-front parallelism and neighbor propagation.

    Processes in BFS waves from the center outward. Within each wave,
    points are independent → parallel. Each point gets initial params
    from its best-quality neighbor in earlier waves.
    """
    import os
    import multiprocessing as mp

    results_list: List[Dict[str, Any]] = []
    total_points = len(data.groupby(["x", "y"]))
    n_workers = os.cpu_count() or 4

    # Create lmfit model once
    model, default_params = create_lmfit_model(num_peaks, peak_shape=peak_shape)

    # Pad / trim initial params
    expected_params = num_peaks * 4 + 1
    peak_params = np.asarray(peak_params, dtype=float)
    if len(peak_params) < expected_params:
        peak_params = np.pad(peak_params, (0, expected_params - len(peak_params)),
                             "constant", constant_values=(0,))
    elif len(peak_params) > expected_params:
        peak_params = peak_params[:expected_params]

    initial_lmfit_params = convert_popt_to_lmfit_params(peak_params, num_peaks, peak_shape=peak_shape)

    # Build BFS waves from center for wave-front parallel processing
    _RND = 6
    all_coords = [(round(float(c[0]), _RND), round(float(c[1]), _RND))
                   for c in data.groupby(["x", "y"]).groups.keys()]
    coord_set = set(all_coords)

    x_vals = sorted({c[0] for c in all_coords})
    y_vals = sorted({c[1] for c in all_coords})
    x_step = x_vals[1] - x_vals[0] if len(x_vals) > 1 else 1.0
    y_step = y_vals[1] - y_vals[0] if len(y_vals) > 1 else 1.0

    mean_x = float(np.mean(x_vals))
    mean_y = float(np.mean(y_vals))
    center = min(all_coords, key=lambda c: (c[0] - mean_x) ** 2 + (c[1] - mean_y) ** 2)

    _DELTAS = [
        (x_step, 0), (-x_step, 0), (0, y_step), (0, -y_step),
        (x_step, y_step), (-x_step, y_step), (x_step, -y_step), (-x_step, -y_step),
    ]

    waves: List[List[Tuple[float, float]]] = []
    visited: set = set()
    cur = [center]
    visited.add(center)
    while cur:
        waves.append(cur)
        nxt: List[Tuple[float, float]] = []
        for (cx, cy) in cur:
            for dx, dy in _DELTAS:
                nb = (round(cx + dx, _RND), round(cy + dy, _RND))
                if nb in coord_set and nb not in visited:
                    visited.add(nb)
                    nxt.append(nb)
        cur = nxt

    logger.info("Wave-front lmfit: %d waves, %d points, %d workers",
                len(waves), total_points, n_workers)

    # Cache spectrum data per coordinate
    spectrum_cache: Dict[Tuple[float, float], Tuple[np.ndarray, np.ndarray]] = {}
    for (x, y), group in data.groupby(["x", "y"]):
        key = (round(float(x), _RND), round(float(y), _RND))
        sg = group.sort_values("Raman_shift")
        spectrum_cache[key] = (sg["Raman_shift"].values, sg["Intensity"].values)

    # Store fitted popt per point for neighbor propagation
    fitted: Dict[Tuple[float, float], Tuple[np.ndarray, float]] = {}
    completed = 0

    def _best_neighbor(bx: float, by: float) -> np.ndarray:
        best, best_q = peak_params, float("inf")
        for dx, dy in _DELTAS:
            nb = (round(bx + dx, _RND), round(by + dy, _RND))
            if nb in fitted:
                p, q = fitted[nb]
                if q < best_q:
                    best, best_q = p, q
        return best.copy()

    # Process waves — each wave in parallel, propagation between waves
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
        for wave_coords in waves:
            tasks = []
            for (wx, wy) in wave_coords:
                rs, intens = spectrum_cache[(wx, wy)]
                init = _best_neighbor(wx, wy)
                tasks.append((
                    wx, wy, rs, intens, init, num_peaks,
                    background_params, excluded_regions, crop_params,
                    peak_shape,
                ))

            if len(tasks) > 1 and n_workers > 1:
                wave_results = list(pool.map(_fit_lmfit_worker, tasks))
            else:
                wave_results = [_fit_lmfit_worker(t) for t in tasks]

            for result in wave_results:
                rx, ry = result["x"], result["y"]
                rk = (round(float(rx), _RND), round(float(ry), _RND))
                popt_list = result.pop("_popt", None)
                quality = result.pop("_quality", 999.0)
                if popt_list is not None:
                    fitted[rk] = (np.array(popt_list), quality)
                    # Store full popt in results so it can be retrieved for display
                    result["popt_json"] = ",".join(str(v) for v in popt_list)
                results_list.append(result)
                completed += 1

            if _progress_callback:
                _progress_callback(completed / total_points)

    if _progress_callback:
        _progress_callback(1.0)

    results_df = pd.DataFrame(results_list)
    pivot_tables: Dict[str, pd.DataFrame] = {}
    for col in results_df.columns:
        if col in ("x", "y"):
            continue
        pivot_tables[col] = results_df.pivot(index="y", columns="x", values=col)

    return pivot_tables
