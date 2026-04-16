"""Session-level helpers for the multivariate tab.

Keeps heavy operations (spectrum preprocessing, shift-grid interpolation,
signature computation) out of `session.py` so the session module stays small
and import-cycle-free.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from core.background import subtract_background
from core.peak_detection import remove_cosmic_rays
from core.multivariate.feature_builder import MvaSpectraView, common_shift_grid


def _hash(obj: Any) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def compute_preprocess_signature(session) -> str:
    payload = {
        "data_fingerprint": session._data_fingerprint(),
        "bg_subtracted": session.background_subtracted,
        "bg_params": session.background_params,
        "excluded_regions": list(session.excluded_regions),
        "cosmic_ray_removal": session.cosmic_ray_removal,
        "crop_min": session.crop_min,
        "crop_max": session.crop_max,
        "common_shifts_hint": session.mva_common_shifts_hint,
    }
    return _hash(payload)


def _extract_spectra(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
    """Return (intensities [n, m], shifts [m], xy [n, 2] or None, grid_is_uniform).

    Supports the two DataFrame layouts the rest of the app produces:

    1. **Long format** (map / collection): columns include `x, y, Raman_shift,
       Intensity`. We pivot into a dense (n_spectra, n_shifts) matrix. If every
       spectrum shares the same shift axis (the common case — single
       instrument, single scan parameters) we say `grid_is_uniform=True` so
       downstream code can skip interpolation.

    2. **Wide format** (legacy): columns = wavenumbers, optionally preceded by
       `x, y`. We detect this by checking whether at least half the column
       names parse as floats.
    """
    cols = list(df.columns)

    # --- Long format: (x, y, Raman_shift, Intensity) ---------------------
    if "Raman_shift" in cols and "Intensity" in cols:
        has_xy = "x" in cols and "y" in cols
        if has_xy:
            groups = df.groupby(["x", "y"], sort=False)
        else:
            # Collection without xy coords — each "spectrum" is indexed by
            # a dummy group id (row order of first-occurrence).
            df = df.copy()
            df["__spec_id__"] = (df["Raman_shift"].diff() < 0).cumsum()
            groups = df.groupby("__spec_id__", sort=False)

        # Pull the first group's shift axis as reference; if every group
        # shares it, we skip interpolation downstream.
        ref_shifts: Optional[np.ndarray] = None
        grid_is_uniform = True
        rows_int: list[np.ndarray] = []
        rows_xy: list[Tuple[float, float]] = []
        # Build a union-of-shifts fallback in case grids differ.
        all_shifts: Optional[np.ndarray] = None

        for key, g in groups:
            s = g["Raman_shift"].to_numpy(dtype=np.float32)
            y = g["Intensity"].to_numpy(dtype=np.float32)
            # Sort by shift to guarantee monotonic axis
            order = np.argsort(s)
            s = s[order]
            y = y[order]
            if ref_shifts is None:
                ref_shifts = s
                all_shifts = s.copy()
            else:
                if s.shape != ref_shifts.shape or not np.allclose(s, ref_shifts, atol=1e-3):
                    grid_is_uniform = False
                    all_shifts = np.union1d(all_shifts, s).astype(np.float32)
            rows_int.append(y)
            if has_xy:
                if isinstance(key, tuple):
                    rows_xy.append((float(key[0]), float(key[1])))
                else:
                    x0, y0 = g[["x", "y"]].iloc[0]
                    rows_xy.append((float(x0), float(y0)))

        if grid_is_uniform:
            intensities = np.stack(rows_int, axis=0).astype(np.float32)
            shifts = ref_shifts.astype(np.float32)
        else:
            # Ragged grids — return per-spectrum length info packed into an
            # object array; the caller must interpolate.
            shifts = all_shifts.astype(np.float32)
            # Pre-fill with NaNs for missing shifts so downstream
            # interpolation can impute.
            intensities = np.full((len(rows_int), len(shifts)), np.nan, dtype=np.float32)
            idx_map = {float(s): i for i, s in enumerate(shifts)}
            for i, (yarr, sarr) in enumerate(zip(rows_int, (g["Raman_shift"].to_numpy(dtype=np.float32) for _, g in groups))):
                for sj, yj in zip(sarr, yarr):
                    j = idx_map.get(float(sj))
                    if j is not None:
                        intensities[i, j] = yj

        xy_arr: Optional[np.ndarray]
        xy_arr = np.asarray(rows_xy, dtype=np.float32) if has_xy else None
        return intensities, shifts, xy_arr, grid_is_uniform

    # --- Wide format fallback (legacy) -----------------------------------
    xy_cols: list = []
    if "x" in cols and "y" in cols:
        xy_cols = ["x", "y"]
    shift_cols = [c for c in cols if c not in xy_cols]
    shifts = np.array([float(c) for c in shift_cols], dtype=np.float32)
    intensities = df[shift_cols].to_numpy(dtype=np.float32)
    xy_arr = df[xy_cols].to_numpy(dtype=np.float32) if xy_cols else None
    return intensities, shifts, xy_arr, True


def _apply_cosmic_ray_removal(shifts: np.ndarray, I: np.ndarray) -> np.ndarray:
    """Apply the same cosmic-ray removal used by the rest of the pipeline.

    `remove_cosmic_rays(shift, intensity)` returns (shift_unchanged, cleaned).
    """
    out = np.empty_like(I)
    for i in range(I.shape[0]):
        try:
            _, cleaned = remove_cosmic_rays(shifts, I[i])
            out[i] = cleaned
        except Exception:
            out[i] = I[i]
    return out


def _apply_background(
    I: np.ndarray,
    shifts: np.ndarray,
    params: Dict[str, Any],
    excluded_regions: list,
) -> np.ndarray:
    out = np.empty_like(I)
    method = (params or {}).get("method", "polynomial")
    # subtract_background signature: (shift, intensity, method=..., exclude_regions=..., **params)
    # Returns (background, subtracted) — we want the subtracted spectrum.
    flat_params = {k: v for k, v in (params or {}).items() if k != "method"}
    for i in range(I.shape[0]):
        try:
            _bg, subtracted = subtract_background(
                shifts,
                I[i],
                method=method,
                exclude_regions=excluded_regions,
                **flat_params,
            )
            out[i] = subtracted
        except Exception:
            out[i] = I[i]
    return out


def _apply_crop(I: np.ndarray, shifts: np.ndarray, lo: Optional[float], hi: Optional[float]):
    if lo is None and hi is None:
        return I, shifts
    mask = np.ones_like(shifts, dtype=bool)
    if lo is not None:
        mask &= shifts >= float(lo)
    if hi is not None:
        mask &= shifts <= float(hi)
    return I[:, mask], shifts[mask]


def build_mva_spectra_view(session) -> MvaSpectraView:
    """Produce (or fetch from cache) the preprocessed spectra for MVA.

    The pipeline mirrors the rest of the app:
      raw  →  cosmic-ray removal  →  background subtraction  →  crop  →  interpolation
    """
    if session.data is None:
        raise ValueError("No dataset is loaded.")

    signature = compute_preprocess_signature(session)
    cached = session.mva_cache.get(signature)
    if cached is not None:
        return cached

    I, shifts, xy, grid_is_uniform = _extract_spectra(session.data)

    if session.cosmic_ray_removal:
        I = _apply_cosmic_ray_removal(shifts, I)

    if session.background_subtracted and (session.background_params or {}).get("method") != "None":
        I = _apply_background(I, shifts, session.background_params, session.excluded_regions)

    I, shifts = _apply_crop(I, shifts, session.crop_min, session.crop_max)

    # Decide whether to resample. If all spectra share the same shift axis and
    # the user hasn't requested an explicit grid, we skip interpolation: it's
    # pure waste and can introduce subtle artefacts at the edges.
    hint = session.mva_common_shifts_hint or {}
    explicit_grid = hint.get("mode") == "explicit"
    needs_interp = (not grid_is_uniform) or explicit_grid

    n = I.shape[0]
    if not needs_interp:
        common = shifts.astype(np.float32)
        out = I.astype(np.float32)
    else:
        common = common_shift_grid(
            [shifts],
            mode=hint.get("mode", "auto"),
            grid_min=hint.get("grid_min"),
            grid_max=hint.get("grid_max"),
            grid_n=hint.get("grid_n"),
        )
        out = np.empty((n, len(common)), dtype=np.float32)
        for i in range(n):
            row = I[i]
            # Skip NaNs so interp1d doesn't propagate them across the axis.
            ok = np.isfinite(row)
            if ok.sum() < 2:
                out[i] = np.nan
                continue
            f = interp1d(
                shifts[ok],
                row[ok],
                kind="linear",
                bounds_error=False,
                fill_value=np.nan,
                assume_sorted=False,
            )
            out[i] = f(common).astype(np.float32)

    view = MvaSpectraView(
        spectra=out,
        common_shifts=common.astype(np.float32),
        row_ids=np.arange(n, dtype=np.int64),
        xy=xy,
        preprocess_signature=signature,
    )

    # LRU-evict oldest entries
    if len(session.mva_cache) >= session.mva_cache_max_entries:
        # Pop an arbitrary oldest entry (dicts preserve insertion order)
        try:
            first = next(iter(session.mva_cache))
            session.mva_cache.pop(first, None)
        except StopIteration:
            pass
    session.mva_cache[signature] = view
    return view


def data_mode_of(session) -> str:
    """Mirror the 'data_mode' logic used elsewhere."""
    return getattr(session, "data_mode", "map")
