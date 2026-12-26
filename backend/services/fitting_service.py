"""
The fit as the application sees it: which spectrum, prepared how, fitted with what.

The Fit page, the map, a refit of one pixel, the plots, the assistant and the
exports all go through here, so they always talk about the same numbers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.fitting import (
    FitError, FitSpec, SpectrumFit, _single_peak, fit_spectrum, make_spec, multi_peak, summary,
)
from core.preprocess import Preprocessing, Processed, process


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

def pixel_at(session, x: Optional[float] = None, y: Optional[float] = None) -> int:
    """The pixel at a position, or the working one (picked sample, else the centre)."""
    if session.data is None:
        raise FitError("No data loaded")
    pixel = session.working_pixel() if x is None or y is None else session.spectra.nearest(x, y)
    if pixel is None:
        raise FitError("No spectrum data available")
    return pixel


def processed_spectrum(session, pixel: Optional[int] = None,
                       prep: Optional[Preprocessing] = None) -> Processed:
    """What gets fitted at a pixel. By default the working pixel, prepared with the
    settings applied now."""
    if pixel is None:
        pixel = pixel_at(session)
    if prep is None:
        prep = Preprocessing.from_session(session)
    shift, intensity = session.spectra.spectrum(pixel)
    try:
        out = process(shift, intensity, prep)
    except Exception as exc:
        raise FitError(f"The background could not be subtracted: {exc}") from exc
    if not len(out.shift):
        raise FitError("The crop leaves no data points. Widen it on the Crop page.")
    return out


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

def spec_from_request(body) -> FitSpec:
    """``body`` is any ``models.schemas.PeakModel``."""
    return make_spec(
        num_peaks=body.num_peaks, method=body.method.value, peak_shape=body.peak_shape.value,
        peaks=body.peaks, initial_params=body.initial_params,
        use_rigid_constraints=body.use_rigid_constraints,
        rigid_constraints=body.rigid_constraints, max_shift=body.max_shift,
    )


def spec_from_record(record: Optional[Dict[str, Any]]) -> Optional[FitSpec]:
    """The request behind a stored fit (``fit_info``) or map (``map_info``)."""
    spec = (record or {}).get("spec")
    if not spec:
        return None
    # Peaks that were detected are repeated from where they were found.
    found = spec["peaks"] or record.get("start") or []
    peaks = [dict(peak, assignment=label) for peak, label in
             zip(found, list(spec["labels"]) + [None] * len(found))]
    return make_spec(
        num_peaks=spec["num_peaks"], method=spec["method"], peak_shape=spec["peak_shape"],
        peaks=peaks or None, use_rigid_constraints=spec["use_rigid_constraints"],
        rigid_constraints=spec["rigid_constraints"], max_shift=spec["max_shift"],
    )


# ---------------------------------------------------------------------------
# The single-spectrum fit of the session
# ---------------------------------------------------------------------------

def fit_conditions(session, pixel: int, prep: Preprocessing) -> Dict[str, Any]:
    """What a fit depends on besides the peaks. Compared to tell a stale fit."""
    return {"sample": list(session.spectra.coords(pixel)), "preprocessing": prep.describe()}


def fit_working_spectrum(session, spec: FitSpec) -> None:
    """Fit the working spectrum and store the result in the session."""
    data, pixel, prep = session.data, pixel_at(session), Preprocessing.from_session(session)
    picked, conditions = bool(session.custom_sample_coords), fit_conditions(session, pixel, prep)
    spectrum = processed_spectrum(session, pixel, prep)
    fit = fit_spectrum(spectrum.shift, spectrum.intensity, spec)
    if session.data is not data:
        raise FitError("Another dataset was loaded while the fit was running.")
    store_fit(session, fit, spectrum, conditions, picked)


def store_fit(session, fit: SpectrumFit, spectrum: Processed, conditions: Dict[str, Any],
              picked: bool, rows: Sequence[str] = (), of_map: bool = False) -> None:
    """``of_map``: a map began with it, and the next one replaces it. ``rows``: those of the peak table, for a page
    that did not ask for this fit itself."""
    info = {
        **summary(fit),
        "conditions": conditions,
        # Captured now: every selector of the page can change without a new fit.
        "fit_context": {
            "method": fit.spec.method,
            "peak_shape": fit.spec.shape,
            "sample_coords": conditions["sample"],
            "sample_is_default": not picked,
            "data_mode": session.data_mode,
            "fitted_at": now_utc(),
            "rows": list(rows),
            "of_map": of_map,
        },
    }
    with session.lock:                                  # they belong together, also when saved
        session.fit_params = fit.popt
        session.fit_spectrum = spectrum
        session.num_peaks = fit.spec.num_peaks
        session.fit_method = fit.spec.method
        session.peak_shape = fit.spec.shape
        session.fit_info = info


def fit_is_stale(session) -> bool:
    """The sample, background, crop or cosmic-ray setting changed after the fit."""
    if session.fit_params is None or session.data is None:
        return False
    current = fit_conditions(session, pixel_at(session), Preprocessing.from_session(session))
    return current != (session.fit_info or {}).get("conditions")


def curves(shift: np.ndarray, shape: str, popt) -> Tuple[np.ndarray, List[np.ndarray]]:
    """``(sum of the peaks and the baseline, each peak alone)``."""
    popt = np.asarray(popt, dtype=float)
    peaks = [_single_peak(shift, shape, *popt[4 * i:4 * i + 4]) for i in range((len(popt) - 1) // 4)]
    return multi_peak(shift, shape, *popt), peaks


def fit_result(session) -> Dict[str, Any]:
    """The stored fit with its curves, on the spectrum it was run on."""
    info, popt, spectrum = session.fit_info, session.fit_params, session.fit_spectrum
    fitted, peaks = curves(spectrum.shift, session.fitted_shape, popt)
    share = popt[-1] / len(peaks)
    return {
        "success": True,
        "popt": popt.tolist(),
        "num_peaks": len(peaks),
        "r_squared": info["r_squared"],
        "redchi": info["redchi"],
        "peaks": info["peaks"],
        "stats": info["stats"],
        "raman_shift": spectrum.shift.tolist(),
        "intensity": spectrum.intensity.tolist(),
        "fitted": fitted.tolist(),
        "components": [(peak + share).tolist() for peak in peaks],
        "residuals": (spectrum.intensity - fitted).tolist(),
        "message": info["message"],
        "warnings": info["warnings"],
        "spec": info["spec"],
        "start": info["start"],
        "start_source": info["start_source"],
        "stale": fit_is_stale(session),
        "fit_context": info["fit_context"],
    }
