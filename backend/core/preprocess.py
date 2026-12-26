"""
Raw spectrum -> the spectrum that gets fitted: cosmic rays, background, crop.

The order matters (rays are judged on the raw data; the background needs the full
range, before the crop) and so does having ONE copy of it: the Fit page, the map,
a refit of a pixel and every plot must work on the very same numbers.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

import numpy as np

from core.background import subtract_background
from core.peak_detection import remove_cosmic_rays

logger = logging.getLogger(__name__)


class Preprocessing(NamedTuple):
    cosmic_rays: bool = True
    background: Optional[Dict[str, Any]] = None       # {"method": ..., parameters} or None
    excluded_regions: Tuple[Tuple[float, float], ...] = ()
    crop: Optional[Tuple[float, float]] = None

    @classmethod
    def from_session(cls, session) -> "Preprocessing":
        crop = None
        if session.crop_min is not None and session.crop_max is not None:
            crop = (float(session.crop_min), float(session.crop_max))
        return cls(
            cosmic_rays=bool(getattr(session, "cosmic_ray_removal", True)),
            background=_active(session.background_params) if session.background_subtracted else None,
            excluded_regions=tuple((float(a), float(b)) for a, b in session.excluded_regions or ()),
            crop=crop,
        )

    @classmethod
    def from_description(cls, record: Dict[str, Any]) -> "Preprocessing":
        """Back from the record kept with a result (see ``describe``)."""
        return cls(
            cosmic_rays=record["cosmic_ray_removal"], background=record["background"],
            excluded_regions=tuple((a, b) for a, b in record["excluded_regions"]),
            crop=tuple(record["crop"]) if record["crop"] else None,
        )

    @property
    def method(self) -> Optional[str]:
        return self.background["method"] if self.background else None

    def describe(self) -> Dict[str, Any]:
        """Plain JSON, for the record kept next to the fit results."""
        return {
            "cosmic_ray_removal": self.cosmic_rays,
            "background": dict(self.background) if self.background else None,
            "excluded_regions": [list(r) for r in self.excluded_regions] if self.background else [],
            "crop": list(self.crop) if self.crop else None,
        }


# Parameters each background method actually reads; the others are UI leftovers.
_USED = {
    "polynomial": ("degree",),
    "arPLS": ("lambda_val", "ratio", "iterations"),
    "rolling_ball": ("window_size", "iterations"),
    "rubberband": ("num_points",),
    "SNIP": ("iterations", "smoothing", "window_size"),
}


def _active(params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    params = dict(params or {})
    method = params.get("method", "polynomial")
    method = getattr(method, "value", method)
    if method in (None, "None", "none"):
        return None
    kept = {k: params[k] for k in (*_USED.get(method, ()), "non_negative") if k in params}
    return {"method": method, **kept}


def background_settings(params: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The active part of a background-parameters dict (None = no subtraction)."""
    return _active(params)


def _subtract(shift, intensity, prep: Preprocessing) -> Tuple[np.ndarray, np.ndarray]:
    """``(background, intensity without it)``."""
    params = {k: v for k, v in prep.background.items() if k != "method"}
    background, rest = subtract_background(
        shift, intensity, method=prep.method,
        exclude_regions=list(prep.excluded_regions) or None, **params,
    )
    # What is left of a constant or straight spectrum are rounding errors, the more of them the stiffer the background
    # and different ones on every computer: peaks would be fitted to them.
    highest = np.abs(intensity).max(axis=-1, keepdims=True)
    flat = (np.ptp(intensity, axis=-1, keepdims=True) == 0) | (np.abs(rest).max(axis=-1, keepdims=True) <= 1e-6 * highest)
    return background, np.where(flat, 0.0, rest)


def crop_mask(shift: np.ndarray, prep: Preprocessing) -> np.ndarray:
    if prep.crop is None:
        return np.ones(len(shift), dtype=bool)
    return (shift >= prep.crop[0]) & (shift <= prep.crop[1])


class Processed(NamedTuple):
    shift: np.ndarray
    intensity: np.ndarray               # what is fitted
    background: Optional[np.ndarray]    # what was subtracted, on the same points


def process(shift: np.ndarray, intensity: np.ndarray, prep: Preprocessing) -> Processed:
    """One spectrum. A failing background raises: the caller must say so."""
    shift = np.asarray(shift, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    background = None
    if prep.cosmic_rays:
        shift, intensity = remove_cosmic_rays(shift, intensity)
    if prep.background:
        background, intensity = _subtract(shift, intensity, prep)
    mask = crop_mask(shift, prep)
    return Processed(shift[mask], intensity[mask], None if background is None else background[mask])


def process_many(shift: np.ndarray, spectra: np.ndarray, prep: Preprocessing,
                 cancelled: Optional[Callable[[], bool]] = None,
                 ) -> Tuple[np.ndarray, np.ndarray, Dict[int, str]]:
    """Many spectra on one axis, each with exactly the result ``process`` gives.

    Returns ``(shift, processed (B, X'), {row: why it failed})``; a failed row is
    all NaN, so it can never be mistaken for a fitted one.
    """
    shift = np.asarray(shift, dtype=float)
    work = np.array(spectra, dtype=float)
    failed: Dict[int, str] = {}
    for row in np.flatnonzero(~np.isfinite(work).all(axis=1)):
        failed[int(row)] = "the spectrum contains missing values"
    if prep.cosmic_rays:
        for row in range(len(work)):
            if row not in failed:
                work[row] = remove_cosmic_rays(shift, work[row])[1]
            if cancelled is not None and row % 64 == 0 and cancelled():
                break
    if prep.background:
        ok = np.array([row for row in range(len(work)) if row not in failed], dtype=int)
        if prep.method == "SNIP" and len(ok):
            work[ok] = _subtract(shift, work[ok], prep)[1]
        else:
            for row in ok:
                if cancelled is not None and row % 64 == 0 and cancelled():
                    break
                try:
                    work[row] = _subtract(shift, work[row], prep)[1]
                except Exception as exc:  # noqa: BLE001 - one bad pixel must not stop the map
                    logger.warning("background subtraction failed for spectrum %d: %s", row, exc)
                    failed[int(row)] = f"background subtraction failed: {exc}"
    mask = crop_mask(shift, prep)
    work = work[:, mask]
    if failed:
        work[list(failed)] = np.nan
    return shift[mask], work, failed
