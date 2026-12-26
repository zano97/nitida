"""
The table every method works on: a row per pixel, a column per feature.

A feature is the intensity at one Raman shift, a number made of a band of the spectrum,
or a parameter of the fitted peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import trapezoid

from core.multivariate import MvaError


@dataclass
class FeatureMatrix:
    """Row ``i`` of ``X`` is the pixel ``pixels[i]`` of ``session.spectra``."""

    X: np.ndarray                   # shared with other matrices and jobs: never changed in place
    pixels: np.ndarray
    feature_kind: str               # "shift", "band" or "param"
    names: List[str]                # what a column is called on the screen
    feature_axis: np.ndarray        # the Raman shift of every column; its name for "param"
    left_out: Dict[int, str]        # pixel -> why it has no row
    notes: List[str] = field(default_factory=list)
    request: Any = None             # what was asked for
    made_of: Sequence[Any] = ()     # the same in words, for the workbook: (title, rows of (what, value)), ...

    @property
    def of_map(self) -> bool:
        """The numbers of the map, not the spectra."""
        return self.feature_kind == "param"

    @property
    def n_rows(self) -> int:
        return self.X.shape[0]

    @property
    def n_cols(self) -> int:
        return self.X.shape[1]


def check_names(names: Sequence[str]) -> None:
    """Two rows of a chart with one name would be drawn on top of each other."""
    for name in names:
        if names.count(name) > 1:
            raise MvaError(f"Two features are called '{name}'. Give them different names.")


# ---------------------------------------------------------------------------
# Spectra at other points
# ---------------------------------------------------------------------------

def resample(shift: np.ndarray, spectra: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Every spectrum at ``points``, on the straight lines between the measured ones."""
    right = np.clip(np.searchsorted(shift, points), 1, len(shift) - 1)
    left = right - 1
    part = (points - shift[left]) / (shift[right] - shift[left])
    return spectra[:, left] * (1.0 - part) + spectra[:, right] * part


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------

class Band(NamedTuple):
    low: float
    high: float
    name: Optional[str] = None
    closed: bool = True             # the point at ``high`` belongs to it

    @property
    def label(self) -> str:
        return self.name or f"{self.low:g}–{self.high:g}"


def equal_bands(start: float, stop: float, size: float) -> Iterator[Band]:
    """Bands side by side. No point is in two of them; what is left at the end is not a band."""
    count = np.floor((stop - start) / size + 1e-9) if size > 0 else 0
    if count < 1:
        raise MvaError("The bands must stop after they start, and their size must fit in between.")
    low = start
    for number in range(1, int(count) + 1):
        high = start + number * size
        last = abs(high - stop) <= 1e-6 * size
        yield Band(low, stop if last else high, closed=last)
        low = high


def chosen_bands(bands: Iterable[Band]) -> List[Band]:
    """In the order of the axis, whatever the order in which they were drawn."""
    upright = [band._replace(low=min(band.low, band.high), high=max(band.low, band.high)) for band in bands]
    return sorted(upright, key=lambda band: band.low + band.high)


def _area(shift: np.ndarray, spectra: np.ndarray, band: Band) -> np.ndarray:
    """From limit to limit, not from the first to the last point: two halves make the whole."""
    low, high = max(band.low, shift[0]), min(band.high, shift[-1])
    points = np.concatenate([[low], shift[(shift > low) & (shift < high)], [high]])
    return trapezoid(resample(shift, spectra, points), points, axis=1)


_OF_POINTS = {"mean": np.mean, "median": np.median, "sum": np.sum, "max": np.max}


def band_table(shift: np.ndarray, spectra: np.ndarray, bands: Iterable[Band],
               aggregator: str) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """``(a column per band, their names, their centres)``."""
    columns, names, centres = [], [], []
    for band in bands:
        inside = (shift >= band.low) & (shift <= band.high if band.closed else shift < band.high)
        if not inside.any():
            raise MvaError(
                f"The band {band.low:g}–{band.high:g} cm⁻¹ has no data points: the spectra go from "
                f"{shift[0]:g} to {shift[-1]:g} cm⁻¹ with a point every {np.median(np.diff(shift)):.3g} cm⁻¹.")
        if aggregator == "integral":
            columns.append(_area(shift, spectra, band))
        else:
            columns.append(_OF_POINTS[aggregator](spectra[:, inside], axis=1))
        names.append(band.label)
        centres.append(0.5 * (band.low + band.high))
    check_names(names)
    return np.column_stack(columns), names, np.array(centres)
