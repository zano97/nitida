"""
Pixels of a map: one definition of "which pixel is this", used everywhere.

Stage coordinates are measurements, not labels. The same column of a map can be
written as ``1.00000000000001`` in one row and ``1`` in the next, the centre as
``-2.6e-15``, and an encoder can read back 12.4999 and 12.5001. ``snap_map_axes``
settles that ONCE, when a file is loaded: afterwards every pixel of a row (or
column) carries exactly the same number, and a pixel is identified by its place
on the grid instead of by a tolerance on micrometres (which mixed up neighbours
on maps with a sub-micron step) or by rounding to whole micrometres (which
turned a regular 2.5 um grid into an irregular one, so only one pixel was fitted).
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

def _cluster(values: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """Group sorted unique ``values``: a gap above ``threshold`` starts a new line.

    Returns ``(group index of each value, centre of each group)``.
    """
    group = np.concatenate([[0], np.cumsum(np.diff(values) > threshold)])
    centres = np.bincount(group, weights=values) / np.bincount(group)
    if len(centres) > 1:
        # Drop float noise (2.5000000000000013, -2.6e-15) six digits below the step.
        step = float(np.min(np.diff(centres)))
        decimals = int(np.clip(6 - np.floor(np.log10(step)), 0, 15))
        rounded = np.round(centres, decimals) + 0.0   # + 0.0: no "-0.0" on an axis
        if len(np.unique(rounded)) == len(centres):
            centres = rounded
    return group, centres


def snap_map_axes(data: pd.DataFrame) -> pd.DataFrame:
    """Give every pixel of a row / column exactly the same coordinate.

    Float noise is never a difference: a place written in two ways is one pixel.
    Beyond that, several clustering widths are tried, up to stage jitter of 40% of a
    step, and the one that makes the most complete grid wins. A width is refused if it
    merges two different pixels, or if what comes out is not a grid: points picked by
    hand keep their coordinates.
    """
    if data is None or data.empty:
        return data
    x = data["x"].to_numpy(dtype=float)
    y = data["y"].to_numpy(dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return data
    ux, cx = np.unique(x, return_inverse=True)
    uy, cy = np.unique(y, return_inverse=True)
    pixels = np.unique(cx.ravel().astype(np.int64) * len(uy) + cy.ravel())
    px, py = pixels // len(uy), pixels % len(uy)

    def scale(values: np.ndarray) -> Tuple[float, float]:
        gaps = np.diff(values)
        if not len(gaps):
            return 0.0, 0.0
        return float(values[-1] - values[0]), float(np.median(gaps[gaps >= 0.5 * gaps.max()]))

    (span_x, step_x), (span_y, step_y) = scale(ux), scale(uy)

    def grouped(of_span: float, of_step: float):
        gx, columns = _cluster(ux, max(of_span * span_x, of_step * step_x, 1e-12))
        gy, rows = _cluster(uy, max(of_span * span_y, of_step * step_y, 1e-12))
        count = len(np.unique(gx[px].astype(np.int64) * len(rows) + gy[py]))
        return count, len(columns), len(rows), columns[gx], rows[gy]

    count, columns, rows, new_x, new_y = grouped(1e-9, 0.0)
    fill = count / (columns * rows)
    for width in ((1e-4, 0.0), (0.0, 0.1), (0.0, 0.25), (0.0, 0.4)):
        left, columns, rows, *axes = grouped(*width)
        if left == count >= 2 * max(columns, rows) and count / (columns * rows) > max(fill * (1 + 1e-9), 0.5):
            fill, (new_x, new_y) = count / (columns * rows), axes
    out = data.copy(deep=False)
    out["x"] = new_x[cx.ravel()]
    out["y"] = new_y[cy.ravel()]
    return out


# ---------------------------------------------------------------------------
# Spectra by pixel
# ---------------------------------------------------------------------------

class SpectraGroup(NamedTuple):
    """Pixels that share one Raman-shift axis."""
    shift: np.ndarray       # (X,) ascending
    pixels: np.ndarray      # (B,) pixel numbers
    intensity: np.ndarray   # (B, X)


class SpectraIndex:
    """Direct access to the spectra of a long x, y, Raman_shift, Intensity table.

    Built once per dataset (see ``SessionData.spectra``). Looking up a pixel used
    to scan the whole table several times for every plot on screen.
    """

    def __init__(self, data: pd.DataFrame):
        self.source = data
        x = data["x"].to_numpy(dtype=float)
        y = data["y"].to_numpy(dtype=float)
        shift = data["Raman_shift"].to_numpy(dtype=float)
        value = data["Intensity"].to_numpy(dtype=float)

        self.xs, ix = np.unique(x, return_inverse=True)
        self.ys, iy = np.unique(y, return_inverse=True)
        code = ix.ravel().astype(np.int64) * max(len(self.ys), 1) + iy.ravel()
        breaks = np.flatnonzero(np.diff(code)) + 1
        starts = np.concatenate([[0], breaks]) if len(code) else np.zeros(0, dtype=int)
        codes = code[starts] if len(code) else code
        if len(np.unique(codes)) != len(codes):          # pixels interleaved in the file
            order = np.argsort(code, kind="stable")
            code, shift, value = code[order], shift[order], value[order]
            starts = np.concatenate([[0], np.flatnonzero(np.diff(code)) + 1])
            codes = code[starts]
            first_row = order[starts]
            rank = np.argsort(first_row, kind="stable")  # keep the order of the file
        else:
            rank = np.arange(len(codes))
        ends = np.concatenate([starts[1:], [len(code)]]) if len(codes) else starts
        self._starts, self._ends = starts[rank], ends[rank]
        self._shift, self._value = shift, value
        codes = codes[rank]
        self.ix = (codes // max(len(self.ys), 1)).astype(int)
        self.iy = (codes % max(len(self.ys), 1)).astype(int)
        self._pixel_of = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(self.ix, self.iy))}
        self._groups: Optional[List[SpectraGroup]] = None

    def __len__(self) -> int:
        return len(self.ix)

    @property
    def is_grid(self) -> bool:
        return len(self.xs) > 1 and len(self.ys) > 1

    def coords(self, pixel: int) -> Tuple[float, float]:
        return float(self.xs[self.ix[pixel]]), float(self.ys[self.iy[pixel]])

    def nearest(self, x: float, y: float) -> Optional[int]:
        """The pixel a point falls on, or the closest one if that cell is empty."""
        if not len(self) or not (np.isfinite(x) and np.isfinite(y)):
            return None
        cell = (int(np.argmin(np.abs(self.xs - x))), int(np.argmin(np.abs(self.ys - y))))
        if cell in self._pixel_of:
            return self._pixel_of[cell]
        return int(np.argmin((self.xs[self.ix] - x) ** 2 + (self.ys[self.iy] - y) ** 2))

    def centre(self) -> Optional[int]:
        """Default sample: the middle column and row."""
        if not len(self):
            return None
        return self.nearest(float(self.xs[len(self.xs) // 2]), float(self.ys[len(self.ys) // 2]))

    def spectrum(self, pixel: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(shift, intensity)`` of one pixel, sorted by shift. Always fresh copies."""
        span = slice(self._starts[pixel], self._ends[pixel])
        return _tidy(self._shift[span], self._value[span])

    def mean_intensity(self) -> np.ndarray:
        """Of every spectrum."""
        order = np.argsort(self._starts)
        mean = np.empty(len(self))
        mean[order] = np.add.reduceat(self._value, self._starts[order])
        return mean / (self._ends - self._starts)

    def groups(self) -> List[SpectraGroup]:
        """Every spectrum as matrices, one per distinct Raman-shift axis."""
        if self._groups is None:
            self._groups = self._build_groups()
        return self._groups

    def _build_groups(self) -> List[SpectraGroup]:
        count = len(self)
        if not count:
            return []
        size = self._ends - self._starts
        in_order = bool((self._starts[1:] == self._ends[:-1]).all())
        if in_order and (size == size[0]).all():
            shifts = self._shift.reshape(count, size[0])
            if (shifts == shifts[0]).all():
                axis = shifts[0]
                order = np.argsort(axis, kind="stable")
                if (np.diff(axis[order]) > 0).all():
                    values = self._value.reshape(count, size[0])[:, order]
                    return [SpectraGroup(axis[order], np.arange(count), values)]
        by_axis: dict = {}
        for pixel in range(count):
            shift, value = self.spectrum(pixel)
            by_axis.setdefault(shift.tobytes(), (shift, [], []))
            entry = by_axis[shift.tobytes()]
            entry[1].append(pixel)
            entry[2].append(value)
        return [SpectraGroup(s, np.asarray(p), np.vstack(v)) for s, p, v in by_axis.values()]


def _tidy(shift: np.ndarray, value: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Ascending shift; repeated measurements of a point are averaged."""
    order = np.argsort(shift, kind="stable")
    shift, value = shift[order], value[order]
    if len(shift) > 1 and (np.diff(shift) == 0).any():
        axis, inverse = np.unique(shift, return_inverse=True)
        inverse = inverse.ravel()
        value = np.bincount(inverse, weights=value) / np.bincount(inverse)
        shift = axis
    return shift, value
