"""
Background subtraction methods for Raman spectroscopy.

Provides 5 methods:
- Polynomial fitting
- arPLS (Asymmetrically Reweighted Penalized Least Squares)
- Rolling ball algorithm
- Rubberband method
- SNIP (Statistics-sensitive Non-linear Iterative Peak-clipping)
"""

from functools import lru_cache
from typing import List, Tuple, Optional

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import solveh_banded
from scipy.sparse import diags
from scipy.special import expit
from scipy.ndimage import minimum_filter1d


def polynomial_background(x: np.ndarray, y: np.ndarray, degree: int = 3,
                           exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Fit a polynomial background to a spectrum."""
    x_min, x_max = x.min(), x.max()

    if exclude_regions:
        mask = np.ones_like(x, dtype=bool)
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            mask = mask & ~region_mask

        x_fit = x[mask]
        y_fit = y[mask]

        if len(x_fit) < degree + 1:
            x_fit = x
            y_fit = y
    else:
        x_fit = x
        y_fit = y

    x_fit_norm = (x_fit - x_min) / (x_max - x_min)
    coeffs = np.polyfit(x_fit_norm, y_fit, degree)

    x_all_norm = (x - x_min) / (x_max - x_min)
    background = np.polyval(coeffs, x_all_norm)

    return background


def arPLS_background(y: np.ndarray, lambda_val: float = 1e5, ratio: float = 0.001,
                     iterations: int = 10, x: Optional[np.ndarray] = None,
                     exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Asymmetrically reweighted penalized least squares (Baek et al., Analyst 140, 250, 2015).

    Points well above the current background (peaks) lose their weight, points around
    or below it keep it. Stops when the weights change by less than ``ratio``.
    """
    y = np.asarray(y, dtype=float)
    free = np.ones(len(y))
    excluded = _excluded_mask(x, exclude_regions)
    if excluded is not None:
        free[excluded] = 0.0
    w = free
    penalty = _arpls_penalty(len(y), float(lambda_val))

    for _ in range(max(1, iterations)):
        # (W + lambda D'D) z = W y, symmetric positive definite with 5 diagonals.
        system = penalty.copy()
        system[2] += w
        z = solveh_banded(system, w * y, overwrite_ab=True, check_finite=False)

        d = y - z
        below = d[(d < 0) & (free > 0)]
        if below.size < 2 or below.std() == 0:
            break
        mean, std = below.mean(), below.std()
        new_w = free * expit(-2.0 * (d - (2.0 * std - mean)) / std)
        if new_w.sum() < 3 or np.linalg.norm(w - new_w) < ratio * np.linalg.norm(w):
            break
        w = new_w

    return z


@lru_cache(maxsize=8)
def _arpls_penalty(m: int, lambda_val: float) -> np.ndarray:
    """``lambda * D'D`` in upper banded storage (rows: +2, +1 and main diagonal)."""
    # m - 2 complete rows: a square matrix would also penalise the first value itself
    # and pull the background to zero at the left edge.
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m)).tocsc()
    gram = (lambda_val * D.T @ D).tocsc()
    bands = np.zeros((3, m))
    bands[2] = gram.diagonal(0)
    bands[1, 1:] = gram.diagonal(1)
    bands[0, 2:] = gram.diagonal(2)
    bands.setflags(write=False)
    return bands


def _excluded_mask(x: Optional[np.ndarray],
                   regions: Optional[List[Tuple[float, float]]]) -> Optional[np.ndarray]:
    """Points inside any excluded region, or None when there is nothing to exclude (or
    nothing would be left)."""
    if not regions or x is None:
        return None
    mask = np.zeros(len(x), dtype=bool)
    for region_min, region_max in regions:
        mask |= (x >= region_min) & (x <= region_max)
    return mask if mask.any() and not mask.all() else None


def _bridge(background: np.ndarray, excluded: np.ndarray) -> None:
    """Put the excluded points of ``(X, ...)`` on the straight line between the points on
    their two sides, level where the spectrum begins or ends with them."""
    kept, holes = np.flatnonzero(~excluded), np.flatnonzero(excluded)
    after = np.searchsorted(kept, holes)
    left, right = kept[np.maximum(after - 1, 0)], kept[np.minimum(after, len(kept) - 1)]
    share = np.clip((holes - left) / np.maximum(right - left, 1), 0.0, 1.0)
    share = share.reshape(-1, *[1] * (background.ndim - 1))
    background[holes] = background[left] * (1.0 - share) + background[right] * share


def rolling_ball_background(y: np.ndarray, window_size: int = 50, iterations: int = 3,
                            x: Optional[np.ndarray] = None,
                            exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Rolling ball algorithm for background estimation."""
    excluded = _excluded_mask(x, exclude_regions)
    background = y if excluded is None else np.where(excluded, np.inf, y)
    for _ in range(iterations):
        background = minimum_filter1d(background, size=window_size)
    if excluded is not None:
        _bridge(background, excluded)

    return background


def rubberband_background(x: np.ndarray, y: np.ndarray, num_points: int = 100,
                          exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """A rubber band stretched under the spectrum.

    The lowest point of each of ``num_points`` equal ranges, then the lower convex hull
    of those points joined by straight lines.
    """
    keep = np.arange(len(x))
    excluded = _excluded_mask(x, exclude_regions)
    if excluded is not None and (~excluded).sum() >= 3:
        keep = keep[~excluded]

    ranges = np.array_split(keep, min(max(2, int(num_points)), len(keep)))
    lowest = [int(part[np.argmin(y[part])]) for part in ranges]
    hull: List[int] = []
    for i in sorted({int(keep[0]), *lowest, int(keep[-1])}):
        # Drop every point that lies on or above the line joining its neighbours.
        while len(hull) > 1 and (
            (y[hull[-1]] - y[hull[-2]]) * (x[i] - x[hull[-2]])
            >= (y[i] - y[hull[-2]]) * (x[hull[-1]] - x[hull[-2]])
        ):
            hull.pop()
        hull.append(i)
    return np.interp(x, x[hull], y[hull])


def SNIP_background(y: np.ndarray, iterations: int = 30,
                    smoothing: bool = True, window_size: int = 5,
                    x: Optional[np.ndarray] = None,
                    exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Statistics-sensitive Non-linear Iterative Peak-clipping (SNIP) algorithm.

    ``y`` is one spectrum ``(X,)`` or many on the same axis ``(B, X)``.

    Clipping runs in place from left to right, so a point sees its left neighbour
    already clipped in the same pass and its right neighbour not yet. With a
    half-window ``w`` the points ``j .. j+w-1`` only look at ``j-w .. j-1`` (done)
    and ``j+w .. j+2w-1`` (untouched): they do not depend on each other and can be
    clipped together, for every spectrum at once, with the exact same result as
    going point by point.

    An excluded region is crossed by a straight line that follows the background of its
    two sides down, pass after pass: its own values, peaks included, never matter.
    """
    y = np.asarray(y, dtype=float)
    spectra = np.atleast_2d(y)
    n = spectra.shape[1]
    excluded = _excluded_mask(x, exclude_regions)

    work = spectra.T.copy()                      # (X, B): a clipping block is contiguous
    if excluded is not None:
        _bridge(work, excluded)

    for w in range(1, iterations + 1):
        for a in range(w, n - w, w):
            b = min(a + w, n - w)
            block = work[a:b]
            mean = (work[a - w:b - w] + work[a + w:b + w]) / 2.0
            np.copyto(block, mean, where=block > mean)
        if excluded is not None:
            _bridge(work, excluded)

    background = work.T.copy()
    if smoothing and window_size > 1:
        background = _smooth(background, window_size // 2)
    return background[0] if y.ndim == 1 else background


def _smooth(spectra: np.ndarray, half: int) -> np.ndarray:
    """Centred moving average over ``2 * half + 1`` points, shorter at the ends."""
    n = spectra.shape[1]
    out = spectra.copy()
    if n > 2 * half:
        windows = sliding_window_view(spectra, 2 * half + 1, axis=1)
        out[:, half:n - half] = windows.mean(axis=-1)
        ends = [*range(half), *range(n - half, n)]
    else:
        ends = range(n)
    for i in ends:
        out[:, i] = spectra[:, max(0, i - half):min(n, i + half + 1)].mean(axis=1)
    return out


def subtract_background(raman_shift: np.ndarray, intensity: np.ndarray,
                        method: str = 'polynomial',
                        exclude_regions: Optional[List[Tuple[float, float]]] = None,
                        **params) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract background from a spectrum using the specified method.

    SNIP also takes many spectra on the same axis, ``intensity`` of shape ``(B, X)``.
    """
    if method == 'polynomial':
        degree = params.get('degree', 3)
        background = polynomial_background(raman_shift, intensity, degree, exclude_regions)
    elif method == 'arPLS':
        lambda_val = params.get('lambda_val', 1e5)
        ratio = params.get('ratio', 0.001)
        iterations = params.get('iterations', 10)
        background = arPLS_background(intensity, lambda_val, ratio, iterations, raman_shift, exclude_regions)
    elif method == 'rolling_ball':
        window_size = params.get('window_size', 50)
        iterations = params.get('iterations', 3)
        background = rolling_ball_background(intensity, window_size, iterations, raman_shift, exclude_regions)
    elif method == 'rubberband':
        num_points = params.get('num_points', 100)
        background = rubberband_background(raman_shift, intensity, num_points, exclude_regions)
    elif method == 'SNIP':
        iterations = params.get('iterations', 30)
        smoothing = params.get('smoothing', True)
        window_size = params.get('window_size', 5)
        background = SNIP_background(intensity, iterations, smoothing, window_size, raman_shift, exclude_regions)
    else:
        raise ValueError(f"Unknown background method: {method}")

    subtracted = intensity - background

    if params.get('non_negative', True):
        subtracted = np.maximum(subtracted, 0)

    return background, subtracted
