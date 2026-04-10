"""
Background subtraction methods for Raman spectroscopy.

Provides 5 methods:
- Polynomial fitting
- arPLS (Asymmetrically Reweighted Penalized Least Squares)
- Rolling ball algorithm
- Rubberband method
- SNIP (Statistics-sensitive Non-linear Iterative Peak-clipping)
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.sparse import csc_matrix, eye, diags
from scipy.sparse.linalg import spsolve
from scipy.interpolate import splrep, splev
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


def arPLS_background(y: np.ndarray, lambda_val: float = 1000, ratio: float = 0.001,
                     iterations: int = 10, x: Optional[np.ndarray] = None,
                     exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Asymmetrically reweighted Penalized Least Squares for background estimation."""
    m = len(y)
    w = np.ones(m)

    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            w[region_mask] = 0.0

    E = eye(m, format='csc')
    D = diags([1, -2, 1], [0, -1, -2], shape=(m, m)).tocsc()

    for i in range(iterations):
        W = diags(w, 0, shape=(m, m)).tocsc()
        C = W + lambda_val * D.T @ D
        z = spsolve(C, w * y)

        d = y - z
        dn = d[(d < 0) & (w > 0)]
        if len(dn) > 0:
            thresh = ratio * np.abs(dn).mean()
            new_w = np.exp(-np.abs(d) / thresh)
            new_w[d >= 0] = 1.0
            if exclude_regions and x is not None:
                for region_min, region_max in exclude_regions:
                    region_mask = (x >= region_min) & (x <= region_max)
                    new_w[region_mask] = 0.0
            w = new_w
        else:
            break

    return z


def rolling_ball_background(y: np.ndarray, window_size: int = 50, iterations: int = 3,
                            x: Optional[np.ndarray] = None,
                            exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Rolling ball algorithm for background estimation."""
    temp_y = y.copy()

    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            if np.any(region_mask):
                left_idx = np.where(region_mask)[0][0] - 1 if np.where(region_mask)[0][0] > 0 else 0
                right_idx = np.where(region_mask)[0][-1] + 1 if np.where(region_mask)[0][-1] < len(y) - 1 else len(y) - 1

                if left_idx < right_idx:
                    left_val = y[left_idx]
                    right_val = y[right_idx]
                    interp_vals = np.linspace(left_val, right_val, np.sum(region_mask))
                    temp_y[region_mask] = interp_vals

    background = temp_y.copy()
    for _ in range(iterations):
        background = minimum_filter1d(background, size=window_size)

    return background


def rubberband_background(x: np.ndarray, y: np.ndarray, num_points: int = 100,
                          exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Rubberband method for background estimation."""
    if exclude_regions:
        mask = np.ones_like(x, dtype=bool)
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            mask = mask & ~region_mask

        x_hull = x[mask]
        y_hull = y[mask]

        if len(x_hull) < 3:
            x_hull = x
            y_hull = y
    else:
        x_hull = x
        y_hull = y

    hull_indices = []
    hull_indices.append(0)

    points = np.column_stack((x_hull, -y_hull))
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(points)
        if exclude_regions:
            hull_points = points[hull.vertices]
            orig_hull_indices = []
            for point in hull_points:
                dists = np.sqrt((x - point[0])**2 + (-y - point[1])**2)
                orig_hull_indices.append(np.argmin(dists))
            hull_indices.extend(orig_hull_indices)
        else:
            hull_indices.extend(hull.vertices)
    except Exception:
        step = max(1, len(x) // 10)
        hull_indices.extend(list(range(0, len(x), step)))

    hull_indices = sorted(set(hull_indices))
    if len(x) - 1 not in hull_indices:
        hull_indices.append(len(x) - 1)

    hull_x = x[hull_indices]
    hull_y = y[hull_indices]

    spline = splrep(hull_x, hull_y, k=3 if len(hull_indices) > 3 else 1)
    background = splev(x, spline)

    return background


def SNIP_background(y: np.ndarray, iterations: int = 100,
                    smoothing: bool = True, window_size: int = 5,
                    x: Optional[np.ndarray] = None,
                    exclude_regions: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """Statistics-sensitive Non-linear Iterative Peak-clipping (SNIP) algorithm."""
    temp_y = y.copy()

    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            if np.any(region_mask):
                region_indices = np.where(region_mask)[0]
                if len(region_indices) > 0:
                    left_idx = region_indices[0] - 1 if region_indices[0] > 0 else 0
                    right_idx = region_indices[-1] + 1 if region_indices[-1] < len(y) - 1 else len(y) - 1

                    if left_idx < right_idx:
                        left_val = y[left_idx]
                        right_val = y[right_idx]
                        interp_vals = np.linspace(left_val, right_val, len(region_indices))
                        temp_y[region_mask] = interp_vals

    background = temp_y.copy()

    for i in range(1, iterations + 1):
        window = i
        for j in range(window, len(background) - window):
            if exclude_regions and x is not None:
                in_excluded_region = False
                for region_min, region_max in exclude_regions:
                    if region_min <= x[j] <= region_max:
                        in_excluded_region = True
                        break
                if in_excluded_region:
                    continue

            avg_neighbors = (background[j - window] + background[j + window]) / 2.0
            if background[j] > avg_neighbors:
                background[j] = avg_neighbors

    if smoothing and window_size > 1:
        smoothed = np.zeros_like(background)
        for i in range(len(background)):
            if exclude_regions and x is not None:
                in_excluded_region = False
                for region_min, region_max in exclude_regions:
                    if region_min <= x[i] <= region_max:
                        in_excluded_region = True
                        break
                if in_excluded_region:
                    smoothed[i] = background[i]
                    continue

            start = max(0, i - window_size // 2)
            end = min(len(background), i + window_size // 2 + 1)

            if exclude_regions and x is not None:
                window_indices = np.arange(start, end)
                window_mask = np.ones(len(window_indices), dtype=bool)
                for region_min, region_max in exclude_regions:
                    for idx, j in enumerate(window_indices):
                        if j < len(x) and region_min <= x[j] <= region_max:
                            window_mask[idx] = False

                if np.any(window_mask):
                    window_values = background[window_indices[window_mask]]
                    smoothed[i] = np.mean(window_values)
                else:
                    smoothed[i] = background[i]
            else:
                smoothed[i] = np.mean(background[start:end])

        background = smoothed

    return background


def subtract_background(raman_shift: np.ndarray, intensity: np.ndarray,
                        method: str = 'polynomial',
                        exclude_regions: Optional[List[Tuple[float, float]]] = None,
                        **params) -> Tuple[np.ndarray, np.ndarray]:
    """Subtract background from a spectrum using the specified method."""
    if method == 'polynomial':
        degree = params.get('degree', 3)
        background = polynomial_background(raman_shift, intensity, degree, exclude_regions)
    elif method == 'arPLS':
        lambda_val = params.get('lambda_val', 1000)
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
        iterations = params.get('iterations', 100)
        smoothing = params.get('smoothing', True)
        window_size = params.get('window_size', 5)
        background = SNIP_background(intensity, iterations, smoothing, window_size, raman_shift, exclude_regions)
    else:
        background = np.zeros_like(intensity)

    subtracted = intensity - background

    if params.get('non_negative', True):
        subtracted = np.maximum(subtracted, 0)

    return background, subtracted
