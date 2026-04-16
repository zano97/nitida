"""Feature-matrix construction from the session's current spectra.

This module is the correctness contract of the multivariate tab: every
downstream method consumes an X matrix built here. Three modalities are
supported, matching the user's spec:

    1. Full spectra   — X[:, j] = intensity at common_shifts[j]
    2. Bands          — X[:, j] = aggregator over a band / bin / keypoint
    3. Peak params    — X[:, j] = a fitted peak parameter (or derived expr)

Row order always corresponds to the row order of the underlying spectra view;
`row_ids` maps back to the original (x, y) grid so downstream spatial plots
can re-project results onto the map.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MvaSpectraView:
    """Preprocessed spectra on a common shift grid — produced by the session."""

    spectra: np.ndarray            # (n, m) float32
    common_shifts: np.ndarray      # (m,) float32
    row_ids: np.ndarray            # (n,) int — maps back to raw data row
    xy: Optional[np.ndarray]       # (n, 2) float or None (collection / single)
    preprocess_signature: str


@dataclass
class FeatureMatrix:
    """The X matrix that feeds PCA / clustering / correlation / ...

    `row_mask` is a boolean array of length n_original: True means "row was
    kept", False means dropped by NaN policy. `X.shape[0] == row_mask.sum()`.
    """

    X: np.ndarray
    row_ids: np.ndarray                  # original indices of kept rows
    feature_axis: np.ndarray             # shifts / bin centers / param names
    feature_kind: Literal["shift", "band", "param"]
    row_mask: np.ndarray
    signature: str
    xy: Optional[np.ndarray] = None      # (n, 2) for kept rows, if available
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Aggregators — one place so bands & keypoints use the same registry
# ---------------------------------------------------------------------------


def _aggregator(name: str) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    """Pick an aggregator by name.

    Signature: (Y, X, axis) -> reduced.
    - Y has shape (n, k) with k points from the selected window.
    - X is the matching (k,) slice of shifts (used for integral).
    """
    name = (name or "mean").lower()
    if name == "mean":
        return lambda Y, shifts, axis=1: np.nanmean(Y, axis=axis)
    if name == "median":
        return lambda Y, shifts, axis=1: np.nanmedian(Y, axis=axis)
    if name == "sum":
        return lambda Y, shifts, axis=1: np.nansum(Y, axis=axis)
    if name == "max":
        return lambda Y, shifts, axis=1: np.nanmax(Y, axis=axis)
    if name == "integral":
        # numpy 2.x renamed trapz -> trapezoid; fall back for older numpy.
        _trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
        if _trapezoid is None:  # pragma: no cover — numpy always ships one of them
            raise RuntimeError("numpy has neither trapezoid nor trapz available.")

        def _integral(Y, shifts, axis=1):
            if Y.size == 0:
                return np.zeros(Y.shape[0], dtype=np.float32)
            return _trapezoid(np.nan_to_num(Y, nan=0.0), x=shifts, axis=axis)
        return _integral
    raise ValueError(f"Unknown aggregator: {name!r}")


# ---------------------------------------------------------------------------
# Shift-grid helpers
# ---------------------------------------------------------------------------


def common_shift_grid(
    spectra_shifts: Sequence[np.ndarray],
    mode: Literal["auto", "explicit"] = "auto",
    grid_min: Optional[float] = None,
    grid_max: Optional[float] = None,
    grid_n: Optional[int] = None,
) -> np.ndarray:
    """Build a common shift axis for interpolation.

    `auto` picks the intersection of all coverages with a density equal to the
    median-length spectrum (capped at 2048 points so PCA stays cheap).
    """
    if not spectra_shifts:
        raise ValueError("No spectra provided.")
    mins = [float(np.min(s)) for s in spectra_shifts]
    maxs = [float(np.max(s)) for s in spectra_shifts]
    lens = [len(s) for s in spectra_shifts]
    auto_min = max(mins)
    auto_max = min(maxs)
    if mode == "auto":
        n = int(min(max(int(np.median(lens)), 128), 2048))
        if auto_max <= auto_min:
            raise ValueError("Spectra shift ranges do not overlap.")
        return np.linspace(auto_min, auto_max, n, dtype=np.float32)
    if mode == "explicit":
        lo = float(grid_min) if grid_min is not None else auto_min
        hi = float(grid_max) if grid_max is not None else auto_max
        n = int(grid_n) if grid_n else 1024
        if hi <= lo:
            raise ValueError("grid_max must be > grid_min.")
        return np.linspace(lo, hi, n, dtype=np.float32)
    raise ValueError(f"Unknown grid mode: {mode!r}")


# ---------------------------------------------------------------------------
# Signature helper
# ---------------------------------------------------------------------------


def _hash(obj: Any) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def build_full_spectra(view: MvaSpectraView) -> FeatureMatrix:
    X = np.asarray(view.spectra, dtype=np.float32)
    row_mask = np.isfinite(X).all(axis=1)
    X_kept = X[row_mask]
    sig = _hash(
        {
            "kind": "full",
            "pre": view.preprocess_signature,
            "n": int(row_mask.sum()),
            "m": int(X.shape[1]),
        }
    )
    return FeatureMatrix(
        X=X_kept,
        row_ids=view.row_ids[row_mask],
        feature_axis=np.asarray(view.common_shifts, dtype=np.float32),
        feature_kind="shift",
        row_mask=row_mask,
        signature=sig,
        xy=view.xy[row_mask] if view.xy is not None else None,
    )


def _slice_by_range(shifts: np.ndarray, lo: float, hi: float) -> slice:
    idx = np.where((shifts >= lo) & (shifts <= hi))[0]
    if idx.size == 0:
        return slice(0, 0)
    return slice(int(idx[0]), int(idx[-1]) + 1)


def build_bands_uniform(
    view: MvaSpectraView,
    start: float,
    stop: float,
    width: float,
    aggregator: str = "mean",
) -> FeatureMatrix:
    if width <= 0 or stop <= start:
        raise ValueError("Invalid uniform-bin request (width <= 0 or stop <= start).")
    shifts = np.asarray(view.common_shifts, dtype=np.float32)
    edges = np.arange(start, stop + width * 0.5, width, dtype=np.float32)
    if edges.size < 2:
        raise ValueError("At least two bin edges are required.")
    centers = (edges[:-1] + edges[1:]) * 0.5
    agg = _aggregator(aggregator)
    X_src = np.asarray(view.spectra, dtype=np.float32)
    cols = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = _slice_by_range(shifts, float(lo), float(hi))
        band = X_src[:, sl]
        if band.size == 0:
            cols.append(np.full(X_src.shape[0], np.nan, dtype=np.float32))
        else:
            cols.append(agg(band, shifts[sl]).astype(np.float32))
    X = np.stack(cols, axis=1)
    row_mask = np.isfinite(X).all(axis=1)
    sig = _hash(
        {
            "kind": "band_uniform",
            "pre": view.preprocess_signature,
            "start": start,
            "stop": stop,
            "width": width,
            "agg": aggregator,
        }
    )
    return FeatureMatrix(
        X=X[row_mask],
        row_ids=view.row_ids[row_mask],
        feature_axis=centers,
        feature_kind="band",
        row_mask=row_mask,
        signature=sig,
        xy=view.xy[row_mask] if view.xy is not None else None,
        extra={"edges": edges.tolist(), "aggregator": aggregator},
    )


def build_bands_custom(
    view: MvaSpectraView,
    regions: Sequence[Dict[str, Any]],
    aggregator: str = "mean",
) -> FeatureMatrix:
    """`regions` = [{id, min, max, name?}, ...] — arbitrary user-drawn bins."""
    if not regions:
        raise ValueError("At least one custom bin is required.")
    shifts = np.asarray(view.common_shifts, dtype=np.float32)
    agg = _aggregator(aggregator)
    X_src = np.asarray(view.spectra, dtype=np.float32)
    centers = []
    names = []
    cols = []
    for r in regions:
        lo = float(min(r["min"], r["max"]))
        hi = float(max(r["min"], r["max"]))
        sl = _slice_by_range(shifts, lo, hi)
        band = X_src[:, sl]
        if band.size == 0:
            cols.append(np.full(X_src.shape[0], np.nan, dtype=np.float32))
        else:
            cols.append(agg(band, shifts[sl]).astype(np.float32))
        centers.append((lo + hi) * 0.5)
        names.append(r.get("name") or f"bin_{lo:.0f}-{hi:.0f}")
    X = np.stack(cols, axis=1)
    row_mask = np.isfinite(X).all(axis=1)
    sig = _hash(
        {
            "kind": "band_custom",
            "pre": view.preprocess_signature,
            "regions": [(float(r["min"]), float(r["max"])) for r in regions],
            "agg": aggregator,
        }
    )
    return FeatureMatrix(
        X=X[row_mask],
        row_ids=view.row_ids[row_mask],
        feature_axis=np.asarray(centers, dtype=np.float32),
        feature_kind="band",
        row_mask=row_mask,
        signature=sig,
        xy=view.xy[row_mask] if view.xy is not None else None,
        extra={"names": names, "aggregator": aggregator},
    )


def build_bands_keypoints(
    view: MvaSpectraView,
    keypoints: Sequence[Dict[str, Any]],
    aggregator: str = "mean",
) -> FeatureMatrix:
    """`keypoints` = [{shift, tolerance}, ...]."""
    if not keypoints:
        raise ValueError("At least one keypoint is required.")
    regions = []
    for kp in keypoints:
        s = float(kp["shift"])
        t = float(kp.get("tolerance", 5.0))
        regions.append({"min": s - t, "max": s + t, "name": f"kp_{s:.0f}"})
    fm = build_bands_custom(view, regions, aggregator=aggregator)
    # Override feature_kind meta to reflect keypoint origin for UI labeling
    fm.extra.update({"keypoints": [(float(k["shift"]), float(k.get("tolerance", 5.0))) for k in keypoints]})
    return fm


def build_peak_params(
    map_results: Dict[str, Any],
    parameter_names: Sequence[str],
    derived: Optional[Sequence[Dict[str, str]]] = None,
) -> FeatureMatrix:
    """Build X from the fitted-map results dict.

    `map_results` is the raw session dict — it carries columns per peak
    parameter plus 'x', 'y'. `derived` = [{name, expression}, ...] — each
    evaluated with asteval using the selected parameter columns as symbols.
    """
    if not parameter_names:
        raise ValueError("Select at least one peak parameter.")
    missing = [p for p in parameter_names if p not in map_results]
    if missing:
        raise ValueError(f"Parameters not available in map results: {missing}")

    # `map_results` may store each parameter as either a flat per-point list
    # or a 2D (y, x) grid — we normalise to 1D so the downstream matrix is
    # always (n_points, n_params).
    def _flatten(name: str) -> np.ndarray:
        arr = np.asarray(map_results[name], dtype=np.float32)
        return arr.reshape(-1)

    cols = [_flatten(p) for p in parameter_names]
    lens = {c.shape[0] for c in cols}
    if len(lens) != 1:
        raise ValueError(
            f"Peak parameters have inconsistent lengths across points: {sorted(lens)}"
        )
    n = cols[0].shape[0]
    X = np.stack(cols, axis=1)               # (n, n_params)
    axis: List[str] = list(parameter_names)

    if derived:
        from .optional_deps import is_available
        if not is_available("asteval"):
            raise RuntimeError(
                "Derived features require the 'asteval' package. "
                "Install with: pip install 'asteval>=1.0.0'"
            )
        import asteval as _ast

        # Flatten any 2D grids so derived expressions operate per-point.
        symtable = {
            p: np.asarray(map_results[p], dtype=np.float64).reshape(-1)
            for p in parameter_names
        }
        symtable.update(
            {
                "pi": np.pi,
                "e": np.e,
                "sqrt": np.sqrt,
                "log": np.log,
                "log10": np.log10,
                "log2": np.log2,
                "exp": np.exp,
                "abs": np.abs,
                "min": np.minimum,
                "max": np.maximum,
                "pow": np.power,
                "sin": np.sin,
                "cos": np.cos,
                "tan": np.tan,
            }
        )
        aev = _ast.Interpreter(usersyms=symtable, minimal=True)
        extra_cols = []
        for d in derived:
            name = d.get("name") or d.get("id") or "derived"
            expr = str(d["expression"])
            val = aev(expr)
            if aev.error:
                msgs = "; ".join(e.get_error()[1] for e in aev.error)
                raise ValueError(f"Derived feature '{name}' failed: {msgs}")
            arr = np.asarray(val, dtype=np.float32)
            if arr.shape != (n,):
                raise ValueError(
                    f"Derived feature '{name}' must be a per-spectrum scalar "
                    f"(got shape {arr.shape}, expected ({n},))."
                )
            extra_cols.append(arr)
            axis.append(name)
        if extra_cols:
            X = np.concatenate([X, np.stack(extra_cols, axis=1)], axis=1)

    row_mask = np.isfinite(X).all(axis=1)
    xy = None
    if "x" in map_results and "y" in map_results:
        xy_arr = np.column_stack(
            [
                np.asarray(map_results["x"], dtype=np.float32).reshape(-1),
                np.asarray(map_results["y"], dtype=np.float32).reshape(-1),
            ]
        )
        if xy_arr.shape[0] == row_mask.shape[0]:
            xy = xy_arr[row_mask]

    sig = _hash(
        {
            "kind": "peak_params",
            "params": list(parameter_names),
            "derived": [(d.get("name"), d.get("expression")) for d in (derived or [])],
            "n": int(row_mask.sum()),
        }
    )
    return FeatureMatrix(
        X=X[row_mask].astype(np.float32),
        row_ids=np.arange(n, dtype=np.int64)[row_mask],
        feature_axis=np.asarray(axis, dtype=object),
        feature_kind="param",
        row_mask=row_mask,
        signature=sig,
        xy=xy,
        extra={"parameter_names": list(axis)},
    )
