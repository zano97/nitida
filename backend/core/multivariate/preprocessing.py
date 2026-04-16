"""Row- and column-wise preprocessing transforms used across MVA methods.

Each transform is a pure function returning a new array. Nothing mutates the
input in place — concurrent MVA jobs sharing the same cached FeatureMatrix
must not step on each other.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Row-wise transforms
# ---------------------------------------------------------------------------


def snv(X: np.ndarray) -> np.ndarray:
    """Standard Normal Variate — center each row, divide by its std."""
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def msc(X: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Multiplicative Scatter Correction against a reference (mean by default)."""
    X = np.asarray(X, dtype=np.float64)
    ref = np.asarray(reference if reference is not None else X.mean(axis=0), dtype=np.float64)
    out = np.empty_like(X)
    for i in range(X.shape[0]):
        # Fit row = a + b * ref (least squares), then (row - a) / b
        b, a = np.polyfit(ref, X[i], 1)
        b = b if abs(b) > 1e-12 else 1.0
        out[i] = (X[i] - a) / b
    return out.astype(np.float32)


def vector_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return (X / norms).astype(np.float32)


def row_area_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    s = np.abs(X).sum(axis=1, keepdims=True)
    s = np.where(s < 1e-12, 1.0, s)
    return (X / s).astype(np.float32)


def row_max_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    m = np.abs(X).max(axis=1, keepdims=True)
    m = np.where(m < 1e-12, 1.0, m)
    return (X / m).astype(np.float32)


# ---------------------------------------------------------------------------
# Column-wise transforms
# ---------------------------------------------------------------------------


def mean_center(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return (X - X.mean(axis=0, keepdims=True)).astype(np.float32)


def autoscale(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def pareto(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return ((X - mu) / np.sqrt(sd)).astype(np.float32)


def make_nonneg(X: np.ndarray, strategy: str = "shift") -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if strategy == "shift":
        m = X.min()
        if m < 0:
            X = X - m
        return X.astype(np.float32)
    if strategy == "clip":
        return np.clip(X, 0.0, None).astype(np.float32)
    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# NaN policy (rows already dropped by feature_builder, but keep here for
# column-wise imputation if the user opts in).
# ---------------------------------------------------------------------------


def apply_nan_policy(X: np.ndarray, policy: str) -> np.ndarray:
    if policy == "drop_row":
        # already handled upstream; just ensure no residual NaNs
        return X[np.isfinite(X).all(axis=1)]
    if policy == "impute_mean":
        col_mean = np.nanmean(X, axis=0)
        idx = np.where(np.isnan(X))
        X = X.copy()
        X[idx] = np.take(col_mean, idx[1])
        return X
    if policy == "impute_median":
        col_med = np.nanmedian(X, axis=0)
        idx = np.where(np.isnan(X))
        X = X.copy()
        X[idx] = np.take(col_med, idx[1])
        return X
    if policy == "zero":
        return np.nan_to_num(X, nan=0.0)
    raise ValueError(f"Unknown NaN policy: {policy!r}")


# ---------------------------------------------------------------------------
# Pipeline dispatcher
# ---------------------------------------------------------------------------


_ROW_TRANSFORMS = {
    "total_area": row_area_normalize,
    "max": row_max_normalize,
    "vector": vector_normalize,
}
_COL_TRANSFORMS = {
    "mean_center": mean_center,
    "autoscale": autoscale,
    "pareto": pareto,
}
_BOTH_TRANSFORMS = {
    "snv": snv,
    "msc": msc,
    "vector_norm": vector_normalize,
}


def apply_preprocessing(
    X: np.ndarray,
    *,
    scaling: str = "none",
    row_norm: str = "none",
    nan_policy: str = "drop_row",
    enforce_nonneg: bool = False,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Apply row-norm → scaling → (optional nonneg-shift) in that order."""
    X_t = np.asarray(X, dtype=np.float32)
    steps: List[str] = []

    # NaN handling first so downstream transforms see clean data
    X_t = apply_nan_policy(X_t, nan_policy)
    steps.append(f"nan:{nan_policy}")

    if row_norm and row_norm != "none":
        fn = _ROW_TRANSFORMS.get(row_norm)
        if fn is None:
            raise ValueError(f"Unknown row_norm: {row_norm!r}")
        X_t = fn(X_t)
        steps.append(f"row:{row_norm}")

    if scaling and scaling != "none":
        if scaling in _BOTH_TRANSFORMS:
            X_t = _BOTH_TRANSFORMS[scaling](X_t)
        elif scaling in _COL_TRANSFORMS:
            X_t = _COL_TRANSFORMS[scaling](X_t)
        else:
            raise ValueError(f"Unknown scaling: {scaling!r}")
        steps.append(f"scale:{scaling}")

    if enforce_nonneg:
        X_t = make_nonneg(X_t, strategy="shift")
        steps.append("nonneg:shift")

    return X_t.astype(np.float32), {"pipeline": "|".join(steps)}


# ---------------------------------------------------------------------------
# Method-aware validation
# ---------------------------------------------------------------------------

# Scaling choices that are incompatible with non-negativity-requiring methods.
_NEG_PRODUCING = {"mean_center", "autoscale", "pareto", "snv"}


def validate_for_method(
    method: str,
    scaling: str,
    row_norm: str,
) -> List[str]:
    """Return a list of blocker messages (empty if ok).

    NMF / VCA / MCR-ALS all require non-negative input. PCA is happy with
    anything. UMAP / t-SNE benefit from autoscale but don't require it.
    """
    warnings: List[str] = []
    if method in {"nmf", "vca", "mcr"}:
        if scaling in _NEG_PRODUCING:
            warnings.append(
                f"{method.upper()} requires non-negative input; scaling="
                f"{scaling!r} produces negatives. Switch to 'none' or enable "
                "the 'non-negativity shift' option."
            )
    return warnings
