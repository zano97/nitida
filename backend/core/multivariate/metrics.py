"""Chemometric validation metrics.

Implemented here (rather than imported ad-hoc in the API layer) so the UI
surfaces the same numbers regardless of which method produced the result.

All functions operate on numpy arrays, never on sklearn objects, so they can
be used both during fitting and after loading a cached result.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Clustering validation
# ---------------------------------------------------------------------------


def _drop_noise(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Remove HDBSCAN noise label (-1) from both arrays."""
    mask = labels != -1
    return X[mask], labels[mask]


def silhouette(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> Optional[float]:
    """Silhouette score ignoring noise points (HDBSCAN)."""
    try:
        from sklearn.metrics import silhouette_score
    except Exception:
        return None
    X, labels = _drop_noise(X, labels)
    if len(np.unique(labels)) < 2 or len(labels) < 3:
        return None
    try:
        return float(silhouette_score(X, labels, metric=metric))
    except Exception:
        return None


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    try:
        from sklearn.metrics import davies_bouldin_score
    except Exception:
        return None
    X, labels = _drop_noise(X, labels)
    if len(np.unique(labels)) < 2:
        return None
    try:
        return float(davies_bouldin_score(X, labels))
    except Exception:
        return None


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    try:
        from sklearn.metrics import calinski_harabasz_score
    except Exception:
        return None
    X, labels = _drop_noise(X, labels)
    if len(np.unique(labels)) < 2:
        return None
    try:
        return float(calinski_harabasz_score(X, labels))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# PCA rank selection heuristics
# ---------------------------------------------------------------------------


def kaiser_k(eigenvalues: np.ndarray) -> int:
    """Kaiser's criterion — count of eigenvalues > 1.

    Only meaningful on autoscaled (unit-variance) data. The caller is
    responsible for deciding whether to display this figure.
    """
    return int(np.sum(np.asarray(eigenvalues) > 1.0))


def broken_stick_k(eigenvalues: np.ndarray) -> int:
    """Broken-stick criterion.

    Retain PCs whose eigenvalue exceeds the expected fraction under a uniform
    random break of a unit stick:  b_k = sum_{i=k}^{p} 1/i.
    """
    eig = np.asarray(eigenvalues, dtype=float)
    p = len(eig)
    if p == 0:
        return 0
    total = float(np.sum(eig))
    if total <= 0:
        return 0
    fractions = eig / total
    broken = np.array([np.sum(1.0 / np.arange(k, p + 1)) / p for k in range(1, p + 1)])
    return int(np.sum(fractions > broken))


# ---------------------------------------------------------------------------
# Outlier detection for PCA
# ---------------------------------------------------------------------------


def hotelling_t2(scores: np.ndarray, singular_values: np.ndarray) -> np.ndarray:
    """Hotelling's T² per observation.

    scores: (n, k). singular_values: (k,) — from PCA's SVD. Returns (n,).
    """
    scores = np.asarray(scores, dtype=float)
    sv = np.asarray(singular_values, dtype=float)
    eig = sv ** 2 / max(len(scores) - 1, 1)
    eig = np.where(eig > 1e-12, eig, 1e-12)
    return np.sum((scores ** 2) / eig, axis=1)


def q_residuals(X: np.ndarray, scores: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """Q-residual (SPE) per observation = ||x - x_hat||².

    X:        (n, p) centered input matrix used for PCA.
    scores:   (n, k).
    loadings: (k, p).
    """
    X_hat = scores @ loadings
    resid = X - X_hat
    return np.sum(resid ** 2, axis=1)
