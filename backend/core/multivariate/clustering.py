"""Clustering algorithms — K-means, GMM, Agglomerative, HDBSCAN, Spectral.

Each returns a dict with `labels`, optional `probabilities`, `centroids`
where meaningful, and the core validation metrics (silhouette / DB / CH plus
algorithm-specific extras like BIC, inertia, persistence).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from . import metrics as mva_metrics
from .optional_deps import OptionalDependencyMissing, is_available, require


def _base_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, Optional[float]]:
    return {
        "silhouette": mva_metrics.silhouette(X, labels),
        "davies_bouldin": mva_metrics.davies_bouldin(X, labels),
        "calinski_harabasz": mva_metrics.calinski_harabasz(X, labels),
    }


def run_kmeans(
    X: np.ndarray, k: int, *, random_state: int = 42, n_init: int = 10
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.cluster import KMeans

    X = np.asarray(X, dtype=np.float32)
    model = KMeans(n_clusters=int(k), n_init=n_init, random_state=random_state)
    labels = model.fit_predict(X).astype(np.int32)
    return {
        "method": "kmeans",
        "k": int(k),
        "labels": labels,
        "centroids": model.cluster_centers_.astype(np.float32),
        "inertia": float(model.inertia_),
        "metrics": _base_metrics(X, labels),
        "random_state": int(random_state),
    }


def run_gmm(
    X: np.ndarray,
    k: int,
    *,
    covariance_type: str = "full",
    random_state: int = 42,
    max_iter: int = 200,
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.mixture import GaussianMixture

    X = np.asarray(X, dtype=np.float32)
    model = GaussianMixture(
        n_components=int(k),
        covariance_type=covariance_type,
        max_iter=max_iter,
        random_state=random_state,
    )
    model.fit(X)
    labels = model.predict(X).astype(np.int32)
    probs = model.predict_proba(X).astype(np.float32)
    return {
        "method": "gmm",
        "k": int(k),
        "covariance_type": covariance_type,
        "labels": labels,
        "probabilities": probs,
        "centroids": model.means_.astype(np.float32),
        "bic": float(model.bic(X)),
        "aic": float(model.aic(X)),
        "log_likelihood": float(model.score(X)),
        "converged": bool(model.converged_),
        "metrics": _base_metrics(X, labels),
    }


def run_agglomerative(
    X: np.ndarray,
    k: int,
    *,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.cluster import AgglomerativeClustering

    X = np.asarray(X, dtype=np.float32)
    # `ward` linkage requires euclidean metric
    eff_metric = "euclidean" if linkage == "ward" else metric
    model = AgglomerativeClustering(
        n_clusters=int(k), linkage=linkage, metric=eff_metric
    )
    labels = model.fit_predict(X).astype(np.int32)
    # Centroids are not given by sklearn for agglomerative, compute them
    centroids = np.array(
        [X[labels == c].mean(axis=0) for c in np.unique(labels)], dtype=np.float32
    )
    return {
        "method": "agglomerative",
        "k": int(k),
        "linkage": linkage,
        "metric": eff_metric,
        "labels": labels,
        "centroids": centroids,
        "metrics": _base_metrics(X, labels),
    }


def run_hdbscan(
    X: np.ndarray,
    *,
    min_cluster_size: int = 15,
    min_samples: Optional[int] = None,
    metric: str = "euclidean",
) -> Dict[str, Any]:
    if not is_available("hdbscan"):
        raise OptionalDependencyMissing("hdbscan", "pip install 'hdbscan>=0.8.33'")
    import hdbscan as _hdb

    X = np.asarray(X, dtype=np.float32)
    model = _hdb.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=min_samples,
        metric=metric,
    )
    labels = model.fit_predict(X).astype(np.int32)
    probs = np.asarray(getattr(model, "probabilities_", []), dtype=np.float32)
    persistence = np.asarray(getattr(model, "cluster_persistence_", []), dtype=np.float32)
    noise_fraction = float(np.mean(labels == -1))
    # Centroids over non-noise points
    uniq = [c for c in np.unique(labels) if c != -1]
    centroids = (
        np.array([X[labels == c].mean(axis=0) for c in uniq], dtype=np.float32)
        if uniq
        else np.zeros((0, X.shape[1]), dtype=np.float32)
    )
    return {
        "method": "hdbscan",
        "labels": labels,
        "probabilities": probs,
        "cluster_persistence": persistence,
        "noise_fraction": noise_fraction,
        "centroids": centroids,
        "n_clusters": int(len(uniq)),
        "min_cluster_size": int(min_cluster_size),
        "metrics": _base_metrics(X, labels),
    }


def run_spectral(
    X: np.ndarray,
    k: int,
    *,
    affinity: str = "nearest_neighbors",
    n_neighbors: int = 10,
    random_state: int = 42,
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.cluster import SpectralClustering

    X = np.asarray(X, dtype=np.float32)
    model = SpectralClustering(
        n_clusters=int(k),
        affinity=affinity,
        n_neighbors=int(n_neighbors),
        assign_labels="kmeans",
        random_state=random_state,
    )
    labels = model.fit_predict(X).astype(np.int32)
    centroids = np.array(
        [X[labels == c].mean(axis=0) for c in np.unique(labels)], dtype=np.float32
    )
    return {
        "method": "spectral",
        "k": int(k),
        "affinity": affinity,
        "n_neighbors": int(n_neighbors),
        "labels": labels,
        "centroids": centroids,
        "metrics": _base_metrics(X, labels),
    }


def sweep_k(
    X: np.ndarray,
    algorithm: str,
    k_min: int = 2,
    k_max: int = 10,
    **params: Any,
) -> List[Dict[str, Any]]:
    """Sweep k for algorithms that take one.

    Returns a list of {k, silhouette, davies_bouldin, inertia?/bic?}.
    """
    out: List[Dict[str, Any]] = []
    for k in range(int(k_min), int(k_max) + 1):
        try:
            if algorithm == "kmeans":
                r = run_kmeans(X, k, **params)
                out.append({"k": k, "inertia": r["inertia"], **r["metrics"]})
            elif algorithm == "gmm":
                r = run_gmm(X, k, **params)
                out.append({"k": k, "bic": r["bic"], "aic": r["aic"], **r["metrics"]})
            elif algorithm == "agglomerative":
                r = run_agglomerative(X, k, **params)
                out.append({"k": k, **r["metrics"]})
            elif algorithm == "spectral":
                r = run_spectral(X, k, **params)
                out.append({"k": k, **r["metrics"]})
            else:
                raise ValueError(f"Sweep not supported for {algorithm!r}")
        except Exception as exc:  # noqa: BLE001
            out.append({"k": k, "error": str(exc)})
    return out
