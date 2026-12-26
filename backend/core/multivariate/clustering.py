"""Groups of spectra that are alike: k-means, Gaussian mixtures, hierarchical, spectral, HDBSCAN."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from core.multivariate import LIBRARIES, MvaError, check_range
from core.multivariate.embedding import SEED, strongest_components

# It keeps the distance of every spectrum to every other one: this many need half a gigabyte.
MOST_HIERARCHICAL = 12_000

# Spectral clustering ties every spectrum to this many others.
NEIGHBOURS = 10

# The silhouette compares every spectrum with every other one: of more it takes this many.
SAMPLE = 10_000

Grouping = Callable[[int], Tuple[np.ndarray, Optional[float]]]


def _grouping(algorithm: str, table: np.ndarray, covariance: str, linkage: str) -> Tuple[Grouping, Optional[str]]:
    """``k -> (labels, criterion)`` and the name of the criterion, the lower the better."""
    if algorithm == "kmeans":
        with LIBRARIES:
            from sklearn.cluster import KMeans

        def kmeans(k):
            model = KMeans(k, n_init=10, random_state=SEED).fit(table)
            return model.labels_, float(model.inertia_)
        return kmeans, "Inertia"
    if algorithm == "gmm":
        with LIBRARIES:
            from sklearn.mixture import GaussianMixture
        scaled = table / table.std()        # the library adds a fixed number to every variance

        def mixture(k):
            model = GaussianMixture(k, covariance_type=covariance, n_init=10, max_iter=300, random_state=SEED)
            return model.fit_predict(scaled), float(model.bic(scaled))
        return mixture, "BIC"
    if algorithm == "agglomerative":
        with LIBRARIES:
            from scipy.cluster import hierarchy
        if len(table) > MOST_HIERARCHICAL:
            raise MvaError(f"Hierarchical clustering works for up to {MOST_HIERARCHICAL} spectra. "
                           f"Use k-means or HDBSCAN.")
        tree = hierarchy.linkage(table, method=linkage)
        return lambda k: (hierarchy.fcluster(tree, k, criterion="maxclust") - 1, None), None

    with LIBRARIES:
        from sklearn.cluster import SpectralClustering

    def spectral(k):
        model = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=min(NEIGHBOURS, len(table) - 1),
                                   random_state=SEED)
        return model.fit_predict(table), None
    return spectral, None


def _hdbscan(table: np.ndarray, min_cluster_size: int, min_samples: Optional[int], metric: str) -> np.ndarray:
    n = len(table)
    if n < 4:
        raise MvaError("HDBSCAN needs at least 4 spectra.")
    check_range(min_cluster_size, 2, n // 2, f"With {n} spectra the size of the smallest cluster")
    if min_samples is not None:
        check_range(min_samples, 1, n, f"With {n} spectra the number of neighbours")
    with LIBRARIES:
        import hdbscan

    # More than one job would start the program itself again: in the installed app it is its own Python.
    model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric=metric,
                            core_dist_n_jobs=1)
    labels = model.fit_predict(table)
    if labels.max() < 0:
        raise MvaError(f"HDBSCAN found no cluster of at least {min_cluster_size} spectra. "
                       f"Try a smaller size, or a method that is told the number of clusters.")
    return labels


def _largest_first(labels: np.ndarray) -> np.ndarray:
    """1 is the largest group; -1 stays what it is, a spectrum in none of them."""
    known = labels >= 0
    _names, number, sizes = np.unique(labels[known], return_inverse=True, return_counts=True)
    rank = np.empty(len(sizes), dtype=int)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(1, len(sizes) + 1)
    ordered = np.full(len(labels), -1)
    ordered[known] = rank[number]
    return ordered


def silhouette(table: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """How much closer a spectrum is to its own group than to the next one: 1 far apart, 0 touching."""
    with LIBRARIES:
        from sklearn.metrics import silhouette_score

    known = labels > 0
    table, labels = table[known], labels[known]
    if len(labels) > SAMPLE:                # with one of every group, also of the one of a single bright spectrum
        first = np.unique(labels, return_index=True)[1]
        others = np.random.default_rng(SEED).permutation(np.setdiff1d(np.arange(len(labels)), first))
        chosen = np.concatenate([first, others[:max(SAMPLE - len(first), 0)]])
        table, labels = table[chosen], labels[chosen]
    if not 2 <= len(np.unique(labels)) < len(labels):
        return None
    return float(silhouette_score(table, labels))


def run_clustering(
    X: np.ndarray, algorithm: str, *, k: int = 3, sweep: Optional[Tuple[int, int]] = None,
    covariance: str = "full", linkage: str = "ward", min_cluster_size: int = 15,
    min_samples: Optional[int] = None, metric: str = "euclidean",
    report: Callable[[str], None] = lambda message: None,
) -> Dict[str, Any]:
    """``labels[i]`` is the group of row ``i``: 1 the largest one, -1 in no group."""
    n = len(X)
    if n < 3:
        raise MvaError("Clustering needs at least 3 spectra.")
    # The silhouette is always measured in these places: the user compares the methods by it.
    places, facts = strongest_components(X)
    table, notes = places, []
    if algorithm == "hdbscan":
        if metric != "euclidean":
            table, facts = X, []            # only the straight distance is the same in the components
        labels, tried, criterion = _hdbscan(table, min_cluster_size, min_samples, metric), [], None
    else:
        ks = range(sweep[0], sweep[1] + 1) if sweep else []
        if sweep and not ks:
            raise MvaError("The numbers of clusters to try must go from a smaller to a larger one.")
        for number in (k, *ks):
            check_range(number, 2, n - 1, f"With {n} spectra the number of clusters")
        if algorithm == "gmm":
            # It learns a deviation for every pair of dimensions, from the spectra of one group.
            table, facts = strongest_components(X, max(2, min(10, n // (5 * max((k, *ks))))))
        if algorithm == "spectral":
            notes = [f"Spectral clustering ties every spectrum to the {NEIGHBOURS} most like it: a group of fewer "
                     f"spectra than that can end up in another one."]
        group, criterion = _grouping(algorithm, table, covariance, linkage)
        tried = []
        for number in ks:
            report(f"Trying {number} clusters")
            candidate, value = group(number)
            tried.append({"k": number, "silhouette": silhouette(places, candidate + 1), "criterion": value})
        report("Grouping the spectra")
        labels = group(k)[0]
    labels = _largest_first(labels)
    return {
        "labels": labels,
        "sizes": np.bincount(labels[labels > 0])[1:].tolist(),
        "metrics": {"silhouette": silhouette(places, labels)},
        "sweep": tried, "criterion": criterion,
        "scores": places[:, :3],
        "score_names": ["PC1", "PC2", "PC3"][:places.shape[1]],
        "facts": facts,
        "notes": notes,
    }

