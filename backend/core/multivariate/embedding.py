"""UMAP and t-SNE: spectra that are alike become neighbours in a picture of 2 or 3 dimensions."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from core.multivariate import LIBRARIES, MvaError, check_range, percent
from core.multivariate.decomposition import real_components

# The same spectra give the same result every time.
SEED = 42

# UMAP is written with numba, which ends the whole program when two calculations run at the same
# time. A UMAP that was stopped is still running: nothing can interrupt it.
_one_umap = threading.Lock()


def strongest_components(X: np.ndarray, count: int = 50) -> Tuple[np.ndarray, List[Dict[str, str]]]:
    """The scores of the first principal components: distances between spectra need no more. With it
    the fact to tell when there are others."""
    U, size, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    size = size[:real_components(size)]
    facts = []
    if len(size) > count:
        share = np.sum(size[:count] ** 2) / np.sum(size ** 2)
        facts = [{"label": "Worked on", "value": f"the first {count} principal components, "
                                                 f"{percent(share)} of the variance"}]
    used = min(len(size), count)
    return U[:, :used] * size[:used], facts


def _embedding(name: str, points: np.ndarray, facts: List[Dict[str, str]]) -> Dict[str, Any]:
    points = np.asarray(points, dtype=float)
    return {
        "n_components": points.shape[1],
        "scores": points,
        "score_names": [f"{name} {j + 1}" for j in range(points.shape[1])],
        "facts": facts,
        "notes": [],
    }


def run_umap(X: np.ndarray, *, n_neighbors: int = 15, min_dist: float = 0.1, n_components: int = 2,
             report: Callable[[str], None] = lambda message: None) -> Dict[str, Any]:
    n = len(X)
    if n < n_components + 3:
        raise MvaError(f"UMAP in {n_components} dimensions needs at least {n_components + 3} spectra.")
    check_range(n_neighbors, 2, n - 1, f"With {n} spectra the number of neighbours")
    check_range(min_dist, 0, 1, "The minimum distance")
    table, facts = strongest_components(X)
    if _one_umap.locked():
        report("Waiting for the end of another UMAP")
    with _one_umap:
        report("UMAP is running. The first time it takes up to a minute longer.")
        with LIBRARIES:
            import sklearn.manifold     # all that UMAP shares with the other methods
        import umap                     # compiles for up to a minute the first time: the others do not wait for it

        # With a seed UMAP works on one core in any case. The layout is named because the next
        # versions of the library have another one: the picture must not change with an update.
        model = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=n_components,
                          random_state=SEED, n_jobs=1, compatibility_layout=True)
        points = model.fit_transform(table)
    return _embedding("UMAP", points, facts)


def run_tsne(X: np.ndarray, *, perplexity: float = 30.0, init: str = "pca", n_components: int = 2) -> Dict[str, Any]:
    with LIBRARIES:
        from sklearn.manifold import TSNE

    if len(X) < 5:
        raise MvaError("t-SNE needs at least 5 spectra.")
    # It compares every spectrum with about three times as many neighbours as the perplexity says.
    check_range(perplexity, 1, np.floor(10 * (len(X) - 1) / 3) / 10, f"With {len(X)} spectra the perplexity")
    table, facts = strongest_components(X)
    if init == "pca" and table.shape[1] < n_components:
        raise MvaError(f"t-SNE in {n_components} dimensions starts from {n_components} components of PCA, "
                       f"and these features have only {table.shape[1]}. Choose the random start.")
    model = TSNE(n_components, perplexity=perplexity, init=init, random_state=SEED)
    return _embedding("t-SNE", model.fit_transform(table), facts)
