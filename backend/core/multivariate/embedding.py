"""UMAP / t-SNE nonlinear embeddings.

t-SNE ships with sklearn, so it is always available. UMAP requires the heavy
`umap-learn` wheel (numba + llvmlite) and is therefore gated behind
`optional_deps.require("umap")`.

For large n we precondition with PCA to speed things up dramatically — 50 PCs
is the community standard for t-SNE on hyperspectral data.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .optional_deps import OptionalDependencyMissing, is_available, require


def precondition_pca(X: np.ndarray, n_pcs: int = 50, random_state: int = 42) -> np.ndarray:
    """Project X onto the first `n_pcs` principal components."""
    require("sklearn")
    from sklearn.decomposition import PCA

    X = np.asarray(X, dtype=np.float32)
    k = int(min(n_pcs, min(X.shape) - 1))
    if k < 2:
        return X
    pca = PCA(n_components=k, svd_solver="randomized", random_state=random_state)
    return pca.fit_transform(X).astype(np.float32)


def run_umap(
    X: np.ndarray,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    n_components: int = 2,
    random_state: int = 42,
    pca_preprocess: bool = False,
    n_pcs: int = 50,
) -> Dict[str, Any]:
    if not is_available("umap"):
        raise OptionalDependencyMissing("umap", "pip install 'umap-learn>=0.5.5'")
    import umap

    X = np.asarray(X, dtype=np.float32)
    used_pca = False
    if pca_preprocess and min(X.shape) > n_pcs + 1:
        X = precondition_pca(X, n_pcs=n_pcs, random_state=random_state)
        used_pca = True

    # UMAP requires n_neighbors < n_samples
    nn = int(min(n_neighbors, max(X.shape[0] - 1, 2)))
    reducer = umap.UMAP(
        n_neighbors=nn,
        min_dist=float(min_dist),
        metric=metric,
        n_components=int(n_components),
        random_state=int(random_state),
    )
    emb = reducer.fit_transform(X)
    return {
        "method": "umap",
        "embedding": emb.astype(np.float32),
        "n_neighbors_effective": nn,
        "min_dist": float(min_dist),
        "metric": metric,
        "n_components": int(n_components),
        "random_state": int(random_state),
        "pca_preprocessed": used_pca,
    }


def run_tsne(
    X: np.ndarray,
    *,
    perplexity: float = 30.0,
    learning_rate: Any = "auto",
    init: str = "pca",
    n_components: int = 2,
    random_state: int = 42,
    pca_preprocess: bool = True,
    n_pcs: int = 50,
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.manifold import TSNE

    X = np.asarray(X, dtype=np.float32)
    used_pca = False
    if pca_preprocess and min(X.shape) > n_pcs + 1:
        X = precondition_pca(X, n_pcs=n_pcs, random_state=random_state)
        used_pca = True

    # Perplexity must be < (n_samples - 1) / 3 roughly; clamp defensively.
    perp = float(min(perplexity, max((X.shape[0] - 1) / 3.0, 5.0)))
    tsne = TSNE(
        n_components=int(n_components),
        perplexity=perp,
        learning_rate=learning_rate,
        init=init if init in {"pca", "random"} else "pca",
        random_state=int(random_state),
    )
    emb = tsne.fit_transform(X)
    return {
        "method": "tsne",
        "embedding": emb.astype(np.float32),
        "perplexity_effective": perp,
        "n_components": int(n_components),
        "random_state": int(random_state),
        "kl_divergence": float(getattr(tsne, "kl_divergence_", float("nan"))),
        "pca_preprocessed": used_pca,
    }
