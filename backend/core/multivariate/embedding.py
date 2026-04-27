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
    random_state: Optional[int] = None,
    pca_preprocess: bool = False,
    n_pcs: int = 50,
) -> Dict[str, Any]:
    """Run UMAP.

    Perf note: when `random_state` is passed, UMAP INTERNALLY forces
    `n_jobs=1` for reproducibility (see umap_/UMAP.__init__). That kills
    pynndescent's k-NN parallelism and makes UMAP 10–20× slower. We default
    to `None` (non-deterministic, multithreaded) because interactive users
    care much more about responsiveness than bit-for-bit reproducibility.
    Pass a fixed int only when you specifically need reproducible output.
    """
    if not is_available("umap"):
        raise OptionalDependencyMissing("umap", "pip install 'umap-learn>=0.5.5'")
    import time
    import os
    import umap
    try:
        import numba as _numba
        _active_layer = getattr(_numba, "threading_layer", lambda: "uninit")()
        _threads = _numba.get_num_threads()
    except Exception:  # noqa: BLE001
        _active_layer, _threads = "?", "?"

    X = np.asarray(X, dtype=np.float32)
    used_pca = False
    if pca_preprocess and min(X.shape) > n_pcs + 1:
        # PCA is cheap, keep it deterministic even when UMAP is not.
        X = precondition_pca(X, n_pcs=n_pcs, random_state=random_state if random_state is not None else 42)
        used_pca = True

    # UMAP requires n_neighbors < n_samples
    nn = int(min(n_neighbors, max(X.shape[0] - 1, 2)))

    # `n_jobs=-1` tells UMAP (and pynndescent under the hood) to use all
    # available cores. Only effective when `random_state is None` — UMAP
    # silently overrides to 1 otherwise.
    # `low_memory=False` forces pynndescent to use its fast parallel path
    # instead of the memory-constrained serial one. UMAP defaults
    # `low_memory=True` when n_neighbors is small, which on a bundled
    # desktop app (plenty of RAM) is a pessimization — we always have
    # enough memory and prioritize speed.
    reducer = umap.UMAP(
        n_neighbors=nn,
        min_dist=float(min_dist),
        metric=metric,
        n_components=int(n_components),
        random_state=random_state,
        n_jobs=-1,
        low_memory=False,
        verbose=bool(os.environ.get("SPECTRA_BUNDLED")),
    )
    print(
        f"[umap] starting fit_transform: shape={X.shape} nn={nn} "
        f"pca={used_pca} rs={random_state} "
        f"numba_layer={_active_layer} numba_threads={_threads}",
        flush=True,
    )
    _t0 = time.time()
    emb = reducer.fit_transform(X)
    _dt = time.time() - _t0
    print(f"[umap] fit_transform done in {_dt:.2f}s", flush=True)
    return {
        "method": "umap",
        "embedding": emb.astype(np.float32),
        "n_neighbors_effective": nn,
        "min_dist": float(min_dist),
        "metric": metric,
        "n_components": int(n_components),
        "random_state": random_state,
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
