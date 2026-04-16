"""PCA, NMF, VCA, MCR-ALS — thin adapters over sklearn / pymcr / pure-numpy.

Each function returns a plain dict (the "artifact") that the registry can
store and the API layer can serialize. Nothing here reaches out to the
session store; callers pass in X and get back arrays.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .optional_deps import OptionalDependencyMissing, is_available, require
from .validation import validate_feature_matrix_for_nonneg, validate_n_components


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def run_pca(
    X: np.ndarray,
    n_components: int,
    svd_solver: str = "auto",
    random_state: int = 42,
) -> Dict[str, Any]:
    """sklearn PCA wrapper with randomized-SVD default for large p."""
    require("sklearn")
    from sklearn.decomposition import PCA

    X = np.asarray(X, dtype=np.float32)
    n, p = X.shape
    k = validate_n_components(n, p, n_components, cap=50)

    # Randomized SVD for large matrices; otherwise let sklearn pick.
    solver = svd_solver
    if solver == "auto" and min(n, p) > 2000:
        solver = "randomized"

    pca = PCA(n_components=k, svd_solver=solver, random_state=random_state)
    scores = pca.fit_transform(X)
    loadings = pca.components_           # (k, p)
    evr = pca.explained_variance_ratio_  # (k,)
    ev = pca.explained_variance_         # (k,)
    sv = pca.singular_values_            # (k,)
    cum = np.cumsum(evr)

    return {
        "method": "pca",
        "n_samples": int(n),
        "n_features": int(p),
        "n_components": int(k),
        "svd_solver": solver,
        "random_state": int(random_state),
        "scores": scores.astype(np.float32),
        "loadings": loadings.astype(np.float32),
        "explained_variance": ev.astype(np.float32),
        "explained_variance_ratio": evr.astype(np.float32),
        "cumulative_evr": cum.astype(np.float32),
        "singular_values": sv.astype(np.float32),
        "mean": pca.mean_.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# NMF
# ---------------------------------------------------------------------------


def run_nmf(
    X: np.ndarray,
    n_components: int,
    *,
    init: str = "nndsvd",
    solver: str = "cd",
    beta_loss: str = "frobenius",
    max_iter: int = 500,
    tol: float = 1e-4,
    l1_ratio: float = 0.0,
    alpha_W: float = 0.0,
    alpha_H: float = 0.0,
    random_state: int = 42,
) -> Dict[str, Any]:
    require("sklearn")
    from sklearn.decomposition import NMF

    X = np.asarray(X, dtype=np.float32)
    validate_feature_matrix_for_nonneg(X, "nmf")
    n, p = X.shape
    k = validate_n_components(n, p, n_components, cap=50)

    # mu solver supports KL divergence; cd only supports Frobenius.
    eff_solver = solver
    if beta_loss != "frobenius" and solver == "cd":
        eff_solver = "mu"

    model = NMF(
        n_components=k,
        init=init,
        solver=eff_solver,
        beta_loss=beta_loss,
        max_iter=max_iter,
        tol=tol,
        l1_ratio=l1_ratio,
        alpha_W=alpha_W,
        alpha_H=alpha_H,
        random_state=random_state,
    )
    W = model.fit_transform(X)  # (n, k)
    H = model.components_        # (k, p)
    recon = W @ H
    err = float(np.linalg.norm(X - recon))
    return {
        "method": "nmf",
        "n_samples": int(n),
        "n_features": int(p),
        "n_components": int(k),
        "W": W.astype(np.float32),         # scores / abundances
        "H": H.astype(np.float32),         # endmember spectra
        "reconstruction_error": err,
        "n_iter": int(getattr(model, "n_iter_", 0)),
        "init": init,
        "solver": eff_solver,
        "beta_loss": beta_loss,
        "random_state": int(random_state),
    }


# ---------------------------------------------------------------------------
# VCA — Vertex Component Analysis (Nascimento & Dias 2005)
# Pure-numpy port, no external deps.
# ---------------------------------------------------------------------------


def run_vca(X: np.ndarray, n_components: int, snr_input: Optional[float] = None) -> Dict[str, Any]:
    """VCA endmember extraction.

    X is (n_samples, n_features). We treat samples as "pixels" and features as
    "bands", following the hyperspectral convention. Returns the endmember
    spectra (n_components, n_features) and abundance coefficients
    (n_samples, n_components) computed by simple pseudoinverse unmixing.
    """
    X = np.asarray(X, dtype=np.float64)
    if np.any(X < 0):
        validate_feature_matrix_for_nonneg(X, "vca")

    n, p = X.shape
    k = validate_n_components(n, p, n_components, cap=50)

    # We work with the transposed convention Y = (p, n) per Nascimento-Dias.
    Y = X.T  # (p, n)

    # Estimate SNR if not provided, to decide projection strategy.
    r_m = Y.mean(axis=1, keepdims=True)
    Y_o = Y - r_m
    Ud, Sd, _ = np.linalg.svd(Y_o @ Y_o.T / n, full_matrices=False)
    # Pick top k eigenvectors
    Up = Ud[:, :k]
    x_p = Up.T @ Y_o  # (k, n)
    P_y = float(np.mean(np.sum(Y ** 2, axis=0)))
    # r_m has shape (p, 1); r_m.T @ r_m is (1, 1). Squeeze to a scalar.
    P_x = float(np.mean(np.sum(x_p ** 2, axis=0)) + float(np.sum(r_m * r_m)))
    if snr_input is None:
        snr = 10.0 * np.log10((P_x - (k / p) * P_y) / (P_y - P_x + 1e-20))
    else:
        snr = float(snr_input)
    snr_th = 15.0 + 10.0 * np.log10(k)

    if snr < snr_th:
        d = k - 1
        Ud2, Sd2, _ = np.linalg.svd(Y_o @ Y_o.T / n, full_matrices=False)
        Ud2 = Ud2[:, :d]
        x_p = Ud2.T @ Y_o
        Yp = Ud2 @ x_p + r_m
        x = x_p
        c = np.sqrt(np.max(np.sum(x ** 2, axis=0)))
        y = np.vstack([x, c * np.ones((1, n))])
    else:
        d = k
        Ud2, Sd2, _ = np.linalg.svd(Y @ Y.T / n, full_matrices=False)
        Ud2 = Ud2[:, :d]
        x_p = Ud2.T @ Y
        Yp = Ud2 @ x_p
        x = Ud2.T @ Y
        u = x.mean(axis=1, keepdims=True)
        denom = np.sum(x * u, axis=0, keepdims=True)
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        y = x / denom

    # VCA core loop
    indice = np.zeros(k, dtype=int)
    A = np.zeros((k, k))
    A[-1, 0] = 1.0
    rng = np.random.default_rng(42)
    for i in range(k):
        w = rng.standard_normal(k)
        f = w - A @ np.linalg.pinv(A) @ w
        f = f / (np.linalg.norm(f) + 1e-20)
        v = f @ y
        idx = int(np.argmax(np.abs(v)))
        indice[i] = idx
        A[:, i] = y[:, idx]

    # Endmember spectra in the feature space
    endmembers = Yp[:, indice].T  # (k, p)
    # Abundance by pseudoinverse unmixing with non-negativity clip
    # (Fast, not optimal — a full FCLS would require quadprog.)
    # We solve  X ≈ A · E  for A: A = X · pinv(E). endmembers shape (k, p)
    # → pinv(endmembers) shape (p, k). Thus  X @ pinv  = (n, p) @ (p, k) = (n, k).
    pinv = np.linalg.pinv(endmembers)
    abundances = X @ pinv           # (n, k)
    abundances = np.clip(abundances, 0.0, None)

    return {
        "method": "vca",
        "n_samples": int(n),
        "n_features": int(p),
        "n_components": int(k),
        "endmembers": endmembers.astype(np.float32),
        "abundances": abundances.astype(np.float32),
        "endmember_indices": indice.astype(np.int64),
        "snr_db": float(snr),
    }


# ---------------------------------------------------------------------------
# MCR-ALS
# ---------------------------------------------------------------------------


def run_mcr_als(
    X: np.ndarray,
    n_components: int,
    *,
    initial_spectra: Optional[np.ndarray] = None,
    st_constraints: Tuple[str, ...] = ("nonneg",),
    c_constraints: Tuple[str, ...] = ("nonneg",),
    max_iter: int = 100,
    tol_err: float = 1e-6,
) -> Dict[str, Any]:
    """Wraps pymcr.McrAR. Requires `pip install pymcr`."""
    if not is_available("pymcr"):
        raise OptionalDependencyMissing("pymcr", "pip install 'pymcr>=0.4.0'")
    from pymcr.mcr import McrAR
    from pymcr.constraints import ConstraintNonneg

    X = np.asarray(X, dtype=np.float64)
    validate_feature_matrix_for_nonneg(X, "mcr")
    n, p = X.shape
    k = validate_n_components(n, p, n_components, cap=50)

    def _constraints(names: Tuple[str, ...]):
        out = []
        for name in names:
            if name == "nonneg":
                out.append(ConstraintNonneg(copy=False))
            # unit_norm / unimod could be added here as extensions
        return out

    if initial_spectra is None:
        # Quick init: use top-k rows of X with the largest energy
        energy = np.linalg.norm(X, axis=1)
        top = np.argsort(energy)[-k:]
        initial_spectra = X[top]
    initial_spectra = np.asarray(initial_spectra, dtype=np.float64)

    mcr = McrAR(
        max_iter=max_iter,
        st_constraints=_constraints(st_constraints),
        c_constraints=_constraints(c_constraints),
        tol_err_change=tol_err,
        tol_increase=100.0,
    )
    mcr.fit(X, ST=initial_spectra, verbose=False)

    recon = mcr.C_ @ mcr.ST_
    lof = float(100.0 * np.linalg.norm(X - recon) / np.linalg.norm(X))
    return {
        "method": "mcr_als",
        "n_samples": int(n),
        "n_features": int(p),
        "n_components": int(k),
        "C": mcr.C_.astype(np.float32),       # concentrations / abundances
        "ST": mcr.ST_.astype(np.float32),     # pure-component spectra (k, p)
        "n_iter": int(getattr(mcr, "n_iter", 0)),
        "converged": bool(getattr(mcr, "exit_max_iter_reached", False) is False),
        "lof_percent": lof,
    }
