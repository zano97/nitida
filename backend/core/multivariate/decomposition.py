"""
A few components instead of many features: PCA, and the pure spectra of a mixture with
NMF, VCA and MCR-ALS.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import nnls

from core.multivariate import LIBRARIES, MvaError, check_range

MAX_COMPONENTS = 50


def _check_mixture(X: np.ndarray, n_components: int, max_iter: int = 1) -> None:
    if min(X.shape) < 2:
        raise MvaError("This method needs at least 2 spectra and 2 features.")
    check_range(n_components, 2, min(*X.shape, MAX_COMPONENTS), "With these features the number of components")
    check_range(max_iter, 1, 100_000, "The number of iterations")


# Features that follow from each other (two positions and their distance, a FWHM that was fixed)
# have room for fewer components than they are. What is found after the last one is rounding errors.

def real_components(sizes: np.ndarray) -> int:
    """``sizes``: the singular values of the centred table."""
    return int(np.sum(sizes > 1e-9 * sizes[0]))


def fewer_note(what: str, used: int, wanted: int, reason: str) -> List[str]:
    return [] if used == wanted else [f"{what} used: {used} instead of {wanted}, because {reason}."]


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def _broken_stick(share: np.ndarray) -> int:
    """How many leading components hold more variance than the pieces of a stick broken at random."""
    count = len(share)
    expected = np.cumsum(1.0 / np.arange(count, 0, -1))[::-1] / count
    below = np.flatnonzero(share <= expected)
    return int(below[0]) if len(below) else count


def run_pca(X: np.ndarray, n_components: int, *, autoscaled: bool = False) -> Dict[str, Any]:
    """On centred columns. ``loadings[:, j]`` belongs to the component ``scores[:, j]``."""
    n, p = X.shape
    if n < 2:
        raise MvaError("PCA needs at least 2 spectra.")
    check_range(n_components, 1, min(n - 1, p, MAX_COMPONENTS), "With these features the number of components")
    U, size, directions = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    real = real_components(size)
    wanted, n_components = n_components, min(n_components, real)
    variance = size[:real] ** 2 / (n - 1)
    share = variance / variance.sum()
    # A component and its mirror image are the same: the largest loading is made positive.
    largest = np.abs(directions).argmax(axis=1)
    sign = np.sign(directions[np.arange(len(directions)), largest])[:n_components]
    return {
        "n_components": n_components,
        "scores": U[:, :n_components] * size[:n_components] * sign,
        "score_names": [f"PC{j + 1}" for j in range(n_components)],
        "loadings": directions[:n_components].T * sign,
        "explained_variance_ratio": share[:n_components],
        "cumulative_evr": np.cumsum(share[:n_components]),
        "broken_stick_k": _broken_stick(share),
        # An eigenvalue of 1 is the variance of one feature only if every feature has a variance of 1.
        "kaiser_k": int(np.sum(variance > 1.0)) if autoscaled else None,
        "notes": fewer_note("Components", n_components, wanted, "the others explain nothing"),
    }


# ---------------------------------------------------------------------------
# Pure spectra
# ---------------------------------------------------------------------------

def _amounts(X: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """How much of each spectrum every row contains: least squares, never less than nothing."""
    q, r = np.linalg.qr(spectra.T)          # the same problem with a few equations instead of p
    return np.array([nnls(r, row)[0] for row in X @ q])


class _NotNegative:
    """The same for pymcr, in both of its steps. What it does by itself, least squares with the negative values
    set to zero afterwards, makes the fit worse from time to time and ends far from the best one."""

    def fit(self, known: np.ndarray, measured: np.ndarray) -> None:
        self.coef_ = _amounts(measured.T, known.T)


def _mixture(X: np.ndarray, amounts: np.ndarray, spectra: np.ndarray, *, purest_rows: Optional[np.ndarray] = None,
             notes: Optional[List[str]] = None) -> Dict[str, Any]:
    """The largest contribution first; every pure spectrum has its maximum at 1. ``purest_rows[j]``: where ``spectra[j]`` is.

    Only the product of an amount and a spectrum is known, so one of the two needs a fixed scale.
    """
    height = spectra.max(axis=1)
    if not (height > 0).all():
        raise MvaError("One of the components came out empty. Use fewer components.")
    amounts, spectra = amounts * height, spectra / height[:, None]
    signal = amounts.sum(axis=0) * np.abs(spectra).sum(axis=1)
    order = np.argsort(-signal)
    amounts, spectra = amounts[:, order], spectra[order]
    return {
        "n_components": len(spectra),
        "scores": amounts,
        "score_names": [f"C{j + 1}" for j in range(len(spectra))],
        "H": spectra,
        "share": signal[order] / signal.sum(),
        "lof_percent": float(100.0 * np.linalg.norm(X - amounts @ spectra) / np.linalg.norm(X)),
        "notes": notes or [],
        **({} if purest_rows is None else {"purest_rows": purest_rows[order]}),
    }


def _not_finished(name: str, iterations: int) -> str:
    return (f"{name} was still improving when it stopped after {iterations} iterations: "
            f"allow more of them, or use fewer components.")


def run_nmf(X: np.ndarray, n_components: int, *, init: str = "nndsvd", beta_loss: str = "frobenius",
            max_iter: int = 500, seed: int = 42) -> Dict[str, Any]:
    with LIBRARIES:
        from sklearn.decomposition import NMF

    _check_mixture(X, n_components, max_iter)
    notes = []
    negative = X < 0
    if negative.any():
        notes.append(f"NMF works on positive numbers: {100 * negative.mean():.2g} % of the values were "
                     f"below zero and were set to zero.")
    unit = np.abs(X).max()
    model = NMF(n_components, init=init, beta_loss=beta_loss, max_iter=max_iter, random_state=seed,
                solver="cd" if beta_loss == "frobenius" else "mu")
    amounts = model.fit_transform(np.where(negative, 0.0, X) / unit) * unit
    if model.n_iter_ >= max_iter:
        notes.append(_not_finished("NMF", max_iter))
    return _mixture(X, amounts, model.components_, notes=notes)


def _purest(X: np.ndarray, count: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vertex component analysis (Nascimento and Dias, IEEE TGRS 43, 898, 2005).

    Seen from zero, the rows of a mixture lie in a cone whose edges are the pure spectra.
    Returns the rows closest to the edges, and these spectra without the noise outside the cone.
    """
    n, p = X.shape
    axes = np.linalg.svd(X, full_matrices=False)[2][:count]
    inside = X @ axes.T
    energy = np.sum(inside ** 2, axis=1)
    # A direction needs a signal. A pixel without sample points anywhere, also out of the cone.
    noise = count * max(np.sum(X ** 2) - energy.sum(), 0.0) / (n * max(p - count, 1))
    seen = np.flatnonzero(energy > min(100 * noise, 0.1 * energy.max()) + 1e-12 * energy.max())
    corners = inside[seen] / (inside[seen] @ inside[seen].mean(axis=0))[:, None]

    rng = np.random.default_rng(seed)
    found = np.zeros((count, count))
    found[-1, 0] = 1.0
    rows = np.zeros(count, dtype=int)
    for j in range(count):
        # The farthest row in a direction in which none of the spectra found so far has a part.
        direction = rng.normal(size=count)
        direction -= found @ np.linalg.pinv(found) @ direction
        farthest = np.argmax(np.abs(corners @ direction))
        rows[j], found[:, j] = seen[farthest], corners[farthest]
    return rows, inside[rows] @ axes


def run_vca(X: np.ndarray, n_components: int, *, seed: int = 42) -> Dict[str, Any]:
    _check_mixture(X, n_components)
    rows, spectra = _purest(X, n_components, seed)
    return _mixture(X, _amounts(X, spectra), spectra, purest_rows=rows)


def run_mcr(X: np.ndarray, n_components: int, *, max_iter: int = 100, tolerance: float = 1e-6,
            seed: int = 42, report: Callable[[str], None] = lambda message: None) -> Dict[str, Any]:
    """Alternating least squares from the purest spectra (VCA), with amounts and spectra >= 0."""
    with LIBRARIES:
        from pymcr.mcr import McrAR

    _check_mixture(X, n_components, max_iter)
    check_range(tolerance, 1e-15, 1.0, "The tolerance")
    unit = np.sqrt(np.mean(X ** 2))         # pymcr compares the squared error with fixed numbers
    start = np.clip(_purest(X / unit, n_components, seed)[1], 0.0, None)
    model = McrAR(_NotNegative(), _NotNegative(), max_iter=max_iter, tol_err_change=tolerance, tol_increase=100.0,
                  c_constraints=[], st_constraints=[])
    model.fit(X / unit, ST=start, post_iter_fcn=lambda *_: report(f"MCR-ALS: step {model.n_iter} of at most {max_iter}"))
    notes = [_not_finished("MCR-ALS", max_iter)] if model.exit_max_iter_reached else []
    return _mixture(X, model.C_opt_ * unit, model.ST_opt_, notes=notes)
