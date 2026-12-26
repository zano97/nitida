"""
Bounded multi-peak least squares for many spectra at once.

One engine serves the single-spectrum fit and the whole map, so a map pixel is
fitted exactly like the spectrum on the Fit page. Every spectrum of a chunk
advances together through vectorised numpy: no worker processes (which cost
seconds to start in the packaged app) and no per-iteration Python overhead.

Internal parameter vector, ``m = k*N + 1`` numbers per spectrum::

    [amplitude, centre, FWHM(, eta)] * N + [baseline]      k = 3 (4 for voigt)

The width is the FWHM for EVERY shape. The rest of the app stores the historical
``popt`` layout (4 slots per peak, shape-dependent width slot, see
``core/fitting.py``); ``popt_to_params`` / ``params_to_popt`` convert.

Solver: Levenberg-Marquardt with Coleman-Li scaling, i.e. the interior
trust-region idea of ``scipy.optimize.least_squares(method="trf")``. Iterates
never leave the box ``lo <= p <= hi``, so a limit holds by construction instead
of being checked, penalised or clipped afterwards.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any, Callable, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np

_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

# Bytes of Jacobian per chunk: small enough to stay in the CPU caches. One for a whole map can be
# larger than the memory of the computer.
_CHUNK_BYTES = 3_000_000


class BatchFit(NamedTuple):
    params: np.ndarray      # (B, m), inside the limits
    ssr: np.ndarray         # (B,), inf where nothing could be fitted
    iterations: np.ndarray  # (B,)
    converged: np.ndarray   # (B,) bool


def normalize_shape(peak_shape: Optional[str]) -> str:
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return "gaussian"
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return "voigt"
    return "lorentzian"


def params_per_peak(peak_shape: Optional[str]) -> int:
    return 4 if normalize_shape(peak_shape) == "voigt" else 3


# ---------------------------------------------------------------------------
# popt <-> internal parameters
# ---------------------------------------------------------------------------

def slot_to_fwhm(peak_shape: Optional[str], slot):
    """FWHM from the raw third popt slot (HWHM, sigma or FWHM by shape)."""
    shape = normalize_shape(peak_shape)
    factor = {"lorentzian": 2.0, "gaussian": _FWHM_PER_SIGMA, "voigt": 1.0}[shape]
    return np.abs(slot) * factor


def fwhm_to_slot(peak_shape: Optional[str], fwhm):
    shape = normalize_shape(peak_shape)
    factor = {"lorentzian": 2.0, "gaussian": _FWHM_PER_SIGMA, "voigt": 1.0}[shape]
    return np.asarray(fwhm, dtype=float) / factor


def popt_to_params(peak_shape: Optional[str], popt) -> np.ndarray:
    """``4N + 1`` popt -> internal vector. Per-peak offsets, which older versions
    kept in the fourth slot of a Lorentzian or Gaussian, go into the one baseline."""
    popt = np.asarray(popt, dtype=float).ravel()
    n = (len(popt) - 1) // 4
    if n < 1 or len(popt) != 4 * n + 1:
        raise ValueError(f"expected 4 numbers per peak plus a baseline, got {len(popt)}")
    quad = popt[:-1].reshape(n, 4)
    k = params_per_peak(peak_shape)
    out = np.empty(k * n + 1)
    out[0:-1:k] = quad[:, 0]
    out[1:-1:k] = quad[:, 1]
    out[2:-1:k] = slot_to_fwhm(peak_shape, quad[:, 2])
    out[-1] = popt[-1]
    if k == 4:
        out[3:-1:k] = np.clip(quad[:, 3], 0.0, 1.0)
    else:
        out[-1] += quad[:, 3].sum()
    return out


def params_to_popt(peak_shape: Optional[str], params) -> np.ndarray:
    """Internal vector(s) -> historical popt layout; works on (m,) and (B, m)."""
    params = np.asarray(params, dtype=float)
    k = params_per_peak(peak_shape)
    n = (params.shape[-1] - 1) // k
    out = np.zeros(params.shape[:-1] + (4 * n + 1,))
    out[..., 0:-1:4] = params[..., 0:-1:k]
    out[..., 1:-1:4] = params[..., 1:-1:k]
    out[..., 2:-1:4] = fwhm_to_slot(peak_shape, params[..., 2:-1:k])
    if k == 4:
        out[..., 3:-1:4] = params[..., 3:-1:k]
    out[..., -1] = params[..., -1]
    return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def evaluate(x: np.ndarray, peak_shape: str, params: np.ndarray,
             jacobian: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Model ``(B, X)`` and, on request, its Jacobian ``(B, m, X)``."""
    shape = normalize_shape(peak_shape)
    batch, m = params.shape
    k = params_per_peak(shape)
    q = params[:, :-1].reshape(batch, (m - 1) // k, k)
    amp, inv_w = q[..., 0:1], 1.0 / q[..., 2:3]
    delta = x - q[..., 1:2]
    jac = np.empty((batch, m, len(x))) if jacobian else None

    if shape != "gaussian":
        t = 2.0 * delta * inv_w
        lor = 1.0 / (1.0 + t * t)
    if shape != "lorentzian":
        u = _FWHM_PER_SIGMA * delta * inv_w
        gau = np.exp(-0.5 * u * u)

    if shape == "lorentzian":
        profile = lor
        if jacobian:
            c = 4.0 * amp * inv_w * lor * lor * t
            jac[:, 1:-1:k] = c
            jac[:, 2:-1:k] = 0.5 * c * t
    elif shape == "gaussian":
        profile = gau
        if jacobian:
            c = amp * inv_w * gau * u
            jac[:, 1:-1:k] = _FWHM_PER_SIGMA * c
            jac[:, 2:-1:k] = c * u
    else:
        eta = q[..., 3:4]
        profile = eta * lor + (1.0 - eta) * gau
        if jacobian:
            cl = 4.0 * amp * eta * inv_w * lor * lor * t
            cg = amp * (1.0 - eta) * inv_w * gau * u
            jac[:, 1:-1:k] = cl + _FWHM_PER_SIGMA * cg
            jac[:, 2:-1:k] = 0.5 * cl * t + cg * u
            jac[:, 3:-1:k] = amp * (lor - gau)
    if jacobian:
        jac[:, 0:-1:k] = profile
        jac[:, -1] = 1.0
    return (amp * profile).sum(axis=1) + params[:, -1:], jac


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def linear_start(x: np.ndarray, spectra: np.ndarray, peak_shape: str, params: np.ndarray,
                 lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Best amplitudes and baseline for the given centres/widths, within limits.

    The model is linear in them, so nobody has to guess a height: the start no
    longer depends on the amplitude the user typed.
    """
    k = params_per_peak(peak_shape)
    m = params.shape[1]
    idx = np.r_[np.arange(0, m - 1, k), m - 1]
    basis = evaluate(x, peak_shape, params, True)[1][:, idx]
    gram = basis @ basis.transpose(0, 2, 1)
    rhs = (basis @ spectra[..., None])[..., 0]
    low, high = lo[:, idx], hi[:, idx]
    # A peak that touches no measured point says nothing about its own height: it stays low.
    diag = np.einsum("bii->bi", gram)
    diag = np.where(diag > 1e-12, diag, 1.0)
    ridge = 1e-9 * diag[:, :, None] * np.eye(len(idx))
    z = np.clip(np.linalg.solve(gram + ridge, rhs[..., None])[..., 0], low, high)
    for _ in range(12):
        for i in range(len(idx)):
            step = (rhs[:, i] - (gram[:, i] * z).sum(axis=1)) / diag[:, i]
            z[:, i] = np.clip(z[:, i] + step, low[:, i], high[:, i])
    out = params.copy()
    out[:, idx] = z
    return out


def solve(x: np.ndarray, spectra: np.ndarray, peak_shape: str, start: np.ndarray,
          lo: np.ndarray, hi: np.ndarray, max_iter: int = 200, ftol: float = 1e-7) -> BatchFit:
    """Minimise ``sum((model - y)**2)`` for each row of ``spectra`` inside its box."""
    span = hi - lo
    margin = 1e-4 * span
    p = np.clip(start, lo + margin, hi - margin)
    batch, m = p.shape
    f, jac = evaluate(x, peak_shape, p, True)
    r = f - spectra
    s = (r * r).sum(axis=1)

    out_p, out_s = p.copy(), s.copy()
    iters = np.zeros(batch, dtype=int)
    conv = np.zeros(batch, dtype=bool)

    idx = np.arange(batch)
    mu, nu = np.full(batch, 1e-1), np.full(batch, 2.0)
    scale = np.full((batch, m), np.inf)
    small = np.zeros(batch, dtype=int)
    h = jac @ jac.transpose(0, 2, 1)
    g = (jac @ r[..., None])[..., 0]
    y = spectra
    d_ix = np.arange(m)

    for _ in range(max_iter):
        scale = np.minimum(scale, 1.0 / np.sqrt(np.maximum(np.einsum("bii->bi", h), 1e-300)))
        # Coleman-Li: a parameter slows down as it nears the limit it is pushed to.
        room = np.where(g < 0, hi - p, p - lo)
        d = np.sqrt(room * scale)
        a = h * (d[:, :, None] * d[:, None, :])
        a[:, d_ix, d_ix] += np.abs(g) * scale + mu[:, None]
        step = -d * np.linalg.solve(a, (d * g)[..., None])[..., 0]
        trial = p + step
        trial = np.where(trial >= hi, p + 0.995 * (hi - p), trial)
        trial = np.where(trial <= lo, p + 0.995 * (lo - p), trial)
        step = trial - p

        f, jac = evaluate(x, peak_shape, trial, True)
        r_new = f - y
        s_new = (r_new * r_new).sum(axis=1)
        iters[idx] += 1

        ok = s_new < s
        gain = s - s_new
        predicted = -(2.0 * (g * step).sum(axis=1) + (step * (h @ step[..., None])[..., 0]).sum(axis=1))
        rho = np.where(predicted > 0, gain / np.maximum(predicted, 1e-300), 1.0)
        tiny = ok & (gain <= ftol * np.maximum(s, 1e-300))
        small = np.where(tiny, small + 1, np.where(ok, 0, small))
        still = ~ok & (np.abs(step) <= 1e-9 * span + 1e-300).all(axis=1)
        stop = (small >= 2) | still | (~ok & (mu > 1e12)) | (s_new <= 0)

        mu = np.where(ok, mu * np.maximum(1 / 3, 1.0 - (2.0 * np.minimum(rho, 1.5) - 1.0) ** 3), mu * nu)
        nu = np.where(ok, 2.0, nu * 2.0)
        if ok.any():
            p = np.where(ok[:, None], trial, p)
            s = np.where(ok, s_new, s)
            r = np.where(ok[:, None], r_new, r)
            jac_ok = jac[ok]
            h[ok] = jac_ok @ jac_ok.transpose(0, 2, 1)
            g[ok] = (jac_ok @ r[ok][..., None])[..., 0]
        out_p[idx], out_s[idx] = p, s
        if stop.any():
            conv[idx[stop]] = True
            keep = ~stop
            if not keep.any():
                break
            idx, p, s, r, h, g, mu, nu, scale, small, lo, hi, span, y = (
                v[keep] for v in (idx, p, s, r, h, g, mu, nu, scale, small, lo, hi, span, y))
    return BatchFit(out_p, out_s, iters, conv)


class _OneThreadBlas:
    """Our threads already use every core; BLAS must not start its own.

    Fits can overlap: a pixel is fitted while a map is running. The first one sets the limit, the last
    one takes it away. If every fit put back what it had found, the limit could stay for ever.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._users = 0
        self._limit: Any = None

    def __enter__(self) -> None:
        with self._lock:
            if not self._users:
                try:
                    from threadpoolctl import threadpool_limits
                    self._limit = threadpool_limits(limits=1, user_api="blas")
                except Exception:  # pragma: no cover - threadpoolctl ships with scikit-learn
                    self._limit = None
            self._users += 1

    def __exit__(self, *_error) -> None:
        with self._lock:
            self._users -= 1
            if not self._users and self._limit is not None:
                self._limit.restore_original_limits()


_one_thread_blas = _OneThreadBlas()


def worker_count(tasks: int) -> int:
    return max(1, min(os.cpu_count() or 1, 12, tasks))


def _chunks(rows: np.ndarray, m: int, points: int) -> List[np.ndarray]:
    size = int(np.clip(_CHUNK_BYTES // (8 * m * max(points, 1)), 4, 64))
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def _on_every_core(work: Callable[[Any], Any], jobs: Sequence[Any],
                   cancelled: Optional[Callable[[], bool]] = None) -> Iterator[Any]:
    """What ``work`` makes of each job, in the order of the jobs; ``None`` once it is cancelled."""
    def run(job):
        if cancelled is not None and cancelled():
            return None
        with np.errstate(over="ignore", under="ignore"):            # every thread has its own
            return work(job)

    workers = worker_count(len(jobs))
    with _one_thread_blas:
        if workers == 1:
            yield from map(run, jobs)
            return
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="peak-fit")
        try:
            yield from pool.map(run, jobs)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)


def fit_batch(x: np.ndarray, spectra: np.ndarray, peak_shape: str,
              starts: Sequence[Union[np.ndarray, Callable[[np.ndarray], np.ndarray]]],
              lo: np.ndarray, hi: np.ndarray, *, linear: bool = True, max_iter: int = 200,
              progress: Optional[Callable[[float], None]] = None,
              cancelled: Optional[Callable[[], bool]] = None) -> BatchFit:
    """Fit every row of ``spectra`` from each of ``starts`` and keep the best.

    Each start, ``lo`` and ``hi`` have shape ``(B, m)``; a start can also be a function that
    gives the one of some rows. A row with a non-finite value comes back with ``ssr = inf``
    and NaN parameters: it was not fitted.
    """
    x = np.asarray(x, dtype=float)
    batch, m = lo.shape
    params = np.full((batch, m), np.nan)
    ssr = np.full(batch, np.inf)
    iters = np.zeros(batch, dtype=int)
    conv = np.zeros(batch, dtype=bool)
    good = np.flatnonzero(np.isfinite(spectra).all(axis=1))
    jobs = [(rows, start) for start in starts for rows in _chunks(good, m, len(x))]

    def run(job):
        rows, start = job
        y, low, high = spectra[rows], lo[rows], hi[rows]
        p0 = np.clip(start(rows) if callable(start) else start[rows], low, high)
        if linear:
            p0 = linear_start(x, y, peak_shape, p0, low, high)
        return solve(x, y, peak_shape, p0, low, high, max_iter=max_iter)

    def keep(job, res):
        rows = job[0]
        better = res.ssr < ssr[rows]
        won = rows[better]
        params[won], ssr[won] = res.params[better], res.ssr[better]
        conv[won] = res.converged[better]
        iters[rows] += res.iterations

    # Results are merged in job order, so ties between starts are always broken the same way:
    # same data in, same numbers out.
    with closing(_on_every_core(run, jobs, cancelled)) as results:
        for done, (job, res) in enumerate(zip(jobs, results), 1):
            if res is not None:
                keep(job, res)
            if progress is not None:
                progress(done / len(jobs))
    return BatchFit(params, ssr, iters, conv)


def snap_to_limits(x: np.ndarray, spectra: np.ndarray, peak_shape: str, fit: BatchFit,
                   lo: np.ndarray, hi: np.ndarray, *,
                   cancelled: Optional[Callable[[], bool]] = None) -> Tuple[BatchFit, np.ndarray]:
    """Put parameters that stopped a hair short of a limit exactly on it.

    An interior method approaches a limit without touching it: 385.9997 for a limit
    of 386, or 1e-25 counts for a peak that is not there (and an amplitude ratio of
    1e+27). Each parameter is moved only if the fit stays as good. Returns the fit
    and a ``(B, m)`` mask of parameters at a limit.
    """
    x = np.asarray(x, dtype=float)
    span = hi - lo
    params, ssr = fit.params.copy(), fit.ssr.copy()

    def snap(rows: np.ndarray) -> None:
        low, high, y = lo[rows], hi[rows], spectra[rows]
        p, best = params[rows], ssr[rows]

        def at_edge(tolerance):
            return np.where(p - low <= tolerance, low, np.where(high - p <= tolerance, high, p))

        p = at_edge(1e-9 * span[rows])          # indistinguishable from the limit
        near = at_edge(np.maximum(2e-3 * span[rows], 1e-12))
        for column in range(p.shape[1]):
            moved = np.flatnonzero(near[:, column] != p[:, column])
            if not len(moved):
                continue
            trial = p[moved]
            trial[:, column] = near[moved, column]
            r = evaluate(x, peak_shape, trial)[0] - y[moved]
            misfit = (r * r).sum(axis=1)
            accept = misfit <= fit.ssr[rows[moved]] * (1 + 1e-4) + 1e-300
            p[moved[accept]], best[moved[accept]] = trial[accept], misfit[accept]
        params[rows], ssr[rows] = p, best

    fitted = np.flatnonzero(np.isfinite(fit.ssr))
    list(_on_every_core(snap, _chunks(fitted, lo.shape[1], len(x)), cancelled))
    at_limit = np.isfinite(ssr)[:, None] & ((params <= lo) | (params >= hi)) & (span > 0)
    return fit._replace(params=params, ssr=ssr), at_limit


def spread_starts(lo: np.ndarray, hi: np.ndarray, peak_shape: str, count: int) -> List[np.ndarray]:
    """``count`` starting points that cover the box evenly, always the same ones.

    Additive-recurrence (Kronecker) low-discrepancy sequence; widths are spread
    on a logarithmic scale. Amplitudes and baseline come from ``linear_start``.
    """
    k = params_per_peak(peak_shape)
    m = lo.shape[-1]
    n = (m - 1) // k
    root = 2.0
    for _ in range(40):
        root = (1.0 + root) ** (1.0 / (2 * n + 1))
    alpha = root ** -np.arange(1.0, 2 * n + 1)
    out = []
    for i in range(1, count + 1):
        u = (0.5 + i * alpha) % 1.0
        p = 0.5 * (lo + hi)
        p[1:-1:k] = lo[1:-1:k] + u[:n] * (hi[1:-1:k] - lo[1:-1:k])
        w_lo, w_hi = np.maximum(lo[2:-1:k], 1e-6), np.maximum(hi[2:-1:k], 1e-6)
        p[2:-1:k] = w_lo * (w_hi / w_lo) ** u[n:]
        out.append(p)
    return out
