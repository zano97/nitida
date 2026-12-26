"""
Fit the same peaks in every pixel of a map.

1. The reference spectrum (the one on the Fit page) is fitted with exactly the
   function the Fit page uses.
2. Every pixel starts from that solution, inside limits that are the same for the
   whole map: the user's own, or a window around the reference peaks. So peak 1 is
   the same band everywhere.
3. Each pixel is then tried again from the solution of its best neighbour, which
   rescues the few that stopped in a poor local minimum.

A pixel that cannot be fitted is NaN and counted, never a made-up number.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core import peak_engine as engine
from core.fitting import (
    FitError, FitSpec, OutsideRange, Problem, Seed, SpectrumFit, build_problem, check_spectrum,
    fit_spectrum, keep_identity, noise_around, scale_fwhm,
)
from core.preprocess import Preprocessing, Processed, process, process_many
from core.spectra import SpectraIndex

# The FWHM of a pixel stays within this factor of the reference one.
FWHM_RATIO = 4.0
_BLOCK = 256


class Cancelled(Exception):
    """The job was superseded (another dataset, another analysis)."""


class MapFit(NamedTuple):
    results: Dict[str, pd.DataFrame]   # one pivot per parameter: rows y, columns x
    info: Dict[str, Any]               # how it was obtained, plain JSON
    failed: Dict[int, str]             # pixel -> why it has no result
    reference: SpectrumFit
    spectrum: Processed                # the one of that fit


def parameter_names(num_peaks: int, shape: str) -> List[str]:
    names = []
    for j in range(1, num_peaks + 1):
        names += [f"peak{j}_pos", f"peak{j}_amp", f"peak{j}_fwhm"]
        if engine.normalize_shape(shape) == "voigt":
            names.append(f"peak{j}_eta")
    return names


def ratio_expressions(num_peaks: int) -> Dict[str, str]:
    """The amplitude ratios every map comes with."""
    return {f"ratio_p{j}_p{k}": f"peak{j}_amp / peak{k}_amp"
            for j in range(1, num_peaks + 1) for k in range(j + 1, num_peaks + 1)}


def popt_to_text(popt) -> str:
    return ",".join(repr(float(v)) for v in popt)


def fit_map(index: SpectraIndex, spec: FitSpec, prep: Preprocessing, reference_pixel: int, *,
            use_neighbours: bool = True,
            progress: Optional[Callable[[float], None]] = None,
            cancelled: Optional[Callable[[], bool]] = None) -> MapFit:
    """Fit every pixel of ``index``. Raises ``FitError`` if the reference cannot be fitted."""
    began = time.perf_counter()
    report = progress or (lambda _fraction: None)

    def check() -> None:
        if cancelled is not None and cancelled():
            raise Cancelled()

    spectrum = process(*index.spectrum(reference_pixel), prep)
    try:
        reference = fit_spectrum(spectrum.shift, spectrum.intensity, spec)
    except OutsideRange:
        raise                           # another pixel would not help
    except FitError as exc:
        x, y = index.coords(reference_pixel)
        raise FitError(f"The reference spectrum at ({x:g}, {y:g}) could not be fitted. {exc} "
                       f"Use another pixel as the sample, or change the peaks.") from exc
    anchors = _anchors(reference)
    report(0.03)
    check()

    total, m = len(index), len(reference.params)
    free = int((reference.hi > reference.lo).sum())
    params = np.full((total, m), np.nan)
    ssr = np.full(total, np.inf)
    points = np.zeros(total, dtype=int)
    variance = np.full(total, np.nan)
    noise = np.full(total, np.nan)
    at_limit = np.zeros((total, m), dtype=bool)
    off_scale = np.zeros((total, spec.num_peaks), dtype=bool)
    converged = np.zeros(total, dtype=bool)
    failed: Dict[int, str] = {}

    groups = index.groups()
    blocks: List[Tuple[int, np.ndarray]] = []
    for g, group in enumerate(groups):
        blocks += [(g, np.arange(a, min(a + _BLOCK, len(group.pixels))))
                   for a in range(0, len(group.pixels), _BLOCK)]

    def prepare(block):
        g, rows = block
        return process_many(groups[g].shift, groups[g].intensity[rows], prep, cancelled)

    work: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Problem]] = []   # x, Y, pixels, limits
    parts: Dict[int, List[np.ndarray]] = {}
    axes: Dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=engine.worker_count(len(blocks))) as pool:
        for done, ((g, rows), (x, spectra, bad)) in enumerate(zip(blocks, pool.map(prepare, blocks)), 1):
            check()
            axes[g] = x
            parts.setdefault(g, []).append(spectra)
            for row, reason in bad.items():
                failed[int(groups[g].pixels[rows[row]])] = reason
            report(0.03 + 0.27 * done / len(blocks))
    for g, group in enumerate(groups):
        x, spectra = axes[g], np.vstack(parts.pop(g))
        try:
            check_spectrum(x, np.arange(len(x), dtype=float), spec)
            problem = build_problem(x, spec, anchors, fwhm_ratio=FWHM_RATIO)
        except FitError as exc:
            failed.update({int(p): str(exc) for p in group.pixels})
            continue
        with np.errstate(invalid="ignore"):
            flat = ~(np.ptp(spectra, axis=1) > 0)
        for row in np.flatnonzero(flat):
            failed.setdefault(int(group.pixels[row]), "the spectrum is flat")
        spectra[flat] = np.nan
        work.append((x, spectra, group.pixels, problem))

    # Every pixel from the reference solution; the enhanced engine also from
    # narrower and wider peaks.
    factors = (1.0, 0.5, 2.0) if spec.enhanced else (1.0,)
    stage = _Stage(report, 0.30, 0.80 if use_neighbours else 0.97, len(work))
    boxes = []
    for x, spectra, pixels, problem in work:
        lo, hi = problem.box(spectra)
        boxes.append((lo, hi))
        start = np.repeat(problem.start[None], len(pixels), axis=0)
        fit = engine.fit_batch(x, spectra, spec.shape, [scale_fwhm(start, spec.shape, f) for f in factors],
                               lo, hi, progress=stage, cancelled=cancelled)
        check()
        params[pixels], ssr[pixels], converged[pixels] = fit.params, fit.ssr, fit.converged
        stage.next()

    if use_neighbours and index.is_grid:
        neighbours = _neighbours(index)
        stage = _Stage(report, 0.80, 0.97, 2 * len(work))
        for _sweep in range(2):
            previous, previous_ssr = params.copy(), ssr.copy()
            for (x, spectra, pixels, _problem), (lo, hi) in zip(work, boxes):
                _try_neighbours(x, spectra, pixels, spec.shape, lo, hi, neighbours[pixels],
                                previous, previous_ssr, params, ssr, converged, stage, cancelled)
                check()
                stage.next()

    for (x, spectra, pixels, problem), (lo, hi) in zip(work, boxes):
        fit = engine.BatchFit(params[pixels], ssr[pixels], np.zeros(len(pixels), dtype=int), converged[pixels])
        fit, _mask = engine.snap_to_limits(x, spectra, spec.shape, fit, lo, hi, cancelled=cancelled)
        check()
        done = np.isfinite(fit.ssr)
        values = fit.params.copy()
        values[done] = keep_identity(problem, values[done], lo[done], hi[done], problem.start)
        params[pixels], ssr[pixels] = values, fit.ssr
        at_limit[pixels] = done[:, None] & (hi > lo) & ((values <= lo) | (values >= hi))
        off_scale[pixels] = done[:, None] & (np.isnan(problem.hi) & (values >= hi))[:, :-1:engine.params_per_peak(spec.shape)]
        points[pixels] = len(x)
        with np.errstate(invalid="ignore"):
            for a in range(0, len(pixels), _BLOCK):
                rows, some = pixels[a:a + _BLOCK], spectra[a:a + _BLOCK]
                variance[rows] = ((some - some.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
                noise[rows] = noise_around(some, engine.evaluate(x, spec.shape, params[rows])[0], free)

    ok = np.isfinite(ssr)
    for pixel in np.flatnonzero(~ok):
        failed.setdefault(int(pixel), "the fit did not produce a result")
    if not ok.any():
        reason = next(iter(failed.values()), "no spectrum could be fitted")
        raise FitError(f"No pixel of the map could be fitted: {reason}")
    params[~ok] = np.nan
    noise[~ok] = np.nan

    results = _pivots(index, spec, params, ssr, variance, points, free, noise, ok)
    report(1.0)
    info = _describe(index, spec, prep, reference, reference_pixel, params, ssr, variance, ok,
                     at_limit, off_scale, failed, work, use_neighbours and index.is_grid)
    info["anchors"] = [list(anchor) for anchor in anchors]
    info["seconds"] = round(time.perf_counter() - began, 2)
    return MapFit(results, info, failed, reference, spectrum)


class _Stage:
    """Turns the 0..1 of each step into its share of the progress bar."""

    def __init__(self, report, start: float, end: float, steps: int):
        self.report, self.start, self.width = report, start, (end - start) / max(steps, 1)

    def __call__(self, fraction: float) -> None:
        self.report(self.start + self.width * fraction)

    def next(self) -> None:
        self.start += self.width


def pixel_limits(spectrum: Processed, spec: FitSpec, anchors: Sequence[Seed]) -> Tuple[np.ndarray, np.ndarray]:
    """``(lo, hi)`` that a map had for this spectrum. The automatic limits depend on its points and on its heights."""
    lo, hi = build_problem(spectrum.shift, spec, anchors, fwhm_ratio=FWHM_RATIO).box(spectrum.intensity[None])
    return lo[0], hi[0]


def _anchors(reference: SpectrumFit) -> List[Seed]:
    """Where each peak is looked for in the map: where the reference fit found it, or
    where it started if the reference shows no clear band there."""
    out = []
    for peak, seed in zip(reference.peaks(), reference.seeds):
        user = peak["limits"]["position"]["user"]
        lost = not peak["above_noise"] or ("position" in peak["at_limit"] and not user)
        eta = peak["eta"] if 0.02 < peak["eta"] < 0.98 else 0.5
        out.append(Seed(seed.position, seed.fwhm, 0.5) if lost
                   else Seed(peak["position"], peak["fwhm"], eta))
    return out


def _neighbours(index: SpectraIndex) -> np.ndarray:
    """(P, 4) pixel numbers left, right, below and above; -1 where there is none."""
    grid = np.full((len(index.xs) + 2, len(index.ys) + 2), -1)
    grid[index.ix + 1, index.iy + 1] = np.arange(len(index))
    return np.column_stack([grid[index.ix + 1 + dx, index.iy + 1 + dy]
                            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))])


def _try_neighbours(x, spectra, pixels, shape, lo, hi, neighbours, previous, previous_ssr,
                    params, ssr, converged, progress, cancelled) -> None:
    """Refit from the neighbour whose peaks describe this pixel best; keep it if better."""
    rows = np.flatnonzero(np.isfinite(ssr[pixels]))
    if not len(rows):
        return
    y, low, high = spectra[rows], lo[rows], hi[rows]

    def from_the_best(some: np.ndarray) -> np.ndarray:
        best = np.full(len(some), np.inf)
        start = params[pixels[rows[some]]]
        for source in neighbours[rows[some]].T:
            usable = (source >= 0) & np.isfinite(previous_ssr[source])
            if not usable.any():
                continue
            mine = some[usable]
            guess = np.clip(previous[source[usable]], low[mine], high[mine])
            guess = engine.linear_start(x, y[mine], shape, guess, low[mine], high[mine])
            misfit = ((engine.evaluate(x, shape, guess)[0] - y[mine]) ** 2).sum(axis=1)
            better = misfit < best[usable]
            where = np.flatnonzero(usable)[better]
            best[where], start[where] = misfit[better], guess[better]
        return start

    fit = engine.fit_batch(x, y, shape, [from_the_best], low, high, linear=False,
                           progress=progress, cancelled=cancelled)
    better = fit.ssr < ssr[pixels[rows]] * (1.0 - 1e-6)
    won = pixels[rows[better]]
    params[won], ssr[won], converged[won] = fit.params[better], fit.ssr[better], fit.converged[better]


def _pivots(index: SpectraIndex, spec: FitSpec, params, ssr, variance, points, free, noise,
            ok) -> Dict[str, pd.DataFrame]:
    ys, xs = pd.Index(index.ys, name="y"), pd.Index(index.xs, name="x")

    def pivot(values, dtype=float) -> pd.DataFrame:
        cells = np.full((len(ys), len(xs)), np.nan, dtype=dtype)
        cells[index.iy, index.ix] = values
        return pd.DataFrame(cells, index=ys, columns=xs)

    k = engine.params_per_peak(spec.shape)
    out: Dict[str, pd.DataFrame] = {}
    for j in range(spec.num_peaks):
        out[f"peak{j + 1}_pos"] = pivot(params[:, k * j + 1])
        out[f"peak{j + 1}_amp"] = pivot(params[:, k * j])
        out[f"peak{j + 1}_fwhm"] = pivot(params[:, k * j + 2])
        if k == 4:
            out[f"peak{j + 1}_eta"] = pivot(params[:, k * j + 3])
    with np.errstate(divide="ignore", invalid="ignore"):
        redchi = np.where(ok, ssr / np.maximum(points - free, 1), np.nan)
        out["fit_redchi"] = pivot(redchi)
        out["r_squared"] = pivot(np.where(ok, 1.0 - ssr / variance, np.nan))
        out["noise"] = pivot(noise)
        for j in range(spec.num_peaks):
            for i in range(j + 1, spec.num_peaks):
                ratio = params[:, k * j] / params[:, k * i]
                out[f"ratio_p{j + 1}_p{i + 1}"] = pivot(np.where(np.isfinite(ratio), ratio, np.nan))
    popt = engine.params_to_popt(spec.shape, params)
    text = np.empty(len(index), dtype=object)
    text[:] = [popt_to_text(row) if fine else np.nan for row, fine in zip(popt, ok)]
    out["popt_json"] = pivot(text, dtype=object)
    return out


def _describe(index, spec, prep, reference, reference_pixel, params, ssr, variance, ok,
              at_limit, off_scale, failed, work, neighbours) -> Dict[str, Any]:
    """Everything needed to repeat the analysis, for the export and the screen."""
    k = engine.params_per_peak(spec.shape)
    names = ("amplitude", "position", "fwhm")
    limits = []
    if work:
        problem = work[0][3]
        for j in range(spec.num_peaks):
            # A height of 0 is no limit to widen: there is no such peak in this pixel, wherever its position and FWHM stopped.
            nowhere = params[:, k * j] == 0
            entry = {}
            for i, name in enumerate(names):
                a = k * j + i
                low, high = float(problem.lo[a]), float(problem.hi[a])
                entry[name] = {
                    "min": 0.0 if np.isnan(low) else low,
                    # An open height limit scales with each spectrum.
                    "max": None if np.isnan(high) else high,
                    "user": bool(problem.user[a]),
                    "pixels_at_limit": int((at_limit[:, a] & ~nowhere).sum()),
                }
            # Of those at a limit, so many at the highest value that any fit allows: a spike between two points.
            entry["amplitude"].update(pixels_at_zero=int(nowhere.sum()), pixels_off_scale=int(off_scale[:, j].sum()))
            limits.append(entry)
    x, y = index.coords(reference_pixel)
    warnings = list(reference.warnings)
    if reference.stats["r_squared"] < 0.7:
        warnings.insert(0, (
            f"The reference spectrum at ({x:g}, {y:g}) is poorly described by these peaks "
            f"(R² = {reference.stats['r_squared']:z.2f}). Pick a pixel with a clear signal as the "
            f"sample, or add the missing peaks, and run the map again."))
    return {
        "spec": spec.to_json(),
        "engine": ("Enhanced: three starts per pixel" if spec.enhanced else "Standard: one start per pixel")
                  + (", then the best neighbour's solution" if neighbours else ""),
        "use_neighbours": bool(neighbours),
        "preprocessing": prep.describe(),
        "reference": {
            "x": x, "y": y, "r_squared": reference.stats["r_squared"],
            "start": [{"position": s.position, "width": s.fwhm} for s in reference.seeds],
            "start_source": "peak table" if spec.seeds else "detected automatically",
            "peaks": [{key: peak[key] for key in ("index", "position", "amplitude", "fwhm", "eta")}
                      for peak in reference.peaks()],
        },
        "limits": limits,
        "baseline_at_limit": int(at_limit[:, -1].sum()),
        "warnings": warnings,
        **quality(index, np.where(ok, 1.0 - ssr / variance, np.nan), failed),
    }


def quality(index: SpectraIndex, r_squared: np.ndarray, failed: Dict[int, str]) -> Dict[str, Any]:
    """How the map came out, from the R² of each pixel (NaN = no result)."""
    fitted = r_squared[np.isfinite(r_squared)]
    reasons: Dict[str, int] = {}
    for reason in failed.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "pixels": len(index),
        "pixels_fitted": len(fitted),
        "pixels_failed": len(index) - len(fitted),
        "failure_reasons": reasons,
        "failed_pixels": [list(index.coords(p)) for p in sorted(failed)][:1000],
        "r_squared_median": float(np.median(fitted)) if len(fitted) else None,
        "r_squared_min": float(np.min(fitted)) if len(fitted) else None,
    }
