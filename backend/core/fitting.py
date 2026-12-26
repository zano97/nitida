"""
Peak fitting: what is fitted, within which limits, and the single-spectrum fit.

Three peak shapes: Lorentzian, Gaussian and pseudo-Voigt. Stored results use the
``popt`` layout, 4 numbers per peak plus one global baseline (``4N + 1``):

    [amplitude, centre, width, extra] x N + [baseline]

    shape       width             extra
    lorentzian  gamma (HWHM)      0
    gaussian    sigma             0
    voigt       FWHM              eta, the Lorentzian fraction (0..1)

Amplitudes are peak heights. Everything a USER sees or types is a FWHM, whatever
the shape: use ``compute_fwhm`` / ``eta_for_shape`` to read a stored result.

A fit has two parts. ``Problem`` decides the limits of every parameter: they are
the user's own ("rigid constraints") or automatic ones that keep each peak near
the position it was given, on its own side of its neighbours. The solvers then
work strictly inside those limits (see ``core/peak_engine.py``).
"""

from __future__ import annotations

import importlib.util
import logging
import math
import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from core import peak_engine as engine
from core.background import SNIP_background

logger = logging.getLogger(__name__)

# lmfit takes a fifth of a second to import (it pulls matplotlib): only when used.
LMFIT_AVAILABLE = importlib.util.find_spec("lmfit") is not None


# ---------------------------------------------------------------------------
# Peak shapes
# ---------------------------------------------------------------------------

def lorentzian(x: np.ndarray, a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    """Lorentzian of height ``a``; ``c`` is the HWHM."""
    return a / (1 + ((x - b) / c) ** 2) + d


def gaussian(x: np.ndarray, a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    """Gaussian of height ``a``; ``c`` is sigma."""
    c_safe = c if abs(c) > 1e-12 else 1e-12
    return a * np.exp(-((x - b) ** 2) / (2.0 * c_safe ** 2)) + d


def pseudo_voigt(x: np.ndarray, a: float, b: float, fwhm: float, eta: float) -> np.ndarray:
    """``eta * L + (1 - eta) * G`` with one FWHM; the height is ``a`` for any eta."""
    w = fwhm if abs(fwhm) > 1e-12 else 1e-12
    eta = float(np.clip(eta, 0.0, 1.0))
    sigma = w / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return eta * lorentzian(x, a, b, w / 2.0) + (1.0 - eta) * gaussian(x, a, b, sigma)


def _single_peak(x: np.ndarray, peak_shape: str,
                 amp: float, center: float, c: float, d: float) -> np.ndarray:
    """One peak without the global baseline, from its four popt numbers."""
    shape = engine.normalize_shape(peak_shape)
    if shape == "gaussian":
        return gaussian(x, amp, center, c)
    if shape == "voigt":
        return pseudo_voigt(x, amp, center, c, d)
    return lorentzian(x, amp, center, c)


def multi_peak(x: np.ndarray, peak_shape: str, *params) -> np.ndarray:
    """Sum of the peaks of a popt (``4N + 1`` numbers) plus its baseline."""
    result = np.zeros_like(x, dtype=float) + float(params[-1])
    for i in range((len(params) - 1) // 4):
        result = result + _single_peak(x, peak_shape, *(float(v) for v in params[4 * i:4 * i + 4]))
    return result


def compute_fwhm(peak_shape: str, c: float, d: float = 0.0) -> float:
    """FWHM (cm^-1) from the width slot of a popt."""
    return float(engine.slot_to_fwhm(peak_shape, float(c)))


def eta_for_shape(peak_shape: str, d_slot: float) -> float:
    """Lorentzian fraction: 1 for a Lorentzian, 0 for a Gaussian, fitted for a Voigt."""
    shape = engine.normalize_shape(peak_shape)
    if shape == "voigt":
        return float(np.clip(d_slot, 0.0, 1.0))
    return 1.0 if shape == "lorentzian" else 0.0


def peak_area(peak_shape: str, amplitude: float, fwhm: float, eta: float) -> float:
    """Integral of one peak over all shifts."""
    lorentz = math.pi * fwhm / 2.0
    gauss = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0))) * math.sqrt(2.0 * math.pi)
    return amplitude * (eta * lorentz + (1.0 - eta) * gauss)


# ---------------------------------------------------------------------------
# What the user asks for
# ---------------------------------------------------------------------------

class FitError(ValueError):
    """The request cannot be fitted; the message is written for the user."""


class OutsideRange(FitError):
    """Peaks where nothing is fitted: no spectrum of this range can have them."""


class Seed(NamedTuple):
    """Where a peak starts. The height is not needed: it is computed."""
    position: float
    fwhm: float
    eta: float = 0.5


MAX_PEAKS = 30
Limit = Tuple[Optional[float], Optional[float]]     # (min, max); None: that end is open
_LIMIT_NAMES = {"amplitude": "amplitude", "position": "position", "width": "FWHM"}


class FitSpec(NamedTuple):
    num_peaks: int
    shape: str = "lorentzian"
    method: str = "lmfit"                       # "lmfit" (enhanced) | "curve_fit" (standard)
    seeds: Tuple[Seed, ...] = ()                # empty: find the peaks in the spectrum
    limits: Tuple[Dict[str, Limit], ...] = ()   # the user's own, per peak
    max_shift: Optional[float] = None           # +- cm^-1 around the start; None = automatic
    labels: Tuple[Optional[str], ...] = ()

    @property
    def enhanced(self) -> bool:
        return self.method == "lmfit" and LMFIT_AVAILABLE

    def user_limit(self, peak: int, name: str, low: float, high: float) -> Optional[Tuple[float, float]]:
        """The user's own limits, ``low`` / ``high`` standing in for an open end."""
        own = self.limits[peak].get(name) if peak < len(self.limits) else None
        if own is None:
            return None
        return low if own[0] is None else own[0], high if own[1] is None else own[1]

    def to_json(self) -> Dict[str, Any]:
        return {
            "num_peaks": self.num_peaks,
            "peak_shape": self.shape,
            "method": self.method,
            "peaks": [{"position": s.position, "width": s.fwhm} for s in self.seeds],
            "labels": list(self.labels),
            "use_rigid_constraints": any(self.limits),
            "rigid_constraints": {str(i): {k: list(v) for k, v in lim.items()}
                                  for i, lim in enumerate(self.limits) if lim},
            "max_shift": self.max_shift,
        }


def _number(value, what: str) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise FitError(f"{what} is not a number: {value!r}.") from None
    if not math.isfinite(number):
        raise FitError(f"{what} is not a number: {value!r}.")
    return number


def parse_limits(raw, num_peaks: int) -> Tuple[Dict[str, Limit], ...]:
    """The user's limits, one dict per peak: ``{"position": (lo, hi), ...}``.

    ``raw`` maps the peak number, counted from 0 (JSON makes it a string), to
    ``{"amplitude" | "position" | "width": [min, max]}``; the width is a FWHM. A missing
    entry leaves that quantity automatic, a ``null`` leaves that end open. Limits that
    cannot be satisfied are refused here with a clear message: silently repairing them
    is how "rigid" constraints ended up not being rigid.
    """
    out: List[Dict[str, Limit]] = [{} for _ in range(num_peaks)]
    for key, entry in (raw or {}).items():
        try:
            peak = int(key)
        except (TypeError, ValueError):
            continue
        if not 0 <= peak < num_peaks or not isinstance(entry, dict):
            continue
        for name, label in _LIMIT_NAMES.items():
            pair = entry.get(name)
            if pair is None:
                continue
            what = f"Peak {peak + 1}: the {label} limit"
            if isinstance(pair, dict):
                pair = (pair.get("min"), pair.get("max"))
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise FitError(f"{what} needs a minimum and a maximum.")
            low, high = _number(pair[0], what), _number(pair[1], what)
            if low is None and high is None:
                continue
            if low is not None and high is not None and low > high:
                raise FitError(
                    f"Peak {peak + 1}: the minimum {label} ({low:g}) is larger than "
                    f"the maximum ({high:g})."
                )
            if name == "width" and high is not None and high <= 0:
                raise FitError(f"Peak {peak + 1}: the FWHM limits must be positive.")
            out[peak][name] = (low, high)
    return tuple(out)


def make_spec(num_peaks: int, method: str = "lmfit", peak_shape: str = "lorentzian",
              peaks: Optional[Sequence[Any]] = None, initial_params: Optional[Sequence[float]] = None,
              use_rigid_constraints: bool = False, rigid_constraints: Optional[Dict] = None,
              max_shift: Optional[float] = None) -> FitSpec:
    """Validate a fit request. ``peaks`` have ``position``, ``width`` (FWHM) and a
    label; ``initial_params`` is a stored popt. Without either, peaks are detected."""
    shape = engine.normalize_shape(peak_shape)
    seeds: List[Seed] = []
    labels: Tuple[Optional[str], ...] = ()
    if initial_params is not None and len(initial_params):
        try:
            vector = engine.popt_to_params(shape, initial_params)
        except ValueError as exc:
            raise FitError(f"The starting parameters are not valid: {exc}") from None
        k = engine.params_per_peak(shape)
        for quad in vector[:-1].reshape(-1, k):
            eta = float(quad[3]) if k == 4 and 0.0 < quad[3] < 1.0 else 0.5
            seeds.append(Seed(float(quad[1]), float(quad[2]), eta))
    elif peaks:
        read = (lambda p, name: p.get(name)) if isinstance(peaks[0], dict) else (
            lambda p, name: getattr(p, name, None))
        for i, peak in enumerate(peaks, 1):
            position = _number(read(peak, "position"), f"Peak {i}: the position")
            if position is None:
                raise FitError(f"Peak {i} has no position.")
            fwhm = _number(read(peak, "width"), f"Peak {i}: the FWHM")
            seeds.append(Seed(position, fwhm if fwhm and fwhm > 0 else 10.0))
        labels = tuple(read(p, "assignment") for p in peaks)
    count = len(seeds) or int(num_peaks or 0)
    if count < 1:
        raise FitError("Choose at least one peak to fit.")
    if count > MAX_PEAKS:
        raise FitError(f"At most {MAX_PEAKS} peaks can be fitted together.")
    for i, seed in enumerate(seeds, 1):
        if not (math.isfinite(seed.position) and math.isfinite(seed.fwhm)):
            raise FitError(f"Peak {i}: the starting position or FWHM is not a number.")
    shift = _number(max_shift, "The maximum peak shift")
    if shift is not None and shift < 0:
        raise FitError("The maximum peak shift cannot be negative.")
    return FitSpec(
        num_peaks=count, shape=shape,
        method="curve_fit" if str(getattr(method, "value", method)) == "curve_fit" else "lmfit",
        seeds=tuple(seeds),
        limits=parse_limits(rigid_constraints, count) if use_rigid_constraints else (),
        max_shift=shift, labels=labels,
    )


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------

# Two neighbours closer than this fraction of their mean FWHM are one unresolved
# band: no wall can separate them in a meaningful way.
_UNRESOLVED = 0.6
_NOT_ALLOWED = 1e12     # cost of a peak outside the limits of a number
_ROUNDING = 0.01        # the page shows and sends positions with two decimals: one at the very edge may be this far outside


def default_max_shift(fwhm: float) -> float:
    """How far a peak may move when the user gave no number."""
    return float(np.clip(fwhm, 20.0, 50.0))


class Problem(NamedTuple):
    """Limits shared by every spectrum on the same shift axis.

    ``lo`` / ``hi`` follow the internal vector of ``peak_engine``. NaN means "depends
    on the spectrum" (automatic amplitude and baseline limits): ``box`` fills them.
    """
    shape: str
    start: np.ndarray       # (m,) positions and FWHMs to start from
    lo: np.ndarray          # (m,)
    hi: np.ndarray          # (m,)
    user: np.ndarray        # (m,) bool: limit set by the user
    walls: np.ndarray       # (N, 2) automatic limits towards the neighbours, +-inf = none
    groups: Tuple[Tuple[int, ...], ...]   # peaks that can change places: their limits overlap

    @property
    def num_peaks(self) -> int:
        return (len(self.lo) - 1) // engine.params_per_peak(self.shape)

    def box(self, spectra: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)``, one row per spectrum."""
        k = engine.params_per_peak(self.shape)
        low = spectra.min(axis=1)
        span = spectra.max(axis=1) - low
        lo = np.repeat(self.lo[None], len(spectra), axis=0)
        hi = np.repeat(self.hi[None], len(spectra), axis=0)
        amp = np.zeros(len(self.lo), dtype=bool)
        amp[0:-1:k] = True
        lo[:, amp & np.isnan(self.lo)] = 0.0
        tall = amp & np.isnan(self.hi)
        hi[:, tall] = highest_peak(span[:, None], lo[:, tall])
        lo[:, -1], hi[:, -1] = lowest_baseline(low, span), low + span
        return lo, hi


def highest_peak(span, lowest=0.0):
    """The automatic upper limit of a height in a spectrum that covers ``span``."""
    return np.maximum(5.0 * span, 2.0 * lowest)


def lowest_baseline(low, span):
    """The lower limit of the baseline in a spectrum that begins at ``low`` and covers ``span``.

    Too many peaks in a narrow crop push it down to here: a wide one and the baseline can take
    each other's place. With twice as much room the fit is as good (R² 0.9948 and 0.9952), the
    heights of the wide peaks change by 80 to 110 % and those of the narrow ones by 1 to 2 %.
    """
    return low - 0.5 * span


def _measured_around(x: np.ndarray, position: float, gap: float) -> Optional[Tuple[float, float]]:
    """Ends of the part of the axis without holes wider than ``gap`` that contains
    ``position``; None when it lies in a hole."""
    holes = np.flatnonzero(np.diff(x) > gap)
    for first, last in zip(np.append(0, holes + 1), np.append(holes, len(x) - 1)):
        if x[first] <= position <= x[last]:
            return float(x[first]), float(x[last])
    return None


def _overlapping(lo: np.ndarray, hi: np.ndarray) -> Tuple[Tuple[int, ...], ...]:
    """Groups of intervals that overlap, directly or through others."""
    groups: List[List[int]] = []
    reach = -np.inf
    for i in np.argsort(lo, kind="stable"):
        if lo[i] < reach - 1e-9:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
        reach = max(reach, hi[i])
    return tuple(tuple(sorted(group)) for group in groups if len(group) > 1)


def _text(limit: Limit) -> str:
    low, high = limit
    return f"above {low:g}" if high is None else f"below {high:g}" if low is None else f"{low:g} to {high:g}"


def build_problem(x: np.ndarray, spec: FitSpec, seeds: Sequence[Seed],
                  centres: Optional[Sequence[float]] = None, *,
                  fwhm_ratio: Optional[float] = None) -> Problem:
    """Limits for peaks that start at ``seeds``.

    A peak may move by ``max_shift`` around its start and stays on its own side of
    the midpoint to each neighbour, so two peaks can never swap. ``centres`` moves
    only those midpoints (see ``fit_spectrum``). ``fwhm_ratio`` ties the FWHM to the
    start (maps: a factor of 4 around the reference fit).
    """
    n, k = len(seeds), engine.params_per_peak(spec.shape)
    x_min, x_max = float(x[0]), float(x[-1])
    step = float(np.median(np.diff(x)))
    m = k * n + 1
    start = np.zeros(m)
    lo, hi = np.full(m, np.nan), np.full(m, np.nan)
    user = np.zeros(m, dtype=bool)
    walls = np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)])

    position = np.array([s.position for s in seeds], dtype=float)
    fwhm = np.array([s.fwhm for s in seeds], dtype=float)
    centre = position.copy() if centres is None else np.asarray(centres, dtype=float).copy()
    outside = []
    for i in range(n):
        limit = spec.user_limit(i, "position", x_min, x_max)
        low, high = limit or (position[i], position[i])
        # A crop ends between two points: a peak that starts after the last one is still in it, and begins there.
        margin = _ROUNDING if limit else 1.5 * step
        if high < x_min - margin or low > x_max + margin:
            outside.append(f"{i + 1} ({_text(spec.limits[i]['position']) if limit else f'{position[i]:g}'} cm⁻¹)")
        else:
            if limit:
                position[i], centre[i] = np.clip((position[i], centre[i]), low, high)
            position[i], centre[i] = np.clip((position[i], centre[i]), x_min, x_max)
    if outside:
        # All of them at once: whoever crops a spectrum with ten peaks should not find them one by one.
        which, are, them = (f"Peak {outside[0]}", "is", "it") if len(outside) == 1 else (
            f"Peaks {', '.join(outside[:-1])} and {outside[-1]}", "are", "them")
        raise OutsideRange(f"{which} {are} outside the part of the spectrum that is fitted, {x_min:z.0f} to {x_max:z.0f} cm⁻¹. "
                           f"Leave {them} out, move {them} or change the crop.")

    # Neighbours, in order of position: a wall half way, or one shared window.
    order = [int(i) for i in np.argsort(centre, kind="stable")]
    groups: List[List[int]] = [[order[0]]]
    for a, b in zip(order, order[1:]):
        if centre[b] - centre[a] < _UNRESOLVED * 0.5 * (fwhm[a] + fwhm[b]):
            groups[-1].append(b)
        else:
            groups.append([b])
    for left, right in zip(groups, groups[1:]):
        wall = 0.5 * (centre[left[-1]] + centre[right[0]])
        walls[left, 1] = wall
        walls[right, 0] = wall

    for i in range(n):
        a, p, w = k * i, k * i + 1, k * i + 2
        limit = spec.user_limit(i, "amplitude", np.nan, np.nan)
        if limit is not None:
            lo[a], hi[a], user[a] = *limit, True
            if hi[a] < 0 and np.isnan(lo[a]):
                raise FitError(f"Peak {i + 1}: a negative maximum amplitude needs a minimum too.")
        limit = spec.user_limit(i, "position", x_min, x_max)
        if limit is not None:
            lo[p], hi[p] = np.clip(limit, x_min, x_max)
            user[p] = True
            walls[i] = -np.inf, np.inf
        else:
            reach = default_max_shift(fwhm[i]) if spec.max_shift is None else spec.max_shift
            lo[p] = max(position[i] - reach, x_min, min(walls[i, 0], position[i] + reach))
            hi[p] = min(position[i] + reach, x_max, max(walls[i, 1], position[i] - reach))
        measured = _measured_around(x, position[i], max(4.0 * step, fwhm[i]))
        if measured is None:
            raise FitError(
                f"Peak {i + 1} ({position[i]:g} cm⁻¹) lies in a gap of the spectrum, where "
                f"nothing was measured. Move it or remove it."
            )
        lo[p], hi[p] = max(lo[p], measured[0]), min(hi[p], measured[1])
        widest = max(min(max(40.0, 6.0 * fwhm[i]), x_max - x_min), 4.0 * step)
        limit = spec.user_limit(i, "width", 0.0, np.inf)
        if limit is not None:
            lo[w] = max(limit[0], 1e-3)
            hi[w] = max(limit[1], 1e-3) if np.isfinite(limit[1]) else max(widest, 2.0 * lo[w])
            user[w] = True
        else:
            lo[w], hi[w] = 2.0 * step, widest
            if fwhm_ratio is not None:
                lo[w] = float(np.clip(fwhm[i] / fwhm_ratio, 2.0 * step, widest / 2.0))
                hi[w] = float(np.clip(fwhm[i] * fwhm_ratio, 2.0 * lo[w], widest))
        start[p] = np.clip(position[i], lo[p], hi[p])
        start[w] = np.clip(fwhm[i], lo[w], hi[w])
        if k == 4:
            lo[a + 3], hi[a + 3] = 0.0, 1.0
            start[a + 3] = seeds[i].eta

    # Two peaks that start in the same place with the same width would stay
    # identical for ever: pull them slightly apart.
    for group in (g for g in groups if len(g) > 1):
        ps = [k * i + 1 for i in group]
        if np.ptp(start[ps]) < 0.1 * fwhm[list(group)].mean():
            offset = (np.arange(len(group)) - 0.5 * (len(group) - 1)) * 0.3 * fwhm[list(group)].mean()
            start[ps] = np.clip(start[ps].mean() + offset, lo[ps], hi[ps])
    return Problem(spec.shape, start, lo, hi, user, walls, _overlapping(lo[1:-1:k], hi[1:-1:k]))


def keep_identity(problem: Problem, params: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                  reference: np.ndarray) -> np.ndarray:
    """Give peaks that can change places back their own number.

    Peaks whose position limits overlap can come out in any order. Each solution is
    matched to ``reference`` by position and FWHM, among the orders every limit allows.
    """
    if not problem.groups:
        return params
    from scipy.optimize import linear_sum_assignment
    k = engine.params_per_peak(problem.shape)
    out = params.copy()
    for group in problem.groups:
        slots = np.array([[k * i + j for j in range(k)] for i in group])
        ref = reference[slots[:, 1:3]]
        for rows in np.array_split(np.arange(len(params)), len(params) // 512 + 1):
            # cost[row, i, j]: how badly the peak found in place j suits number i.
            found = params[rows][:, slots]
            candidate = found[:, None]
            cost = ((candidate[..., 1] - ref[:, None, 0]) / ref[:, 1].mean()) ** 2
            cost = cost + np.log(np.maximum(candidate[..., 2], 1e-9) / ref[:, None, 1]) ** 2
            low, high = lo[rows][:, slots][:, :, None], hi[rows][:, slots][:, :, None]
            cost[~((candidate >= low) & (candidate <= high)).all(axis=-1)] = _NOT_ALLOWED
            swapped = (cost.argmin(axis=2) != np.arange(len(group))).any(axis=1)
            for row in np.flatnonzero(swapped):
                number, place = linear_sum_assignment(cost[row])
                if cost[row][number, place].max() < _NOT_ALLOWED:
                    out[rows[row]][slots[number]] = found[row, place]
    return out


# ---------------------------------------------------------------------------
# One spectrum
# ---------------------------------------------------------------------------

class SpectrumFit(NamedTuple):
    spec: FitSpec
    seeds: Tuple[Seed, ...]
    params: np.ndarray       # internal vector, see peak_engine
    popt: np.ndarray         # stored layout, 4N + 1
    stderr: np.ndarray       # (m,), NaN where it has no meaning (fixed, at a limit)
    lo: np.ndarray
    hi: np.ndarray
    user: np.ndarray
    at_limit: np.ndarray
    noise: float             # of the spectrum: ``noise_around``
    above_noise: np.ndarray  # (N,) bool
    stats: Dict[str, Any]
    warnings: List[str]

    def peaks(self) -> List[Dict[str, Any]]:
        """One dict per peak, ready for JSON."""
        k = engine.params_per_peak(self.spec.shape)
        out = []
        for i in range(self.spec.num_peaks):
            a = k * i
            amp, pos, fwhm = (float(v) for v in self.params[a:a + 3])
            slot, extra = float(self.popt[4 * i + 2]), float(self.popt[4 * i + 3])
            eta = eta_for_shape(self.spec.shape, extra)
            names = ("amplitude", "position", "fwhm", "eta")[:k]
            out.append({
                "index": i + 1,
                "amplitude": amp, "position": pos, "fwhm": fwhm, "eta": eta,
                "sigma": abs(slot),            # the raw width slot (HWHM / sigma / FWHM)
                "baseline": 0.0,
                "area": peak_area(self.spec.shape, amp, fwhm, eta),
                "stderr": {name: _finite_or_none(self.stderr[a + j]) for j, name in enumerate(names)},
                "limits": {name: {"min": float(self.lo[a + j]), "max": float(self.hi[a + j]),
                                  "user": bool(self.user[a + j])} for j, name in enumerate(names[:3])},
                # A height of 0: there is no such peak, and nothing of it has stopped at a limit.
                "at_limit": [name for j, name in enumerate(names) if self.at_limit[a + j] and amp != 0],
                "above_noise": bool(self.above_noise[i]),
            })
        return out


def noise_level(y: np.ndarray) -> np.ndarray:
    """Standard deviation of the noise, from the point-to-point differences (one number per spectrum)."""
    steps = np.diff(y)
    spread = np.abs(steps - np.median(steps, axis=-1, keepdims=True))
    return 1.4826 / math.sqrt(2.0) * np.median(spread, axis=-1)


def noise_around(y: np.ndarray, curve: np.ndarray, free: int) -> np.ndarray:
    """The noise of spectra that were fitted with ``free`` parameters, without the slopes of their bands.

    In a narrow crop these are most of the points: they made it up to 14 times too high, and a weak band beside two
    strong ones was hidden as noise.
    """
    points = np.shape(y)[-1]
    return noise_level(y - curve) * math.sqrt(points / max(points - free, 1))


def above_noise(height, fwhm, spacing, noise):
    """Whether a band can be told from the noise: five times above it, all its points together.

    A wide band is certain at a height at which a narrow one may be a spike. The squares of
    a Gaussian or a Lorentzian of height 1 add up to 0.77 FWHM; a fit to noise alone gets
    above 5 in 3 spectra of 1000 (above twice the noise by the height only: in 30 to 100).
    """
    return height * np.sqrt(np.maximum(0.77 * fwhm / spacing, 1.0)) > 5.0 * noise


def _finite_or_none(value) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def fit_statistics(y: np.ndarray, ssr: float, free: int) -> Dict[str, float]:
    """R², chi², AIC and BIC with the definitions lmfit uses."""
    n = len(y)
    total = float(((y - y.mean()) ** 2).sum())
    dof = max(n - free, 1)
    log_term = n * math.log(max(ssr, 1e-250 * n) / n)
    return {
        "r_squared": 1.0 - ssr / total if total > 0 else 0.0,
        "chisqr": ssr,
        "redchi": ssr / dof,
        "aic": log_term + 2 * free,
        "bic": log_term + math.log(n) * free,
        "rmse": math.sqrt(ssr / n),
        "ndata": n,
        "nvarys": free,
    }


def _uncertainties(x, shape, params, free, ssr) -> np.ndarray:
    """Standard errors from the curvature at the solution (NaN when undefined)."""
    err = np.full(len(params), np.nan)
    index = np.flatnonzero(free)
    dof = len(x) - len(index)
    if not len(index) or dof < 1:
        return err
    jac = engine.evaluate(x, shape, params[None], True)[1][0, index]
    norm = np.sqrt((jac * jac).sum(axis=1))
    usable = norm > 0
    index, jac, norm = index[usable], jac[usable], norm[usable]
    if not len(index):
        return err
    jac = jac / norm[:, None]
    try:
        cov = np.linalg.inv(jac @ jac.T)
    except np.linalg.LinAlgError:
        return err
    variance = np.diag(cov) * ssr / dof
    err[index] = np.sqrt(np.where(variance >= 0, variance, np.nan)) / norm
    return err


def _solve_curve_fit(x, y, shape, start, lo, hi) -> Tuple[np.ndarray, int, bool]:
    """Standard engine: scipy's curve_fit, once, from the given start."""
    from scipy.optimize import curve_fit
    free = hi > lo
    margin = 1e-4 * (hi - lo)       # exactly on a limit, e.g. a height of 0, scipy does not move at all
    p = np.where(free, np.clip(start, lo + margin, hi - margin), lo)
    unit = np.ptp(y)       # scipy's tolerances are absolute: the size of the counts must not matter

    def expand(values):
        full = p.copy()
        full[free] = values
        return full[None]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # "covariance could not be estimated"
            best, _cov, info, _msg, _flag = curve_fit(
                lambda _x, *v: engine.evaluate(x, shape, expand(v))[0][0] / unit,
                x, y / unit, p0=p[free], bounds=(lo[free], hi[free]), method="trf",
                jac=lambda _x, *v: engine.evaluate(x, shape, expand(v), True)[1][0, free].T / unit,
                x_scale="jac", max_nfev=600, full_output=True,
            )
        return expand(best)[0], int(info["nfev"]), True
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        logger.info("curve_fit did not converge (%s): using the built-in solver", exc)
        fit = engine.fit_batch(x, y[None], shape, [start[None]], lo[None], hi[None])
        return fit.params[0], int(fit.iterations[0]), bool(fit.converged[0])


def _refine_lmfit(x, y, shape, start, lo, hi) -> Tuple[np.ndarray, int, bool]:
    """Last step of the enhanced engine: lmfit from the best solution found."""
    from lmfit import Parameters, minimize
    free = hi > lo
    unit = np.ptp(y)       # as in _solve_curve_fit
    names = [f"p{i}" for i in range(len(start))]
    parameters = Parameters()
    for name, value, low, high, vary in zip(names, start, lo, hi, free):
        if vary:
            parameters.add(name, value=float(value), min=float(low), max=float(high))
        else:
            parameters.add(name, value=float(low), vary=False)

    def vector(pars):
        return np.array([pars[name].value for name in names])[None]

    result = minimize(
        lambda pars: (engine.evaluate(x, shape, vector(pars))[0][0] - y) / unit, parameters,
        method="least_squares", x_scale="jac", max_nfev=300, calc_covar=False,
        jac=lambda pars: engine.evaluate(x, shape, vector(pars), True)[1][0, free].T / unit,
    )
    return vector(result.params)[0], int(result.nfev), bool(result.success)


def _search(x, y, spec: FitSpec, problem: Problem):
    """Best parameters inside the limits of ``problem``: (params, ssr, nfev, ok, lo, hi)."""
    spectra = y[None]
    lo, hi = problem.box(spectra)
    start = problem.start[None]
    if not spec.enhanced:
        first = engine.linear_start(x, spectra, spec.shape, np.clip(start, lo, hi), lo, hi)[0]
        params, nfev, ok = _solve_curve_fit(x, y, spec.shape, first, lo[0], hi[0])
    else:
        starts = [scale_fwhm(start, spec.shape, f) for f in (1.0, 0.5, 2.0, 4.0)]
        starts += [q[None] for q in engine.spread_starts(lo[0], hi[0], spec.shape, 12)]
        fit = engine.fit_batch(x, spectra, spec.shape, starts, lo, hi)
        params, nfev, ok = fit.params[0], int(fit.iterations[0]), bool(fit.converged[0])
    ssr = float(((engine.evaluate(x, spec.shape, params[None])[0][0] - y) ** 2).sum())
    params = keep_identity(problem, params[None], lo, hi, problem.start)[0]
    return params, ssr, nfev, ok, lo[0], hi[0]


def scale_fwhm(params: np.ndarray, shape: str, factor: float) -> np.ndarray:
    k = engine.params_per_peak(shape)
    out = params.copy()
    out[:, 2:-1:k] *= factor
    return out


def check_spectrum(x: np.ndarray, y: np.ndarray, spec: FitSpec) -> None:
    needed = engine.params_per_peak(spec.shape) * spec.num_peaks + 2
    if len(x) < needed:
        raise FitError(
            f"Only {len(x)} points in the fitted range: {spec.num_peaks} "
            f"peak{'s' if spec.num_peaks > 1 else ''} need at least {needed}. "
            f"Widen the crop or use fewer peaks."
        )
    if not np.isfinite(y).all():
        raise FitError("The spectrum contains missing values and cannot be fitted.")
    if np.ptp(y) <= 0:
        raise FitError("The spectrum is flat: there is nothing to fit.")


class Band(NamedTuple):
    position: float
    fwhm: float
    height: float


def find_bands(x: np.ndarray, y: np.ndarray, shape: str = "lorentzian", *,
               count: Optional[int] = None, min_height: float = 0.05,
               min_fwhm: float = 0.0, max_count: int = 20) -> List[Band]:
    """The bands of a spectrum, in order of position.

    One at a time: the band that explains most of what is left is added, everything
    found so far is fitted again, and the search goes on in the remainder. Unlike a
    search for local maxima this sees shoulders, and a wide weak band wins over a
    tall noise spike.

    ``count`` asks for exactly that many. Otherwise the search ends when what is
    left is noise, or lower than ``min_height`` times the tallest band. A band
    narrower than ``min_fwhm`` is fitted like the others, so that nothing is invented
    beside it to explain it, and only left out of the answer.
    """
    shape = engine.normalize_shape(shape)
    k = engine.params_per_peak(shape)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return []
    step, span = float(np.median(np.diff(x))), float(x[-1] - x[0])
    # A sloping background would be taken for a band: the search runs without it
    # (the fit itself uses the spectrum as it is).
    clip = int(np.clip(round(float(np.clip(span / 10.0, 60.0, 150.0)) / step), 2, max(len(x) // 4, 2)))
    y = y - SNIP_background(y, iterations=clip, smoothing=False)
    noise = noise_level(y)
    grid = np.arange(x[0], x[-1] + 0.5 * step, step)
    widest = max(float(np.clip(span / 8.0, 10.0, 100.0)), 4.0 * step)
    kernels = []
    for width in np.geomspace(max(3.0 * step, 3.0, min_fwhm), max(widest, 2.0 * min_fwhm), 8):
        half = max(int(round(2.0 * width / step)), 1)
        t = np.arange(-half, half + 1) * step * 2.0 / width
        if len(t) <= len(grid):
            kernels.append((float(width), 1.0 / (1.0 + t * t)))

    def wanted(found: Sequence[Band]) -> List[Band]:
        return [band for band in found if band.fwhm >= min_fwhm]

    def height_of_tallest(found: Sequence[Band]) -> float:
        return max((band.height for band in wanted(found)), default=0.0)

    target = max_count if count is None else count
    bands: List[Band] = []
    ignored: List[Tuple[Band, bool]] = []       # rejected candidates; True: it was too wide
    residual = y
    while len(wanted(bands)) < target and len(bands) < target + 10:
        r = np.interp(grid, x, residual)
        best, best_gain = None, 0.0
        for width, kernel in kernels:
            power = np.convolve(np.ones_like(r), kernel ** 2, mode="same")
            height = np.convolve(r, kernel, mode="same") / power
            # Close to a band already found, a small remainder is only the line
            # shape not being exactly the assumed one.
            floor = np.zeros_like(r)
            for band in bands:
                near = np.abs(grid - band.position) < max(band.fwhm, 2.0 * step)
                floor[near] = np.maximum(floor[near], 0.15 * band.height)
            for band, too_wide in ignored:
                if not too_wide or width > 0.75 * band.fwhm:
                    floor[np.abs(grid - band.position) < max(0.5 * band.fwhm, 2.0 * step)] = np.inf
            gain = np.where(height > floor, np.maximum(height, 0.0) ** 2 * power, 0.0)
            top = int(np.argmax(gain))
            if gain[top] > best_gain:
                best, best_gain = Band(float(np.clip(grid[top], x[0], x[-1])), width, float(height[top])), float(gain[top])
        # sqrt(gain) / noise is the signal-to-noise of the whole band.
        if best is None or count is None and (
                best_gain < (6.0 * noise) ** 2 or best.height < 0.5 * min_height * height_of_tallest(bands)):
            break

        seeds = [Seed(band.position, band.fwhm) for band in (*bands, best)]
        problem = build_problem(x, FitSpec(len(seeds), shape, max_shift=15.0), seeds)
        lo, hi = problem.box(y[None])
        fit = engine.fit_batch(x, y[None], shape, [problem.start[None]], lo, hi, max_iter=60)
        if not np.isfinite(fit.ssr[0]):
            bands.append(best)
            continue
        values = fit.params[0]
        found = [Band(float(p), float(w), float(a))
                 for a, p, w in zip(values[0:-1:k], values[1:-1:k], values[2:-1:k])]
        if count is None:
            new = found[-1]
            # Wider than a third of the range: what the background left behind.
            too_wide = new.fwhm > span / 3.0
            if too_wide or new.height < max(min_height * height_of_tallest(found), 2.0 * noise):
                ignored.append((best, too_wide))
                if len(ignored) >= 8:
                    break
                continue
        bands = found
        residual = y - engine.evaluate(x, shape, fit.params)[0][0]
    if count is None:
        bands = [band for band in wanted(bands)
                 if band.height >= min_height * height_of_tallest(bands) and band.fwhm <= span / 3.0]
        return sorted(bands)
    bands = wanted(bands)[:count]
    while len(bands) < count:       # nothing left to explain: spread the rest over the gaps
        edges = np.array([x[0], *sorted(band.position for band in bands), x[-1]])
        gap = int(np.argmax(np.diff(edges)))
        bands.append(Band(float(0.5 * (edges[gap] + edges[gap + 1])), max(10.0, min_fwhm), 0.0))
    return sorted(bands)


def find_seeds(x: np.ndarray, y: np.ndarray, count: int, shape: str = "lorentzian") -> List[Seed]:
    """``count`` starting peaks found in the spectrum, in order of position."""
    return [Seed(band.position, band.fwhm) for band in find_bands(x, y, shape, count=count)]


def fit_spectrum(x: np.ndarray, y: np.ndarray, spec: FitSpec) -> SpectrumFit:
    """Fit one processed spectrum (``x`` ascending). Raises ``FitError``."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    check_spectrum(x, y, spec)
    seeds = tuple(spec.seeds) or tuple(find_seeds(x, y, spec.num_peaks, spec.shape))
    k = engine.params_per_peak(spec.shape)
    centre = slice(1, -1, k)

    problem = build_problem(x, spec, seeds)
    params, ssr, nfev, ok, lo, hi = _search(x, y, spec, problem)
    # The walls between neighbours come from the starts, which can be off. When one
    # of them stops a peak, move it half way between the peaks just found.
    for _ in range(3):
        blocked = ((problem.walls - params[centre][:, None]) == 0) | (
            np.abs(problem.walls - params[centre][:, None]) < 2e-3 * (hi - lo)[centre][:, None])
        if not blocked.any():
            break
        moved = build_problem(x, spec, seeds, params[centre])
        again = _search(x, y, spec, moved)
        nfev += again[2]
        if again[1] >= ssr * (1.0 - 1e-4):
            break
        problem, (params, ssr, _n, ok, lo, hi) = moved, again

    if spec.enhanced:
        refined, extra, _ok = _refine_lmfit(x, y, spec.shape, params, lo, hi)
        refined_ssr = float(((engine.evaluate(x, spec.shape, refined[None])[0][0] - y) ** 2).sum())
        nfev += extra
        if refined_ssr <= ssr:
            params, ssr = refined, refined_ssr

    fit = engine.BatchFit(params[None], np.array([ssr]), np.array([nfev]), np.array([ok]))
    fit, at_limit = engine.snap_to_limits(x, y[None], spec.shape, fit, lo[None], hi[None])
    params, ssr, at_limit = fit.params[0], float(fit.ssr[0]), at_limit[0]

    free = (hi > lo) & ~at_limit
    free[-1] = True         # held at a limit that is not the user's, the baseline would make the heights look too sure
    stats = {**fit_statistics(y, ssr, int((hi > lo).sum())), "nfev": nfev, "success": ok}
    noise = float(noise_around(y, engine.evaluate(x, spec.shape, params[None])[0][0], stats["nvarys"]))
    result = SpectrumFit(
        spec=spec, seeds=seeds, params=params, popt=engine.params_to_popt(spec.shape, params),
        stderr=_uncertainties(x, spec.shape, params, free, ssr), lo=lo, hi=hi,
        user=problem.user, at_limit=at_limit, noise=noise,
        above_noise=above_noise(params[0:-1:k], params[2:-1:k], np.median(np.diff(x)), noise),
        stats=stats, warnings=[],
    )
    return result._replace(warnings=_warnings(result))


def _warnings(fit: SpectrumFit) -> List[str]:
    """What the user should know before trusting the numbers."""
    out = []
    if not fit.stats["success"]:
        out.append("The fit did not fully converge: treat the values as approximate.")
    for peak in fit.peaks():
        name = f"Peak {peak['index']}"
        if not peak["above_noise"]:
            out.append(lost_in_noise(peak["index"], peak["position"]))
        elif "position" in peak["at_limit"]:
            whose = "its position limit" if peak["limits"]["position"]["user"] else "the edge of its range"
            out.append(f"{name} stopped at {whose} ({peak['position']:z.1f} cm⁻¹).")
        elif "fwhm" in peak["at_limit"]:
            whose = "its FWHM limit" if peak["limits"]["fwhm"]["user"] else "the largest or smallest FWHM allowed"
            out.append(f"{name} reached {whose} ({peak['fwhm']:.1f} cm⁻¹).")
    if fit.params[-1] <= fit.lo[-1]:
        out.append(LOW_BASELINE)
    return out


def lost_in_noise(number: int, position: float) -> str:
    return f"Peak {number} ({position:z.1f} cm⁻¹) is not above the noise."


LOW_BASELINE = ("The baseline went down to its limit, far below the spectrum: the height and the FWHM of wide peaks "
                "are not measured here, they depend on that limit. Use fewer peaks or a wider crop.")


def starting_model(x: np.ndarray, y: np.ndarray, spec: FitSpec) -> np.ndarray:
    """The popt a fit starts from: the given positions and FWHMs, with the heights and
    the baseline that suit the spectrum best. This is what the user should see before
    fitting, so nobody has to guess a height."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    check_spectrum(x, y, spec)
    problem = build_problem(x, spec, tuple(spec.seeds) or find_seeds(x, y, spec.num_peaks, spec.shape))
    lo, hi = problem.box(y[None])
    start = np.clip(problem.start[None], lo, hi)
    return engine.params_to_popt(spec.shape, engine.linear_start(x, y[None], spec.shape, start, lo, hi)[0])


def over_a_background(x: np.ndarray, y: np.ndarray, shape: str, popt, flat: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same peaks again over a background that need not be flat: ``(popt, the whole curve, the background)``.

    The background is one very wide band. A fit that takes it as constant makes the peaks too wide, and
    their tips are left over: they look like signals without a peak. ``flat``: without the band, to compare.
    """
    params, k = engine.popt_to_params(shape, popt), engine.params_per_peak(shape)
    height, centre, fwhm = (slice(i, -1, k) for i in range(3))
    length, tallest, step = x[-1] - x[0], np.ptp(y), np.median(np.diff(x))
    lo, hi = np.zeros(len(params)), np.ones(len(params))
    lo[height], hi[height] = np.minimum(0.0, 2.0 * params[height]), 2.0 * tallest
    lo[centre], hi[centre] = params[centre] - params[fwhm], params[centre] + params[fwhm]
    lo[fwhm], hi[fwhm] = np.minimum(step, params[fwhm]), np.maximum(3.0 * params[fwhm], 2.0 * step)
    # Not far below the spectrum: wide bands and a very low baseline can cancel each other.
    lo[-1], hi[-1] = 2.0 * y.min() - np.percentile(y, 75), y.max()

    def with_band(values: np.ndarray, *band: float) -> np.ndarray:
        return np.insert(values, -1, band[:0 if flat else k])[None]

    lo = with_band(lo, 0.0, x[0] - length, 0.5 * length, 0.0)
    hi = with_band(hi, 2.0 * tallest, x[-1] + length, 4.0 * length, 1.0)
    starts = [with_band(params, 0.2 * tallest, at, length, 0.5) for at in (x[0], 0.5 * (x[0] + x[-1]), x[-1])[:1 if flat else 3]]
    best = engine.fit_batch(x, y[None], shape, starts, lo, hi).params
    peaks = len(params) - 1
    curve = engine.evaluate(x, shape, best)[0][0]
    background = np.full(len(x), best[0, -1]) if flat else engine.evaluate(x, shape, best[:, peaks:])[0][0]
    return engine.params_to_popt(shape, np.delete(best[0], np.s_[peaks:-1])), curve, background


def summary(fit: SpectrumFit) -> Dict[str, Any]:
    """The record stored with a fit: statistics plus how it was obtained."""
    return {
        "success": bool(fit.stats["success"]),
        "r_squared": fit.stats["r_squared"],
        "redchi": fit.stats["redchi"],
        "stats": dict(fit.stats),
        "peaks": fit.peaks(),
        "warnings": list(fit.warnings),
        "message": " ".join(fit.warnings) or None,
        "spec": fit.spec.to_json(),
        "start": [{"position": s.position, "width": s.fwhm} for s in fit.seeds],
        "start_source": "peak table" if fit.spec.seeds else "detected automatically",
        "baseline_limits": [float(fit.lo[-1]), float(fit.hi[-1])],
    }
