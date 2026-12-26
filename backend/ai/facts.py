"""
The analysis in numbers: whatever the reports of the assistant say about it is computed here.
"""

from __future__ import annotations

import functools
import math
import re
from collections import Counter
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata

from ai import bands
from ai.writing import escape, listed
from core.fitting import LOW_BASELINE, noise_level, over_a_background
from core.peak_engine import fwhm_to_slot, slot_to_fwhm
from core.preprocess import Preprocessing
from services.fitting_service import curves, fit_is_stale
from services.map_service import HEIGHT_RATIO, depends_on, map_is_stale, own_formulas, tables_above_noise, visible_parameters

CM = " cm⁻¹"
SHAPES = {"lorentzian": "Lorentzian", "gaussian": "Gaussian", "voigt": "pseudo-Voigt"}
QUANTITIES = {"pos": ("position", CM), "fwhm": ("FWHM", CM), "amp": ("height", "")}
_LIMITS = {"position": "position", "fwhm": "FWHM", "amplitude": "height"}
_UNEVEN = 0.5       # A background that changes by this share of the highest peak has to be subtracted before anything else is looked at.


class Screen(NamedTuple):
    """What only the page knows: the material, and the names the peaks have on it now."""
    material: str = ""
    fit_names: Sequence[str] = ()
    map_names: Sequence[str] = ()
    papers: bool = False                        # they may be searched on the internet
    known_only: bool = False                    # what was read of them already, without a question to the internet


def has_fit(session) -> bool:
    return session.fit_info is not None and session.fit_spectrum is not None


def has_map(session) -> bool:
    return session.map_info is not None and session.map_results is not None


def fit_names(session, screen: Screen = Screen(), numbered: bool = False) -> List[str]:
    """``numbered``: to be found in the table of the Fit page, "A1g (peak 2)" where it has no name there."""
    return _names(session.fit_info, screen.fit_names, screen.material, session.fit_info["peaks"], numbered)


def map_names(session, screen: Screen = Screen()) -> List[str]:
    return _names(session.map_info, screen.map_names, screen.material, session.map_info["reference"]["peaks"])


def _names(info: Dict[str, Any], given: Sequence[str], material: str, peaks: Sequence[Dict[str, Any]], numbered: bool = False) -> List[str]:
    """The name on the page; else the band of the material that is there ("A1g"); else "Peak 2"."""
    labels, sample = info["spec"].get("labels") or [], bands.named_in(material)
    there = {found.peak: found for found in bands_of(peaks, sample)}

    def name(i: int) -> Tuple[str, bool]:
        """With whether it is the one on the page."""
        own = (given[i] if i < len(given) else "") or (labels[i] if i < len(labels) else "") or ""
        if i not in there or (own.strip() and own.strip() != f"Peak {i + 1}"):
            return own.strip() or f"Peak {i + 1}", True
        found = there[i]
        other = found.material is not sample[0] and not found.band.name.startswith("Si")
        return found.band.name + (f" of {found.material.name}" if other else ""), False

    names = [name(i) for i in range(info["spec"]["num_peaks"])]
    count = Counter(name for name, _ in names)
    return [f"{name} (peak {i})" if count[name] > 1 or (numbered and not on_page) else name
            for i, (name, on_page) in enumerate(names, 1)]


def bands_of(peaks: Sequence[Dict[str, Any]], materials: Sequence[bands.Material]) -> List[bands.Match]:
    """Which peak is which band. One that is not taller than the noise takes it from no other, and is no weak band."""
    noise = [i for i, peak in enumerate(peaks) if peak.get("above_noise") is False]
    return [m for m in bands.match(materials, [peak["position"] for peak in peaks], noise) if m.band.always or m.peak not in noise]


def at_limit(peak: Dict[str, Any]) -> List[str]:
    """Which of its position, FWHM and height stopped at a limit. A line shape that stopped at its end is no reason for
    distrust: the peak is a Lorentzian or a Gaussian then."""
    return [quantity for quantity in _LIMITS if quantity in (peak.get("at_limit") or [])]


def clear_positions(session) -> List[float]:
    """Where the peaks of the fit are; NaN, where nothing is, for one that is not taller than the noise."""
    return [math.nan if peak.get("above_noise") is False else peak["position"] for peak in session.fit_info["peaks"]]


def low_baseline(session) -> str:
    """What is said about a fit whose baseline stopped at its limit."""
    return LOW_BASELINE if session.fit_params[-1] <= session.fit_info["baseline_limits"][0] else ""


def on_the_map(session, peak: int) -> Optional[int]:
    """The peak of the map that is this one of the fit. The two tables of peaks may have another order, or not the same peaks."""
    if not has_map(session):
        return None
    fitted, mapped = session.fit_info["peaks"], session.map_info["reference"]["peaks"]
    apart = np.array([[abs(one["position"] - other["position"]) for other in mapped] for one in fitted])
    other = int(np.argmin(apart[peak]))
    near = max(10.0, 0.5 * min(fitted[peak]["fwhm"], mapped[other]["fwhm"]))
    return other if apart[peak, other] <= near and int(np.argmin(apart[:, other])) == peak else None


def range_in_use(session) -> Tuple[float, float]:
    shift, _ = session.spectra.spectrum(0)
    crop = Preprocessing.from_session(session).crop
    return (max(shift[0], crop[0]), min(shift[-1], crop[1])) if crop else (shift[0], shift[-1])


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def number(value: float, decimals: int = 2) -> str:
    """Without the zeros at the end; three digits below 1, where decimals say little. Never "-0"."""
    if value and abs(value) < 1:
        return f"{value:.3g}"
    text = f"{value:z.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def alike(values: Sequence[float]) -> List[str]:
    """Numbers to compare, with the decimals that one of them needs: 385.55 and 385.30."""
    decimals = max(len(number(value).partition(".")[2]) for value in values)
    return [f"{value:z.{min(decimals, 2)}f}" for value in values]


def size(value: float) -> str:
    """A height, an area or a ratio."""
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:z.3g}"


def with_error(value: float, error: Optional[float]) -> str:
    """383.012 ± 0.052 -> "383.01 ± 0.05". No spectrometer is calibrated better than that, so an
    uncertainty that does not show in two decimals is not mentioned."""
    if not error or not math.isfinite(error) or error < 0.005:
        return number(value)
    exponent = math.floor(math.log10(error))
    decimals = min(max(0, -exponent + (error / 10.0 ** exponent < 3)), 2)
    return f"{value:z.{decimals}f} ± {error:.{decimals}f}"


def place(x: float, y: float) -> str:
    """Never broken between "x" and its number."""
    return f"x\u00a0{number(x)}, y\u00a0{number(y)}\u00a0µm".replace("-", "−")


def of_peak(peak: Dict[str, Any], quantity: str) -> str:
    """A fitted value with its unit: "383.01 ± 0.05 cm⁻¹"."""
    error = peak.get("stderr") or {}
    if quantity in ("pos", "fwhm"):
        name = "position" if quantity == "pos" else "fwhm"
        return with_error(peak[name], error.get(name)) + CM
    return size(peak["area" if quantity == "area" else "amplitude"])


# ---------------------------------------------------------------------------
# The fit of one spectrum
# ---------------------------------------------------------------------------

def model_words(spec: Dict[str, Any]) -> str:
    count = spec["num_peaks"]
    return f"{count} {SHAPES.get(spec['peak_shape'], spec['peak_shape'])} peak{'s' if count != 1 else ''} and a constant baseline"


def fitted_place(session) -> str:
    """"at x 3, y 5 µm"; "#7" or "#7 (bulk)" where the spectra have no positions; empty for a file with one spectrum."""
    x, y = session.fit_info["conditions"]["sample"]
    if session.data_mode == "collection":
        name = session.spectrum_name(x)
        return f"#{number(x)}" + (f" ({escape(name)})" if name else "")
    return "" if session.data_mode == "single" else f"at {place(x, y)}"


class Finding(NamedTuple):
    """Something that is not right in a fit, with what to do about it."""
    text: str
    serious: bool = False
    add: Optional[Tuple[float, float]] = None       # a peak at this place, with this FWHM to start from, would solve it
    page: str = "/fit"                              # where it is solved


def verdict(session, names: Sequence[str]) -> Tuple[str, List[Finding]]:
    """Can the fit be trusted ("yes", "partly", "no"), and what speaks against it."""
    info, peaks = session.fit_info, session.fit_info["peaks"]
    found: List[Finding] = []
    if fit_is_stale(session):
        found.append(Finding("The background, the crop or the chosen spectrum changed after this fit. Fit again.", True))
    left = left_over(session)
    if left.background > 0.1:
        which, remedy = (("The background that is left", "Try another method or other settings")
                         if info["conditions"]["preprocessing"]["background"] else ("The background", "Subtract it"))
        found.append(Finding(f"{which} is not flat (it changes by {left.background:.0%} of the highest peak), but the fit takes it as "
                             f"constant. {remedy} on the Background page and fit again.", left.background >= 0.3, page="/background"))
    if left.share:
        found.append(Finding(f"There is a signal at {number(left.at, 1)}{CM} that no peak describes ({left.share:.0%} of the "
                             f"highest peak). Add a peak there and fit again.", left.share >= 0.3, (round(left.at, 1), round(left.width, 1))))
    if left.cut is not None:
        found.append(Finding(f"The spectrum rises at {number(left.cut, 1)}{CM}, where it ends: a band is cut in two there. Move the end "
                             f"on the Crop page and fit again.", page="/crop"))
    if left.background < _UNEVEN:
        found += [Finding(text) for text in _of_the_peaks(names, peaks)]
    if low := low_baseline(session):
        found.append(Finding(low))
    if info["r_squared"] < 0.8 and not any(f.serious for f in found):
        found.append(Finding(f"The peaks describe the spectrum poorly (R² {info['r_squared']:z.2f}).", True))
    found.sort(key=lambda f: not f.serious)
    return "no" if found and found[0].serious else "partly" if found else "yes", found


def _of_the_peaks(names: Sequence[str], peaks: Sequence[Dict[str, Any]]) -> List[str]:
    """What speaks against single peaks: each thing once, with all the peaks that it is true of."""
    faint: List[str] = []
    unsure: List[str] = []
    stopped: Dict[Tuple[str, ...], List[str]] = {}
    clear = []
    for name, peak in zip(names, peaks):
        limits = at_limit(peak)
        if peak.get("above_noise") is False and not ("amplitude" in limits and peak["amplitude"] > 0):     # its limit keeps it low
            faint.append(name)          # where it lies and how wide it is means nothing
            continue
        clear.append((peak["position"], peak["fwhm"], name))
        error = (peak.get("stderr") or {}).get("position")
        if limits:
            stopped.setdefault(tuple(_LIMITS[quantity] for quantity in limits), []).append(name)
        if error and error > 0.25 * peak["fwhm"]:
            unsure.append(f"{name} (± {error:.2g}{CM})")
    said = []
    for quantities, whose in stopped.items():
        one = len(quantities) == len(whose) == 1
        said.append(f"The {listed(quantities)} of {listed(whose)} stopped at {'its limit' if one else 'their limits'}, so "
                    f"{'it is not a measured value' if one else 'they are not measured values'}. Widen the limits of "
                    f"{'this peak' if len(whose) == 1 else 'these peaks'} or remove them, and fit again.")
    if faint:
        one = len(faint) == 1
        said.append(f"{listed(faint)} {'is' if one else 'are'} not taller than the noise. {'It' if one else 'They'} may not be real: "
                    f"leave {'it' if one else 'them'} out and compare.")
    if unsure:
        said.append(f"The position of {listed(unsure)} is uncertain.")
    clear.sort()
    return said + [f"{a} and {b} lie on top of each other: only their sum is certain."
                   for (at, wide, a), (beside, narrow, b) in zip(clear, clear[1:]) if beside - at < 0.5 * min(wide, narrow)]


class LeftOver(NamedTuple):
    """What a fit does not describe. The shares are parts of the highest peak."""
    at: float = 0.0                 # where the largest signal without a peak is
    share: float = 0.0              # its height; 0: there is none
    width: float = 0.0              # its FWHM
    background: float = 0.0         # how much the background changes along the spectrum; the fit takes it as constant
    cut: Optional[float] = None     # the end of the spectrum that cuts a band in two


def left_over(session) -> LeftOver:
    """The spectrum is fitted again, over a background that need not be flat; and once more with a peak where a signal is left."""
    shift, y, shape, start = session.fit_spectrum.shift, session.fit_spectrum.intensity, session.fitted_shape, session.fit_params

    def again(peaks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        popt, curve, base = over_a_background(shift, y, shape, peaks)
        # Wide peaks can change places with the background: it is one only when it describes most of what is left over without it.
        flat = over_a_background(shift, y, shape, peaks, flat=True)[1]
        uneven = np.sum((y - curve) ** 2) < 0.35 * np.sum((y - flat) ** 2)
        return popt, curve, base, float(np.ptp(base) / max(np.max(curve - base), 1e-300)) if uneven else 0.0

    _, curve, base, background = again(start)
    highest = float(np.max(curve - base))
    signals, cut = _signals(shift, y, curve, base) if highest > 0 else ([], None)
    left = LeftOver(background=background, cut=cut)
    if background >= _UNEVEN:       # on such a background no peak is where it should be
        return left
    for at, height, width in signals[:3]:
        added = height, at, fwhm_to_slot(shape, width), 0.5 if shape == "voigt" else 0.0
        popt, _, _, background = again(np.insert(start, -1, added))
        *others, (height, at, slot, _) = popt[:-1].reshape(-1, 4)
        width = float(slot_to_fwhm(shape, slot))
        # A peak in the same place: it is there already, and only has not the right shape.
        there = any(abs(at - centre) < min(width, slot_to_fwhm(shape, other)) / 2 for _, centre, other, _ in others)
        if height > 0.03 * highest and not there:
            return LeftOver(float(at), float(height) / highest, width, background, cut)
    return left


def _signals(shift: np.ndarray, y: np.ndarray, curve: np.ndarray, base: np.ndarray) -> Tuple[List[Tuple[float, float, float]], Optional[float]]:
    """What a curve leaves over, the highest first, as ``(where, height, FWHM)``; and the end of the spectrum that cuts a band in two."""
    window, highest = 5, float(np.max(curve - base))
    smooth = np.convolve(np.pad(y - curve, window // 2, mode="edge"), np.ones(window) / window, mode="valid")
    # On a high peak the noise is stronger, and no line has exactly the shape of the fit.
    least = np.maximum(max(5.0 * noise_level(y - curve) / math.sqrt(window), 0.03 * highest), 0.15 * (curve - base))
    step, length = float(np.median(np.diff(shift))), float(shift[-1] - shift[0])
    signals, cut, left = [], None, np.where(smooth > least, smooth, 0.0)
    while left.any():
        top = int(np.argmax(left))
        half = smooth[top] / 2
        low = np.flatnonzero(smooth <= half)
        before, after = low[low < top], low[low > top]
        left[before[-1] if len(before) else 0:after[0] if len(after) else len(y)] = 0.0
        if not len(before) or not len(after):                   # it does not come down again before the spectrum ends
            if cut is None and smooth[top] >= 0.1 * highest:
                cut = float(shift[-1] if len(before) else shift[0])
            continue
        start = np.interp(half, smooth[before[-1]:before[-1] + 2], shift[before[-1]:before[-1] + 2])
        stop = np.interp(half, smooth[[after[0], after[0] - 1]], shift[[after[0], after[0] - 1]])
        width = math.sqrt(max((stop - start) ** 2 - (window * step) ** 2, (2 * step) ** 2))         # without what the smoothing adds
        if width < max(100.0, length / 3):                      # no band is wider than that
            signals.append((float(shift[top]), float(smooth[top]), width))
    return signals, cut


def read_from_fit(session, matches: Sequence[bands.Match], material: bands.Material,
                  reading: bands.Reading) -> Optional[float]:
    """A distance or a height ratio in the fit; None when one of the two peaks was not fitted."""
    if not (pair := bands.reading(matches, material, reading)):
        return None
    a, b = (session.fit_info["peaks"][i] for i in pair)
    if reading.kind == "distance":
        return abs(b["position"] - a["position"])
    return a["amplitude"] / b["amplitude"] if b["amplitude"] else None


# ---------------------------------------------------------------------------
# The map
# ---------------------------------------------------------------------------

def read_from_map(session, matches: Sequence[bands.Match], material: bands.Material,
                  reading: bands.Reading, summary: bool = False) -> Optional[Tuple[np.ndarray, int, Tuple[str, str]]]:
    """The same for every pixel where the peaks it needs are taller than the noise, and in how many they are not: beside a flake
    there is nothing whose layers could be counted. Without a D band its ratio to G is almost 0, and that is a result.
    With what ``stopped_at_limits`` says."""
    if not (pair := bands.reading(matches, material, reading)):
        return None
    names = [f"peak{i + 1}_{'pos' if reading.kind == 'distance' else 'amp'}" for i in pair]
    fitted = np.logical_and.reduce([np.isfinite(session.map_results[name].to_numpy(dtype=float)) for name in names])
    clear = tables_above_noise(session)
    a, b = clear[names[0]] if reading.kind == "distance" else session.map_results[names[0]].to_numpy(dtype=float), clear[names[1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.abs(b - a) if reading.kind == "distance" else a / b
    there = np.isfinite(values)
    stopped = stopped_at_limits(session, names, dict(zip(pair, (reading.first, reading.second))), there, summary)
    return values[there], int((fitted & ~there).sum()), stopped


def stopped_at_limits(session, parameters: Sequence[str], names: Union[Sequence[str], Mapping[int, str]], there: np.ndarray,
                      summary: bool = False) -> Tuple[str, str]:
    """What is said when the values that these parameters are made of stopped at a limit in a tenth of the pixels; and when the
    baseline did, which a height and a FWHM depend on.
    ``there``: the pixels that the numbers are about. Beside a flake the fit of the noise runs into limits that mean nothing.
    ``summary``: without what the notes of the map tell there anyway."""
    formulas, pixels, stopped, low = session.custom_parameter_expressions, int(there.sum()), [], ""
    for i, limits in enumerate(session.map_info["limits"]):
        for quantity, column in (("position", "pos"), ("fwhm", "fwhm"), ("amplitude", "amp")):
            name, limit = f"peak{i + 1}_{column}", limits[quantity]
            if not any(name == one or (one in formulas and depends_on(one, name, formulas)) for one in parameters):
                continue
            if quantity != "position" and not summary:
                low = low_baselines(session.map_info)
            if limit["min"] == limit["max"]:                                # it was given, not looked for
                continue
            if summary and _in_the_notes(limit, session.map_info):
                continue
            ends = [end for end in (limit["min"], limit["max"]) if end]     # a height of 0 is no limit: there is no such peak
            count = int((there & np.isin(session.map_results[name].to_numpy(dtype=float), ends)).sum())
            if count and count >= 0.1 * pixels:
                stopped.append((count, f"the {_LIMITS[quantity]} of {names[i]}"))
    if not stopped:
        return "", low
    (most, first), *others = sorted(stopped, key=lambda one: -one[0])
    return (f"In {most} of {pixels} pixels {first} stopped at its limit" + "".join(f", in {count} {what}" for count, what in others)
            + f": {'they are' if others else 'it is'} not measured there."), low


def low_baselines(info: Dict[str, Any]) -> str:
    """What is said about a map where the baseline stopped at its limit in a tenth of the pixels."""
    low = info.get("baseline_at_limit", 0)
    return (f"In {low} pixels the baseline went down to its limit, far below the spectrum: the height and the FWHM of wide peaks "
            f"are not measured there. Use fewer peaks or a wider crop." if low >= 0.1 * max(info["pixels_fitted"], 1) else "")


def map_table(session, parameter: str, clear: Optional[Dict[str, np.ndarray]] = None) -> Tuple[pd.DataFrame, int]:
    """The values of a parameter, and in how many pixels there are none because a peak it is made of is not taller than the
    noise. A height says how much of a peak there is, also where that is nothing. ``clear``: what ``tables_above_noise`` gave."""
    table = session.map_results[parameter]
    if re.fullmatch(r"peak\d+_amp", parameter):
        return table, 0
    there = np.isfinite((tables_above_noise(session) if clear is None else clear)[parameter])
    below = _below_the_line(session, parameter)             # where it has no height at all, there is no ratio
    fitted = session.map_results[f"peak{below}_amp"] if below else table
    return table.where(there), int((np.isfinite(fitted.to_numpy(dtype=float)) & ~there).sum())


def _below_the_line(session, parameter: str) -> int:
    """The number of the peak that a height ratio is divided by; 0 for any other parameter."""
    ratio = HEIGHT_RATIO.fullmatch(session.custom_parameter_expressions.get(parameter, ""))
    return int(ratio[2]) if ratio else 0


class Pattern(NamedTuple):
    """How the values of a parameter lie on the map."""
    parameter: str
    label: str                    # "E2g · position", as on the Map page
    unit: str
    low: float                    # 90% of the pixels are between low and high
    median: float
    high: float
    kind: str                     # "clear" | "weak" | "none" | "few" | "constant"
    where: str                    # "higher on the left (small x)", or empty
    order: float                  # Moran's I of the ranks: 0 = like shuffled, 1 = smooth
    ranks: np.ndarray             # 0..1, NaN where a pixel has no value
    left_out: int                 # the pixels where a peak that it needs is not taller than the noise
    needs: str                    # that peak

    def text(self, value: float) -> str:
        return (number if self.unit else size)(value)

    @property
    def middle(self) -> str:
        return self.text(self.median) + self.unit

    def spread(self, word: str = "to") -> str:
        return f"{self.text(self.low)} {word} {self.text(self.high)}"

    @property
    def how(self) -> str:
        words = {"clear": "clear", "weak": "weak", "none": "none, random from pixel to pixel", "few": "too few spectra to see one",
                 "constant": "the same everywhere"}
        return words[self.kind] + (f": {self.where}" if self.where else "")

    @property
    def without(self) -> str:
        """What is said about the pixels that are left out."""
        return left_out(self.left_out, self.needs)


def left_out(pixels: int, which: str) -> str:
    return (f"{pixels} pixel{'s are' if pixels != 1 else ' is'} left out: {which} is not taller than the noise there."
            if pixels else "")


def _in_the_notes(limit: Dict[str, Any], info: Dict[str, Any]) -> bool:
    return limit["pixels_at_limit"] >= 0.1 * max(info["pixels_fitted"], 1)


def map_notes(session, names: Sequence[str], clear: Dict[str, np.ndarray]) -> List[str]:
    """How far the map can be trusted. ``clear``: what ``tables_above_noise`` gave."""
    info = session.map_info
    pixels, fitted = info["pixels"], info["pixels_fitted"]
    lines = [f"{fitted} of {pixels} pixels have a result"
             + (f", median R² {info['r_squared_median']:z.3f}." if info["r_squared_median"] is not None else ".")]
    lines += [f"{count} pixels have no fit: {reason}." for reason, count in info["failure_reasons"].items()]
    if stopped := [f"{_LIMITS[quantity]} of {name} in {limit['pixels_at_limit']}" for name, limits in zip(names, info["limits"])
                   for quantity, limit in limits.items() if _in_the_notes(limit, info)]:
        lines.append(f"Pixels where a value stopped at a limit, so it is not a measured one: {', '.join(stopped)}.")
    if low := low_baselines(info):
        lines.append(low)
    lost = [map_table(session, f"peak{i + 1}_pos", clear)[1] for i in range(len(names))]
    if seldom := [f"{name} in {pixels}" for name, pixels in zip(names, lost) if pixels >= 0.01 * max(fitted, 1)]:
        lines.append(f"Pixels where a peak is not taller than the noise: {', '.join(seldom)}. Its position and its FWHM are "
                     f"left out there.")
    if map_is_stale(session):
        lines.append("The background or the crop changed after this map. Run it again.")
    return lines


def patterns(session, names: Sequence[str], clear: Dict[str, np.ndarray]) -> List[Pattern]:
    # The ratios of all the pairs come with every map; the user's own parameters are few.
    few = session.map_info["spec"]["num_peaks"] <= 3
    hidden = () if few else session.custom_parameter_expressions.keys() - own_formulas(session).keys()
    return [found for parameter in visible_parameters(session)
            if parameter not in ("fit_redchi", "r_squared", "noise") and not parameter.endswith("_eta")
            and parameter not in hidden
            and (found := pattern(session, parameter, names, clear))]


def parameter_label(parameter: str, names: Sequence[str]) -> Tuple[str, str]:
    """("E2g · position", " cm⁻¹"), as on the Map page; a parameter of the user keeps its name."""
    head, _, quantity = parameter.partition("_")
    if head.startswith("peak") and head[4:].isdigit() and quantity in QUANTITIES and int(head[4:]) <= len(names):
        what, unit = QUANTITIES[quantity]
        return f"{names[int(head[4:]) - 1]} · {what}", unit
    if (ratio := RATIO.fullmatch(parameter)) and max(int(ratio[1]), int(ratio[2])) <= len(names):
        return f"{names[int(ratio[1]) - 1]} / {names[int(ratio[2]) - 1]} · height ratio", ""
    return {"r_squared": "R²", "fit_redchi": "Reduced χ²", "noise": "Noise of the spectrum"}.get(parameter, parameter), ""


RATIO = re.compile(r"ratio_p(\d+)_p(\d+)")
_DISTANCE = re.compile(r"\s*peak\d+_(pos|fwhm)(?:\s*[-+]\s*peak\d+_\1)+\s*")


def pattern(session, parameter: str, names: Sequence[str], clear: Optional[Dict[str, np.ndarray]] = None) -> Optional[Pattern]:
    """None without values, or where the peak is almost nowhere taller than the noise."""
    table, lost = map_table(session, parameter, clear)
    values = table.to_numpy(dtype=float)
    there = np.isfinite(values)
    if not there.any() or (lost and there.sum() < 3):
        return None
    x, y = np.meshgrid(np.asarray(table.columns, dtype=float), np.asarray(table.index, dtype=float))
    low, middle, high = (float(v) for v in np.quantile(values[there], [0.05, 0.5, 0.95]))
    label, unit = parameter_label(parameter, names)
    if _DISTANCE.fullmatch(session.custom_parameter_expressions.get(parameter, "")):
        unit = CM
    below = _below_the_line(session, parameter)
    needs = names[below - 1] if below else "one of its peaks" if parameter in session.custom_parameter_expressions else "the peak"
    if there.sum() > 1 and np.ptp(values[there]) == 0:
        return Pattern(parameter, label, unit, low, middle, high, "constant", "", 0.0, np.where(there, 0.5, np.nan), lost, needs)

    ranks = np.full(values.shape, np.nan)
    ranks[there] = (rankdata(values[there]) - 0.5) / there.sum()
    order, kind = spatial_order(ranks)
    trend, together = (_trend(ranks, x, y), _together(ranks, x, y)) if kind in ("clear", "weak") else ("", "")
    where = ", ".join(([f"higher {trend}"] if trend else []) + ([f"the highest values are around {together}"] if together else []))
    return Pattern(parameter, label, unit, low, middle, high, kind, where, order, ranks, lost, needs)


def spatial_order(ranks: np.ndarray) -> Tuple[float, str]:
    """Moran's I between neighbours, 0 as if shuffled and 1 for a smooth map, and what it says: "clear", "weak" or "none",
    or "few" where not even a perfect slope could be told from chance."""
    there = np.isfinite(ranks)
    one, other = _neighbours(there)
    chance, smoothest = _by_chance(there.shape, there.tobytes()) if len(one) <= _FEW_PAIRS else (3.0 / math.sqrt(len(one)), 1.0)
    if smoothest <= chance:
        return 0.0, "few"
    z = ranks[there] - ranks[there].mean()
    order = float(np.mean(z[one] * z[other]) / np.mean(z ** 2))
    return order, "none" if order < max(FAINT, chance) else "clear" if order >= 0.35 else "weak"


FAINT = 0.05            # less order than this nobody would see, even where a large map shows that it is not chance
_FEW_PAIRS = 400


def _neighbours(there: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The pairs of pixels side by side that both have a value, numbered as in ``values[there]``."""
    number_of = np.where(there, np.cumsum(there).reshape(there.shape) - 1, -1)
    one = np.concatenate([number_of[1:].ravel(), number_of[:, 1:].ravel()])
    other = np.concatenate([number_of[:-1].ravel(), number_of[:, :-1].ravel()])
    both = (one >= 0) & (other >= 0)
    return one[both], other[both]


@functools.lru_cache(maxsize=32)
def _by_chance(shape: Tuple[int, int], there: bytes) -> Tuple[float, float]:
    """What Moran's I of a small map reaches by chance, in one of 740 shuffled ones (3 σ for a large map), and with
    the smoothest order there can be."""
    pixels = np.frombuffer(there, dtype=bool).reshape(shape)
    one, other = _neighbours(pixels)
    if not len(one):
        return 1.0, 0.0
    y, x = np.nonzero(pixels)
    z = np.arange(len(x)) - (len(x) - 1) / 2
    shuffled = np.random.default_rng(0).permuted(np.tile(z, (5000, 1)), axis=1)
    by_chance = np.quantile(np.mean(shuffled[:, one] * shuffled[:, other], axis=1), 1 - 1 / 740)
    slopes = [z[np.argsort(np.lexsort(keys))] for keys in ((y, x), (x, y), (x, x + y))]
    return float(by_chance / np.mean(z ** 2)) + 1e-9, float(max(np.mean(slope[one] * slope[other]) for slope in slopes) / np.mean(z ** 2))


def _trend(ranks: np.ndarray, x: np.ndarray, y: np.ndarray) -> str:
    """The direction of a slope over the whole map; empty when a plane does not describe it."""
    there = np.isfinite(ranks)
    unit = lambda axis: (axis - axis.mean()) / (np.ptp(axis) or 1.0)
    plane = np.column_stack([unit(x)[there], unit(y)[there], np.ones(there.sum())])
    slopes, *_ = np.linalg.lstsq(plane, ranks[there], rcond=None)
    left = ranks[there] - plane @ slopes
    if 1.0 - left.var() / ranks[there].var() < 0.3:
        return ""
    steepest = np.abs(slopes[:2]).max()
    side = {"x": ("on the left (small x)", "on the right (large x)"), "y": ("at the bottom (small y)", "at the top (large y)")}
    return " and ".join(side[axis][int(slope > 0)] for slope, axis in ((slopes[1], "y"), (slopes[0], "x"))
                        if abs(slope) > 0.4 * steepest)


def _together(ranks: np.ndarray, x: np.ndarray, y: np.ndarray) -> str:
    """Where the top tenth of the pixels is, if most of them touch each other."""
    top = np.nan_to_num(ranks, nan=0.0) > 0.9
    groups, count = ndimage.label(top, structure=np.ones((3, 3)))
    if not count or top.sum() < 5:
        return ""
    sizes = np.bincount(groups.ravel())[1:]
    largest = groups == 1 + int(np.argmax(sizes))
    if sizes.max() < 0.6 * top.sum():
        return ""
    # The middle of the group is not a pixel: a digit more than the size of the map deserves is enough.
    digits = max(0, 2 - math.floor(math.log10(max(np.ptp(x), np.ptp(y)))))
    return place(round(float(x[largest].mean()), digits), round(float(y[largest].mean()), digits))


def related(found: Sequence[Pattern], session) -> List[Tuple[str, str, float]]:
    """Fitted parameters that rise and fall together across the pixels (Spearman), the closest first."""
    fitted = [p for p in found if p.parameter not in session.custom_parameter_expressions]
    pairs = []
    for i, a in enumerate(fitted):
        for b in fitted[i + 1:]:
            both = np.isfinite(a.ranks) & np.isfinite(b.ranks)
            if both.sum() < 10 or not a.ranks[both].std() or not b.ranks[both].std():
                continue
            rho = float(np.corrcoef(a.ranks[both], b.ranks[both])[0, 1])
            if abs(rho) >= 0.5:
                pairs.append((a.label, b.label, rho))
    return sorted(pairs, key=lambda pair: -abs(pair[2]))[:5]
