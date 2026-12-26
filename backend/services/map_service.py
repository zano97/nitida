"""
The map analysis of a session: the job, its results, and refits of single pixels.

``session.map_results`` holds one table per parameter (rows y, columns x),
``session.map_info`` how they were obtained and ``session.map_failed`` why a pixel
has no result. All three always describe the same run: they are replaced together
when a job ends, and only by the job that is still the current one.
"""

from __future__ import annotations

import copy
import itertools
import logging
import math
import re
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from core import fitting, peak_engine as engine
from core.expressions import CONSTANTS, ExpressionError, evaluate, identifier, names_used
from core.fitting import (
    LOW_BASELINE, MAX_PEAKS, FitError, FitSpec, Seed, SpectrumFit, fit_spectrum,
)
from core.map_analysis import (
    Cancelled, fit_map, parameter_names, pixel_limits, popt_to_text, quality, ratio_expressions,
)
from core.preprocess import Preprocessing, Processed, background_settings, crop_mask
from services.fitting_service import (
    curves, fit_conditions, now_utc, pixel_at, processed_spectrum, spec_from_record, spec_from_request, store_fit,
)

logger = logging.getLogger(__name__)

# Tables of a map that come from the fit itself (the others are expressions).
_FIT_TABLES = ("fit_redchi", "r_squared", "popt_json", "noise")


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------

class MapJob:
    """One run of the analysis. ``status``: running, completed, cancelled or error."""

    def __init__(self) -> None:
        self.id = str(uuid.uuid4())
        self.status = "running"
        self.progress = 0.0
        self.message: Optional[str] = None
        self.stop = False


class MapRunning(Exception):
    """Only one analysis at a time on a dataset."""


def _request(session, body) -> Tuple[FitSpec, Preprocessing, str]:
    """What to fit, on spectra prepared how, and where the starting peaks come from."""
    if body.peaks or body.initial_params:
        spec, source = spec_from_request(body), "peak table"
    else:
        spec, source = spec_from_record(session.fit_info), "the last fit of the Fit page"
        if spec is None:
            raise FitError("No peaks to fit. Fit one spectrum on the Fit page first.")
    prep = Preprocessing.from_session(session)
    if body.background_params is not None:
        prep = prep._replace(background=background_settings(body.background_params.model_dump()))
    if body.excluded_regions is not None:
        prep = prep._replace(excluded_regions=tuple((float(a), float(b)) for a, b in body.excluded_regions))
    if body.crop_min is not None and body.crop_max is not None:
        prep = prep._replace(crop=(body.crop_min, body.crop_max))
    return spec, prep, source


def start_map(session, body) -> MapJob:
    """Validate the request and start the analysis in the background."""
    pixel = pixel_at(session)
    spec, prep, source = _request(session, body)
    sample = fit_conditions(session, pixel, prep), bool(session.custom_sample_coords)
    job = MapJob()
    with session.lock:       # a double click arrives as two requests at once
        if session.map_running:
            raise MapRunning("Map analysis already running")
        session.map_job = job
    threading.Thread(target=_work, daemon=True, name="map-fit",
                     args=(session, job, spec, prep, pixel, body.use_reference_point, source, body.rows, sample)).start()
    return job


def cancel_map(session) -> bool:
    job = session.map_job
    if job is None or job.status != "running":
        return False
    job.stop = True
    return True


def _work(session, *args) -> None:
    """The thread of a job: the session stays in memory until the result is on its way to the disk."""
    with session.in_use():
        _run(session, *args)
        session.request_save()


def _run(session, job: MapJob, spec: FitSpec, prep: Preprocessing, pixel: int,
         use_neighbours: bool, source: str, rows: List[str], sample: Tuple[Dict[str, Any], bool]) -> None:
    def progress(fraction: float) -> None:
        job.progress = max(job.progress, min(float(fraction), 1.0))

    def stopped() -> bool:
        return job.stop or session.map_job is not job

    try:
        fit = fit_map(session.spectra, spec, prep, pixel, use_neighbours=use_neighbours,
                      progress=progress, cancelled=stopped)
        info = dict(fit.info, fitted_at=now_utc(), rows=rows)
        info["reference"]["start_source"] = source
        with session.lock:
            if stopped():
                raise Cancelled()
            _store(session, fit.results, info, fit.failed)
            if session.fit_info is None or session.fit_info["fit_context"].get("of_map"):
                # No spectrum was fitted alone yet: the Fit page shows the one this map began with.
                store_fit(session, fit.reference, fit.spectrum, *sample, rows, of_map=True)
            job.progress, job.status = 1.0, "completed"
    except Cancelled:
        job.status = "cancelled"
    except FitError as exc:
        job.status, job.message = "error", str(exc)
    except Exception as exc:  # noqa: BLE001 - the user must see it, not a frozen progress bar
        logger.exception("map analysis failed")
        job.status, job.message = "error", f"The map analysis failed: {exc}"


def _store(session, results: Dict[str, pd.DataFrame], info: Dict[str, Any], failed: Dict[int, str]) -> None:
    ratios, number = ratio_expressions(info["spec"]["num_peaks"]), _name_peaks(session.map_info, info)
    own, info["own_parameters"] = _own_parameters(session, info, {identifier(name) for name in (*results, *ratios)}, number)
    session.map_results, session.map_info, session.map_failed = results, info, failed
    session.refitted_points = {}
    session.custom_parameter_expressions = {**ratios, **own}
    recalculate_custom(session)
    session.map_results_version += 1
    session.invalidate_mva(of_map=True)


# ---------------------------------------------------------------------------
# The peaks and the user's own parameters on the next map
# ---------------------------------------------------------------------------

_OF_A_PEAK = re.compile(r"(?<!\w)(?:peak(\d+)_(pos|amp|fwhm|eta)|ratio_p(\d+)_p(\d+))(?!\w)")
_MOVED = 10.0           # cm^-1: as far as a peak may be moved and stay the same, what rigid limits leave around its place
_KNOWN_PEAKS = 100      # as many are remembered, those of the last maps


def _name_peaks(before: Optional[Dict[str, Any]], info: Dict[str, Any]) -> Dict[int, int]:
    """Give each peak of a new map its id: under it the page keeps what the user typed for that peak, ranges and titles.

    Returns: number in the last map -> number in this one, of the peaks that are in both.
    """
    count, reference = info["spec"]["num_peaks"], info["reference"]
    peaks = [{"name": name or "", "start": start["position"], "width": start["width"], "position": peak["position"], "fwhm": peak["fwhm"]}
             for name, start, peak in zip([*info["spec"]["labels"], *[""] * count], reference["start"], reference["peaks"])]
    known, last = (before["known_peaks"], before["spec"]["num_peaks"]) if before else ([], 0)
    same = same_peaks(known, peaks, last)
    ids = {j: known[i]["id"] for i, j in same.items()}
    peaks = [{"id": ids.get(j) or uuid.uuid4().hex, **peak} for j, peak in enumerate(peaks)]
    info["peak_ids"] = [peak["id"] for peak in peaks]
    info["known_peaks"] = [*peaks, *(peak for i, peak in enumerate(known) if i not in same)][:_KNOWN_PEAKS]
    return {i + 1: j + 1 for i, j in same.items() if i < last}


def same_peaks(known: List[Dict[str, Any]], peaks: List[Dict[str, Any]], last: int) -> Dict[int, int]:
    """Index in ``known`` -> index in ``peaks``, of the peaks that are the same. The first ``last`` of ``known`` were in the last map.

    First those that start where they were found ("Use as start values", or that undone), then those that start in the same
    place or have the same name, the ones of the last map before the older ones. Then those on the same band, closer than
    half of its FWHM. Then a peak of the last map that was moved further, but not past another one that is still there, nor
    with another name.
    """
    same: Dict[int, int] = {}
    if not known:
        return same
    old, new = ({key: np.array([peak[key] for peak in some]) for key in peaks[0]} for some in (known, peaks))
    change = lambda was, now: np.abs(old[was][:, None] - new[now])

    def match(may_be: np.ndarray, difference: np.ndarray) -> None:
        """Pair those that are left so that they differ least. One that stays alone counts 1."""
        left = may_be.copy()
        left[list(same)], left[:, list(same.values())] = False, False
        same.update((int(i), int(j)) for i, j in zip(*linear_sum_assignment(np.where(left, difference, 1.0))) if left[i, j])

    same_number = 0.006                         # the page sends two decimals
    taken_over = np.minimum(np.maximum(change("position", "start"), change("fwhm", "width")),
                            np.maximum(change("start", "position"), change("width", "fwhm"))) < same_number
    here = change("start", "start") < same_number
    named = (old["name"][:, None] == new["name"]) & (new["name"] != "")
    other = (old["name"][:, None] != "") & (new["name"] != "") & ~named
    away, recent = np.minimum(change("start", "start"), change("position", "position")), (np.arange(len(known)) < last)[:, None]
    for sure in (taken_over & recent, here & named & recent, here & named, (here | named) & recent, here | named | taken_over):
        match(sure, (away + change("width", "width")) / 1e5)
    # The square: of neighbours that were all moved to one side none is taken for the next one. The FWHM: nor a narrow
    # peak for the wide one that it stands on. Two that moved to the edge of their reach count more than one that did not
    # move and one that stays alone.
    wider = np.minimum(np.abs(np.log2(old["fwhm"][:, None] / new["fwhm"])), 2.0)
    unlike = lambda reach: ((away / reach) ** 2 + wider / 2) / 1.5
    band = np.minimum(old["fwhm"][:, None], new["fwhm"]) / 2
    match(away <= np.where(recent & ~other, band, np.minimum(band, _MOVED)), unlike(band) + 0.25 * ~recent)
    past = np.zeros(away.shape, dtype=bool)
    for i, j in same.items():
        past |= (old["start"][:, None] - old["start"][i]) * (new["start"] - new["start"][j]) < 0
    match(recent & ~other & ~past & (away <= _MOVED), unlike(_MOVED))
    return same


def _own_parameters(session, info: Dict[str, Any], taken: set, number: Dict[int, int]) -> Tuple[Dict[str, str], List[str]]:
    """The user's formulas for a new map, and what became of them. ``number``: see ``_name_peaks``.

    A formula follows its peaks, not their numbers: "peak2_pos - peak1_pos" would be another
    distance after the peak table was sorted, or got one more peak in between.
    """
    automatic = ratio_expressions(MAX_PEAKS)
    mine = {name: text for name, text in session.custom_parameter_expressions.items() if automatic.get(name) != text}
    if not mine:
        return {}, []
    before = session.map_info
    shapes = [before["spec"]["peak_shape"], info["spec"]["peak_shape"]]
    called = {identifier(name): name for name in mine}
    own: Dict[str, str] = {}
    told: List[str] = []

    def in_this_map(m: re.Match) -> str:
        if m[0] in called:
            return m[0]
        if m[1]:
            return f"peak{number[int(m[1])]}_{m[2]}"
        first, second = number[int(m[3])], number[int(m[4])]
        return f"ratio_p{first}_p{second}" if first < second else f"(peak{first}_amp / peak{second}_amp)"

    for name, text in mine.items():                 # each one after those it is made of
        used = names_used(text) - set(called)
        gone = sorted({int(n) for m in map(_OF_A_PEAK.fullmatch, used) if m for n in (m[1], m[3], m[4]) if n} - set(number))
        lost = next((called[one] for one in names_used(text) if one in called and called[one] not in own), None)
        why = ""
        if name not in automatic and identifier(name) in taken:
            why = "this map has a result of that name"
        elif lost:
            why = f'it is made of "{lost}"'
        elif gone:
            places = " or ".join(f"{before['reference']['peaks'][n - 1]['position']:z.0f}" for n in gone)
            why = f"this map has no peak near {places} cm⁻¹"
        else:
            follows = _OF_A_PEAK.sub(in_this_map, text)
            try:
                missing = sorted(names_used(follows) - taken - set(called))
                why = f"this map has no {missing[0]}" if missing else ""
            except ExpressionError:
                why = "it would be too long with the numbers its peaks have in this map"
            if not why:
                own[name] = follows
        if why:
            told.append(f'"{name}" was left out: {why}. Its formula was {text}')
        elif own[name] != text:
            told.append(f'"{name}" follows its peaks, which have other numbers in this map: {own[name]}')
        if name in own and shapes[0] != shapes[1] and {"amp", "fwhm"} <= {m[2] for m in map(_OF_A_PEAK.fullmatch, used) if m}:
            told.append(f'"{name}" was made for {shapes[0].capitalize()} peaks, and the ones of this map are '
                        f"{shapes[1].capitalize()}. If it is an area, its formula must change: {own[name]}")
    return own, told


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def finite(value) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def grid_json(table: pd.DataFrame) -> List[List[Optional[float]]]:
    """A table as nested lists, ``None`` where a pixel has no value."""
    values = table.to_numpy(dtype=float)
    cells = values.astype(object)
    cells[~np.isfinite(values)] = None
    return cells.tolist()


def visible_parameters(session) -> List[str]:
    return [name for name in session.map_results if name != "popt_json"]


def above_noise(session, parameter: str) -> pd.DataFrame:
    """The table of a parameter, without the pixels where a peak it is made of cannot be told from the noise."""
    return session.map_results[parameter].where(np.isfinite(tables_above_noise(session)[parameter]))


def _spacing(session, shift: np.ndarray) -> float:
    """Between the points that were fitted: the steps of a spectrometer change along its axis."""
    fitted = shift[crop_mask(shift, map_preprocessing(session))]
    return float(np.median(np.diff(fitted))) if len(fitted) > 1 else math.nan


HEIGHT_RATIO = re.compile(r"\s*(peak\d+_amp)\s*/\s*peak(\d+)_amp\s*")


def tables_above_noise(session) -> Dict[str, np.ndarray]:
    """All of them at once. The position and the width found where a peak is lost are those of the noise.
    A ratio of heights needs only the peak below the line: a D/G of almost 0 says that there are no defects."""
    values, index = _base_tables(session), session.spectra
    spacing = np.full(values["noise"].shape, np.nan)
    for group in index.groups():
        spacing[index.iy[group.pixels], index.ix[group.pixels]] = _spacing(session, group.shift)
    heights = {name: table for name, table in values.items() if name.endswith("_amp")}
    for j in range(1, session.map_num_peaks + 1):
        clear = fitting.above_noise(values[f"peak{j}_amp"], values[f"peak{j}_fwhm"], spacing, values["noise"])
        for name in [name for name in values if name.startswith(f"peak{j}_")]:
            values[name] = np.where(clear, values[name], np.nan)
    for name, expression in session.custom_parameter_expressions.items():
        ratio = HEIGHT_RATIO.fullmatch(expression)
        values[name] = evaluate(expression, {**values, ratio[1]: heights[ratio[1]]} if ratio else values)
    return values


# ---------------------------------------------------------------------------
# Custom parameters
# ---------------------------------------------------------------------------

def _base_tables(session) -> Dict[str, np.ndarray]:
    return {name: table.to_numpy(dtype=float) for name, table in session.map_results.items()
            if name != "popt_json" and name not in session.custom_parameter_expressions}


def recalculate_custom(session) -> None:
    """Every custom parameter again, in the order they were created."""
    values = _base_tables(session)
    template = next(iter(session.map_results.values()))
    for name, expression in list(session.custom_parameter_expressions.items()):
        try:
            grid = evaluate(expression, values)
        except ExpressionError as exc:       # e.g. peak4_amp, and the new map has 3 peaks
            logger.info("custom parameter %r dropped: %s", name, exc)
            del session.custom_parameter_expressions[name]
            session.map_results.pop(name, None)
            continue
        values[name] = grid
        session.map_results[name] = pd.DataFrame(grid, index=template.index, columns=template.columns)


def add_custom_parameter(session, name: Optional[str], expression: str) -> str:
    """Create (or redefine) a custom parameter. Returns its name."""
    stored = session.custom_parameter_expressions
    taken = {identifier(n) for n in session.map_results}
    name = (name or "").strip() or next(n for n in map("custom_{}".format, itertools.count(1)) if n not in taken)
    fitted = {n for n in session.map_results if n not in stored}
    if name in fitted:
        raise ExpressionError(f"'{name}' is a result of the fit. Choose another name.")
    if identifier(name) in CONSTANTS:
        raise ExpressionError(f"'{name}' is already the name of a constant. Choose another name.")
    same = next((n for n in session.map_results if n != name and identifier(n) == identifier(name)), None)
    if same is not None:
        raise ExpressionError(f"In a formula '{name}' would be written like '{same}'. Choose another name.")
    # A parameter may use the others, but not itself, not even through them.
    pending, seen = names_used(expression), set()
    while pending:
        used = pending.pop()
        if used == identifier(name):
            raise ExpressionError(f"'{name}' cannot be defined through itself.")
        for other, text in stored.items():
            if identifier(other) == used and other not in seen:
                seen.add(other)
                pending |= names_used(text)
    available = {n: t.to_numpy(dtype=float) for n, t in session.map_results.items()
                 if n not in ("popt_json", name)}
    evaluate(expression, available)          # raises before anything changes
    order = {n: t for n, t in stored.items() if n != name}
    # Whatever was built on the old definition comes after the new one.
    users = {n for n in order if depends_on(n, identifier(name), order)}
    with session.lock:
        session.custom_parameter_expressions = {
            **{n: t for n, t in order.items() if n not in users}, name: expression,
            **{n: t for n, t in order.items() if n in users},
        }
        recalculate_custom(session)
        session.map_results_version += 1
        if stored.get(name, expression) != expression:
            session.invalidate_mva(of_map=True)        # made of the values it had before
    return name


def own_formulas(session) -> Dict[str, str]:
    """The parameters the user made, without the ratios every map comes with."""
    automatic = ratio_expressions(MAX_PEAKS)
    return {name: text for name, text in session.custom_parameter_expressions.items() if automatic.get(name) != text}


def remove_custom_parameter(session, name: str) -> None:
    formulas = own_formulas(session)
    if name not in formulas:
        raise ExpressionError(f"There is no parameter '{name}' of your own in this map.")
    user = next((n for n in formulas if n != name and depends_on(n, identifier(name), formulas)), None)
    if user:
        raise ExpressionError(f"'{user}' is made of '{name}'. Remove '{user}' first.")
    with session.lock:
        ratios = ratio_expressions(session.map_num_peaks)
        rest = {n: text for n, text in session.custom_parameter_expressions.items() if n != name}
        session.custom_parameter_expressions = {**rest, name: ratios[name]} if name in ratios else rest       # its own meaning again
        session.map_results.pop(name)
        recalculate_custom(session)
        session.map_results_version += 1
        session.invalidate_mva(of_map=True)


def depends_on(name: str, target: str, expressions: Dict[str, str]) -> bool:
    used = names_used(expressions[name])
    return target in used or any(depends_on(other, target, expressions)
                                 for other in expressions if other != name and identifier(other) in used)


# ---------------------------------------------------------------------------
# One pixel
# ---------------------------------------------------------------------------

def map_pixel(session, x: float, y: float) -> int:
    if session.map_results is None:
        raise FitError("No map results available")
    return pixel_at(session, x, y)


def _cell(session, pixel: int) -> Tuple[int, int]:
    return int(session.spectra.iy[pixel]), int(session.spectra.ix[pixel])


def pixel_popt(session, pixel: int) -> Optional[np.ndarray]:
    """The stored solution of a pixel, None if it has no result."""
    text = session.map_results["popt_json"].iat[_cell(session, pixel)]
    return np.array([float(v) for v in text.split(",")]) if isinstance(text, str) else None


def map_preprocessing(session) -> Preprocessing:
    """How the spectra of the current map were prepared (not the settings of now)."""
    record = (session.map_info or {}).get("preprocessing")
    return Preprocessing.from_description(record) if record else Preprocessing.from_session(session)


def map_is_stale(session) -> bool:
    """The background, the crop or the cosmic-ray setting changed after the map was made."""
    record = (session.map_info or {}).get("preprocessing")
    return record is not None and record != Preprocessing.from_session(session).describe()


def point_parameters(session, x: float, y: float) -> Dict[str, Any]:
    with session.lock:       # all of it from one map, also when the next one ends meanwhile
        pixel = map_pixel(session, x, y)
        cell, popt = _cell(session, pixel), pixel_popt(session, pixel)
        shape, original = session.map_shape, session.refitted_points.get(pixel)
        x, y = session.spectra.coords(pixel)
        peaks, notices = [], []
        if popt is not None:
            k = engine.params_per_peak(shape)
            params = engine.popt_to_params(shape, popt)
            stopped, sunk = _limits_reached(session, pixel)
            spacing, noise = _spacing(session, session.spectra.spectrum(pixel)[0]), session.map_results["noise"].iat[cell]
            for i in range(session.map_num_peaks):
                quad = params[k * i:k * (i + 1)]
                if not fitting.above_noise(quad[0], quad[2], spacing, noise):
                    notices.append(fitting.lost_in_noise(i + 1, quad[1]))
                peaks.append({
                    "amplitude": float(quad[0]), "position": float(quad[1]), "fwhm": float(quad[2]),
                    "eta": float(quad[3]) if k == 4 else (1.0 if shape == "lorentzian" else 0.0),
                    "sigma": abs(float(popt[4 * i + 2])),
                    "at_limit": (original["at_limit"][i] if original
                                 else [name for (name, _column), at in zip(_LIMITED, stopped[i]) if at]),
                })
            if sunk:
                notices.append(LOW_BASELINE)
        return {
            "x": x, "y": y,
            "fitted": popt is not None,
            "reason": None if popt is not None else session.map_failed.get(pixel, "this pixel has no result"),
            "popt": None if popt is None else popt.tolist(),
            "num_peaks": session.map_num_peaks,
            "peak_shape": shape,
            "method": session.map_info["spec"]["method"],
            "peaks": peaks,
            # Where a refit can start when the pixel has no result of its own.
            "reference": [{"position": p["position"], "fwhm": p["fwhm"], "amplitude": p["amplitude"]}
                          for p in session.map_info["reference"]["peaks"]],
            "limits": session.map_info["limits"],
            "warnings": original["warnings"] if original else notices,
            "r_squared": finite(session.map_results["r_squared"].iat[cell]),
            "refitted": original is not None,
            "without_limits": original is not None and original["without_limits"],
            "original": original and {**{name: (value if isinstance(value, str) else finite(value))
                                         for name, value in original["values"].items()},
                                      "refit_count": original["count"]},
        }


def _refit_spec(session, body) -> FitSpec:
    """The model stays the one of the map: a table cannot mix shapes or numbers of peaks."""
    if session.map_info is None:
        return spec_from_request(body)
    count, shape = session.map_num_peaks, session.map_shape
    spec = spec_from_request(body) if body.peaks or body.initial_params else None
    if (spec or body).num_peaks != count:
        raise FitError(f"The map was fitted with {count} peaks: this pixel needs {count} too.")
    if spec:
        return spec._replace(shape=shape)
    peaks = session.map_info["reference"]["peaks"]
    return spec_from_record(session.map_info)._replace(
        seeds=tuple(Seed(p["position"], p["fwhm"], p["eta"]) for p in peaks))


def refit_pixel(session, body) -> Dict[str, Any]:
    """Fit one spectrum again and, if there is a map, put the result in it."""
    pixel = pixel_at(session, body.x, body.y)
    results = session.map_results
    spectrum = processed_spectrum(session, pixel, map_preprocessing(session))
    fit = fit_spectrum(spectrum.shift, spectrum.intensity, _refit_spec(session, body))
    if results is not None:
        with session.lock:
            if session.map_results is not results:
                raise FitError("The map was replaced while this pixel was being fitted.")
            _write_pixel(session, pixel, fit)
    return _refit_answer(session, fit, spectrum)


def _refit_answer(session, fit: SpectrumFit, spectrum: Processed) -> Dict[str, Any]:
    fitted, _peaks = curves(spectrum.shift, fit.spec.shape, fit.popt)
    return {
        "success": True,
        "popt": fit.popt.tolist(),
        "peaks": fit.peaks(),
        "r_squared": fit.stats["r_squared"],
        "warnings": fit.warnings,
        "raman_shift": spectrum.shift.tolist(),
        "intensity": spectrum.intensity.tolist(),
        "fitted": fitted.tolist(),
        "map_results_version": session.map_results_version,
    }


def _tables_of_fit(session) -> List[str]:
    names = parameter_names(session.map_num_peaks, session.map_shape)
    return [name for name in (*names, *_FIT_TABLES) if name in session.map_results]


def _write_pixel(session, pixel: int, fit: SpectrumFit) -> None:
    cell = _cell(session, pixel)
    entry = session.refitted_points.setdefault(pixel, {
        "values": {name: session.map_results[name].iat[cell] for name in _tables_of_fit(session)},
        "failure": session.map_failed.get(pixel), "count": 0,
    })
    entry["count"] += 1
    # A refit has limits of its own, or none but the automatic ones: where it stopped at one, only it can tell.
    entry["at_limit"], entry["warnings"] = [peak["at_limit"] for peak in fit.peaks()], fit.warnings
    entry["without_limits"] = not any(fit.spec.limits) and fit.spec.max_shift is None
    before = _limits_reached(session, pixel)
    values: Dict[str, Any] = {"fit_redchi": fit.stats["redchi"], "r_squared": fit.stats["r_squared"],
                              "popt_json": popt_to_text(fit.popt), "noise": fit.noise}
    for peak in fit.peaks():
        name = f"peak{peak['index']}"
        values.update({f"{name}_pos": peak["position"], f"{name}_amp": peak["amplitude"],
                       f"{name}_fwhm": peak["fwhm"], f"{name}_eta": peak["eta"]})
    _set_cells(session, cell, values)
    session.map_failed.pop(pixel, None)
    _changed(session, before, _limits_reached(session, pixel))


def revert_pixel(session, x: float, y: float) -> None:
    """Give a refitted pixel back what the map analysis had found there."""
    with session.lock:
        pixel = map_pixel(session, x, y)
        entry = session.refitted_points.pop(pixel, None)
        if entry is None:
            raise FitError("This point was not refitted")
        before = _limits_reached(session, pixel)
        _set_cells(session, _cell(session, pixel), entry["values"])
        if entry["failure"] is not None:
            session.map_failed[pixel] = entry["failure"]
        _changed(session, before, _limits_reached(session, pixel))


def _set_cells(session, cell: Tuple[int, int], values: Dict[str, Any]) -> None:
    for name in _tables_of_fit(session):
        table = session.map_results[name].copy()     # a plot may be reading the old one
        table.iat[cell] = values[name]
        session.map_results[name] = table


_LIMITED = (("amplitude", "amp"), ("position", "pos"), ("fwhm", "fwhm"))
_COUNTED = [(name, "pixels_at_limit") for name, _column in _LIMITED] + [("amplitude", "pixels_at_zero"), ("amplitude", "pixels_off_scale")]


def _limits_reached(session, pixel: int) -> Tuple[np.ndarray, bool]:
    """What a pixel adds to the numbers of ``_COUNTED``, a row per peak: 1 where its height, position or FWHM stands at a limit
    of the map. With a height of 0 there is no such peak, and nothing of it has stopped at a limit: only the number for that
    counts it. And whether the baseline stands at its limit."""
    reached = np.zeros((session.map_num_peaks, len(_COUNTED)), dtype=int)
    popt = pixel_popt(session, pixel)
    if popt is None:
        return reached, False
    cell, k = _cell(session, pixel), engine.params_per_peak(session.map_shape)
    values = np.array([[session.map_results[f"peak{j + 1}_{column}"].iat[cell] for _name, column in _LIMITED]
                       for j in range(session.map_num_peaks)])
    there = values[:, :1] != 0
    reached[:, 3:4] = ~there
    spectrum = processed_spectrum(session, pixel, map_preprocessing(session))
    try:
        lo, hi = pixel_limits(spectrum, spec_from_record(session.map_info), [Seed(*anchor) for anchor in session.map_info["anchors"]])
    except FitError:         # the map had no result here, only the refit has
        return reached, False
    low, high = (limit[:-1].reshape(-1, k)[:, :len(_LIMITED)] for limit in (lo, hi))
    reached[:, :3] = there & (low < high) & ((values == low) | (values == high))
    of_the_user = [limits["amplitude"]["max"] is not None for limits in session.map_info["limits"]]
    reached[:, 4] = reached[:, 0] & (values[:, 0] == high[:, 0]) & ~np.array(of_the_user)
    return reached, bool(popt[-1] <= lo[-1])


def _changed(session, before: Tuple[np.ndarray, bool], now: Tuple[np.ndarray, bool]) -> None:
    """A pixel has other values; ``before`` and ``now``: the limits it stood at and stands at (see ``_limits_reached``)."""
    recalculate_custom(session)
    index = session.spectra
    r_squared = session.map_results["r_squared"].to_numpy(dtype=float)[index.iy, index.ix]
    limits = copy.deepcopy(session.map_info["limits"])
    for limit, row in zip(limits, now[0] - before[0]):
        for (name, number), more in zip(_COUNTED, row):
            limit[name][number] += int(more)
    session.map_info = {**session.map_info, "limits": limits,
                        "baseline_at_limit": session.map_info.get("baseline_at_limit", 0) + now[1] - before[1],
                        **quality(index, r_squared, session.map_failed)}
    session.map_results_version += 1
    session.invalidate_mva(of_map=True)
