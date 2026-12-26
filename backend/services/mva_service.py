"""
The Multivariate page and a session: the spectra it works on, the features made of them,
the jobs that work on the features, and the results they deliver.

Everything is counted by pixel number, the one of ``session.spectra``: the rows of a
feature matrix, the values of the map, the classes, and what a click on a chart asks for.
"""

from __future__ import annotations

import logging
import threading
import uuid
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from core.expressions import ExpressionError, evaluate
from core.multivariate import MvaError
from core.multivariate.feature_builder import (
    Band, FeatureMatrix, band_table, check_names, chosen_bands, equal_bands, resample,
)
from core.peak_engine import worker_count
from core.preprocess import Preprocessing, process_many
from core.spectra import SpectraIndex
from models.schemas import FeatureMatrixRequest
from services.fit_report import preparation
from services.map_service import map_is_stale

logger = logging.getLogger(__name__)

_BLOCK = 256        # spectra per thread at a time


class Gone(MvaError):
    """Something that is not there any more: the data changed, or it was only in memory."""


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------

class Spectra(NamedTuple):
    """The spectra as the Fit page and the map work on them, all on the same points."""
    shift: np.ndarray
    intensity: np.ndarray           # a row per spectrum that can be used
    pixels: np.ndarray              # the pixel number of every row
    left_out: Dict[int, str]        # pixel -> why it has no row
    notes: List[str]


class _Prepared:
    """The spectra of a dataset, prepared with the settings used last."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.settings: Optional[Preprocessing] = None
        self.spectra: Optional[Spectra] = None


# Preparing takes seconds on a large map, and every choice of features starts from the same
# spectra. An entry is gone when its dataset is.
_prepared: "weakref.WeakKeyDictionary[SpectraIndex, _Prepared]" = weakref.WeakKeyDictionary()
_prepared_lock = threading.Lock()


def spectra_of(session) -> Spectra:
    index, settings = session.spectra, Preprocessing.from_session(session)
    if index is None:
        raise MvaError("Load a file first.")
    with _prepared_lock:
        entry = _prepared.setdefault(index, _Prepared())
    with entry.lock:                                    # a second request waits for the first
        if entry.settings != settings:
            entry.settings = entry.spectra = None       # room for the new ones
            entry.spectra = _prepare(index, settings)
            entry.settings = settings
        return entry.spectra


def _prepare(index: SpectraIndex, settings: Preprocessing) -> Spectra:
    blocks = [(number, slice(start, start + _BLOCK)) for number, group in enumerate(index.groups())
              for start in range(0, len(group.pixels), _BLOCK)]

    def work(block):
        group, rows = index.groups()[block[0]], block[1]
        return process_many(group.shift, group.intensity[rows], settings)

    with ThreadPoolExecutor(max_workers=worker_count(len(blocks))) as pool:
        done = list(pool.map(work, blocks))

    left_out: Dict[int, str] = {}
    parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []         # shift, spectra, pixels
    for number, group in enumerate(index.groups()):
        mine = [result for (owner, _rows), result in zip(blocks, done) if owner == number]
        shift, spectra = mine[0][0], np.vstack([part for _shift, part, _failed in mine])
        failed = {block * _BLOCK + row: why for block, (_shift, _part, rows) in enumerate(mine)
                  for row, why in rows.items()}
        if len(shift) < 2:
            failed = dict.fromkeys(range(len(spectra)), "the crop leaves no data points")
        else:
            with np.errstate(invalid="ignore"):
                flat = ~(np.ptp(spectra, axis=1) > 0)
            failed = {**dict.fromkeys(np.flatnonzero(flat).tolist(), "the spectrum is flat"), **failed}
        pixels = group.pixels
        if failed:
            left_out.update({int(pixels[row]): why for row, why in failed.items()})
            spectra, pixels = (np.delete(table, list(failed), axis=0) for table in (spectra, pixels))
        if len(pixels):
            parts.append((shift, spectra, pixels))
    if not parts:
        raise MvaError(f"None of the spectra can be used: {reasons(left_out)[0]['reason']}.")
    return _together(parts, left_out)


def _together(parts, left_out: Dict[int, str]) -> Spectra:
    """One table for all. Spectra on another axis are interpolated on the one most of them have."""
    shift, spectra, pixels = max(parts, key=lambda part: len(part[2]))
    if len(parts) == 1:
        return Spectra(shift, spectra, pixels, left_out, [])
    low, high = max(axis[0] for axis, *_ in parts), min(axis[-1] for axis, *_ in parts)
    common = shift[(shift >= low) & (shift <= high)]
    if len(common) < 2:
        raise MvaError("The spectra have no range of Raman shift in common.")
    pixels = np.concatenate([part[2] for part in parts])
    order = np.argsort(pixels)
    table = np.vstack([resample(axis, values, common) for axis, values, _pixels in parts])
    note = (f"The spectra have {len(parts)} different Raman-shift axes. They were interpolated on "
            f"{len(common)} common points from {common[0]:g} to {common[-1]:g} cm⁻¹.")
    return Spectra(common, table[order], pixels[order], left_out, [note])


def reasons(left_out: Dict[int, str]) -> List[Dict[str, Any]]:
    """Why spectra were left out, the most frequent reason first."""
    return [{"reason": reason, "count": count} for reason, count in Counter(left_out.values()).most_common()]


# ---------------------------------------------------------------------------
# Pixels and the map
# ---------------------------------------------------------------------------

def map_index(session) -> Optional[SpectraIndex]:
    """Where the pixels are, or None: only the spectra of a map have a place."""
    return session.spectra if session.data_mode == "map" else None


def spectrum_of(session, pixel: int) -> Tuple[np.ndarray, np.ndarray]:
    """As the methods see it; as it was measured if they cannot use it."""
    if not 0 <= pixel < len(session.spectra):
        raise Gone("There is no spectrum with this number.")
    spectra = spectra_of(session)
    if pixel in spectra.left_out:
        return session.spectra.spectrum(pixel)
    return spectra.shift, spectra.intensity[np.searchsorted(spectra.pixels, pixel)]


def map_values(session, parameter: str) -> np.ndarray:
    """A map parameter, or an expression of them, by pixel number; NaN where there is no result."""
    if not session.map_results:
        raise MvaError("There are no peak parameters yet. Run the map analysis first.")
    tables = {name: table for name, table in session.map_results.items() if name != "popt_json"}
    if parameter in tables:
        table = tables[parameter].to_numpy(dtype=float)
    else:
        table = evaluate(parameter, {name: each.to_numpy(dtype=float) for name, each in tables.items()})
    index = session.spectra
    return table[index.iy, index.ix]


def map_notes(session) -> List[str]:
    """The map stays when the spectra change: what is made of both would mix the two without a word."""
    return ["The background, the crop or the cosmic ray removal changed after the map analysis: its parameters are "
            "those of the spectra before. Run it again to renew them."] if map_is_stale(session) else []


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

CHANGED = "The data changed while the features were being built. Run the method again."
_OF_A_BAND = {"mean": "mean", "median": "median", "sum": "sum", "integral": "area (integral)", "max": "maximum"}


def _of_spectra(session, body) -> FeatureMatrix:
    settings, spectra = Preprocessing.from_session(session), spectra_of(session)
    notes = [*spectra.notes]
    if body.mode == "full_spectra":
        table, kind, axis = spectra.intensity, "shift", spectra.shift
        names = [f"{shift:.6g} cm⁻¹" for shift in axis]
        columns = [("Intensity at every Raman shift", f"{axis[0]:g} to {axis[-1]:g} cm⁻¹")]
    else:
        kind, options = "band", body.bands
        bands = list(_bands(options, spectra.shift))
        table, names, axis = band_table(spectra.shift, spectra.intensity, bands, options.aggregator)
        columns = [("Value of a band", _OF_A_BAND[options.aggregator]),
                   *((name, f"{band.low:g} to {band.high:g} cm⁻¹") for name, band in zip(names, bands))]
        end = spectra.shift[-1] if options.uniform_stop is None else options.uniform_stop
        if options.submode == "uniform" and bands[-1].high < end:
            left = " to ".join(f"{round(limit, 1):zg}" for limit in (bands[-1].high, end))
            notes.append(f"{left} cm⁻¹ is in no band: a last one would be narrower than the others.")
    return FeatureMatrix(table, spectra.pixels, kind, names, axis, spectra.left_out, notes, body,
                         _made_of(settings.describe(), columns, spectra.left_out, notes))


def _made_of(prepared: Dict[str, Any], columns, left_out: Dict[int, str], notes: List[str]):
    """How the features came about: how the spectra were prepared, and what was made of them."""
    return [preparation(prepared), ("Features", [
        *(("Note", note) for note in notes),
        *((f"Spectra left out: {each['reason']}", each["count"]) for each in reasons(left_out)), *columns])]


def _bands(options, shift: np.ndarray):
    if options.submode == "uniform":
        start, stop, size = options.uniform_start, options.uniform_stop, options.uniform_size
        if size is None:
            raise MvaError("Enter the size of a band.")
        return equal_bands(shift[0] if start is None else start, shift[-1] if stop is None else stop, size)
    if options.submode == "custom":
        if not options.custom:
            raise MvaError("Add at least one band.")
        return chosen_bands(Band(band.min, band.max, band.name) for band in options.custom)
    if not options.keypoints:
        raise MvaError("Add at least one keypoint.")
    return chosen_bands(Band(point.shift - point.tolerance, point.shift + point.tolerance,
                             f"{point.shift:g} ± {point.tolerance:g}") for point in options.keypoints)


def _of_peaks(session, body) -> FeatureMatrix:
    options = body.peak_params
    if not options.parameters and not options.derived:
        raise MvaError("Select at least one peak parameter.")
    names = [options.labels.get(name, name) for name in options.parameters] + [d.name for d in options.derived]
    check_names(names)
    chosen = [*options.parameters, *(feature.expression for feature in options.derived)]
    table = np.column_stack([map_values(session, text) for text in chosen])
    missing = ~np.isfinite(table)
    left_out = {int(pixel): session.map_failed.get(int(pixel), f"no value for {names[np.argmax(missing[pixel])]}")
                for pixel in np.flatnonzero(missing.any(axis=1))}
    pixels = np.flatnonzero(~missing.any(axis=1))
    if not len(pixels):
        raise MvaError("No pixel has a value for all of these features.")
    notes = map_notes(session)
    columns = [(name, session.custom_parameter_expressions.get(text, text)) for name, text in zip(names, chosen)]
    return FeatureMatrix(table[pixels], pixels, "param", names, np.array(names), left_out, notes, body,
                         _made_of(session.map_info["preprocessing"], columns, left_out, notes))


def _features(session, body) -> FeatureMatrix:
    return (_of_peaks if body.mode == "peak_params" else _of_spectra)(session, body)


def _same(a: FeatureMatrix, b: FeatureMatrix) -> bool:
    return a.request == b.request and np.array_equal(a.pixels, b.pixels) and np.array_equal(a.X, b.X)


def _changed_since(session, before: Tuple[int, int], of_map: bool) -> bool:
    """``before``: ``session.mva_changes`` of then. What is made of the spectra alone does not mind another map."""
    return session.mva_changes != before if of_map else session.mva_changes[0] != before[0]


def build_features(session, body) -> Tuple[str, FeatureMatrix]:
    """Builds the features and keeps them in the session, under the number that is returned."""
    before = session.mva_changes
    matrix = _features(session, body)
    with session.lock:
        if _changed_since(session, before, matrix.of_map):
            raise MvaError(CHANGED)
        matrices = session.mva_feature_matrices
        matrix_id = next((known_id for known_id, known in matrices.items() if _same(known, matrix)), None)
        if matrix_id is None:
            used = {model["feature_matrix_id"] for model in session.get_mva_registry().list()}
            used |= {job["feature_matrix_id"] for job in session.mva_jobs.values() if job["status"] == "running"}
            for unused in set(matrices) - used:
                del matrices[unused]
            matrix_id = str(uuid.uuid4())
            matrices[matrix_id] = matrix
        return matrix_id, matrices[matrix_id]


def features_of(session, matrix_id: str) -> FeatureMatrix:
    matrix = session.mva_feature_matrices.get(matrix_id)
    if matrix is None:
        raise Gone("These features are no longer available. Run the method again.")
    return matrix


def class_rows(session, matrix: FeatureMatrix, names: List[str], members: List[List[int]],
               ) -> Tuple[np.ndarray, np.ndarray, int]:
    """The rows of the chosen pixels, the number of the class of each, and how many have no row."""
    if len(names) < 2:
        raise MvaError("Define at least two classes.")
    for name in names:
        if not name:
            raise MvaError("Give every class a name.")
        if names.count(name) > 1:
            raise MvaError(f"Two classes are called '{name}'. Give them different names.")
    owner = np.full(len(session.spectra), -1)
    for number, (name, pixels) in enumerate(zip(names, members)):
        chosen = np.unique(np.array(pixels, dtype=int))
        if not len(chosen):
            raise MvaError(f"The class '{name}' has no spectra.")
        if chosen[0] < 0 or chosen[-1] >= len(owner):
            raise MvaError(f"The spectra are numbered from 0 to {len(owner) - 1}: "
                           f"{chosen[-1] if chosen[-1] >= len(owner) else chosen[0]} in '{name}' is not one of them.")
        taken = chosen[owner[chosen] >= 0]
        if len(taken):
            raise MvaError(f"Spectrum #{taken[0]} is in two classes, '{names[owner[taken[0]]]}' and '{name}'.")
        owner[chosen] = number
    truth = owner[matrix.pixels]
    rows = np.flatnonzero(truth >= 0)
    return rows, truth[rows], int(np.sum(owner >= 0)) - len(rows)


# ---------------------------------------------------------------------------
# Jobs and results
# ---------------------------------------------------------------------------

Report = Callable[[str], None]          # what is being done right now


class _Unwanted(Exception):
    """The user stopped the job, or its features are not those of the session any more."""


def model_of(session, model_id: str) -> Dict[str, Any]:
    model = session.get_mva_registry().get(model_id)
    if model is None:
        raise Gone("This result is no longer available. Run the method again.")
    return model


def source_of(session, body) -> Tuple[str, FeatureMatrix, Optional[Dict[str, Any]]]:
    """The features a method works on, and the result whose scores it takes instead of them, if any."""
    if body.source_model_id is None:
        return body.feature_matrix_id, features_of(session, body.feature_matrix_id), None
    before = session.mva_changes
    model = model_of(session, body.source_model_id)
    matrix_id = model["feature_matrix_id"]
    matrix = session.mva_feature_matrices.get(matrix_id)
    if matrix is None:
        # They are not saved with a result. What would change them removes the result too: they come out the same.
        matrix_id, matrix = build_features(session, FeatureMatrixRequest(**model["request"]))
        if _changed_since(session, before, matrix.of_map):
            raise MvaError(CHANGED)
    return matrix_id, matrix, model["artifact"]


def start_job(session, matrix_id: str, matrix: FeatureMatrix, method: str,
              compute: Callable[[Report], Dict[str, Any]], of_map: bool = False) -> str:
    """``compute(report)`` in the background; what it returns is a result of the session, with the number of the
    job. ``of_map``: it reads the map, also where the features are of the spectra."""
    of_map = of_map or matrix.of_map
    job_id = str(uuid.uuid4())
    job = {"id": job_id, "status": "running", "message": "Starting", "error": None, "feature_matrix_id": matrix_id}
    with session.lock:
        if session.mva_feature_matrices.get(matrix_id) is not matrix:
            raise MvaError(CHANGED)
        before = session.mva_changes
        session.mva_jobs[job_id] = job

    def check() -> None:
        if job["status"] != "running" or _changed_since(session, before, of_map):
            raise _Unwanted()

    entry = {"method": method, "feature_matrix_id": matrix_id, "request": matrix.request.model_dump(), "of_map": of_map}
    threading.Thread(target=_work, args=(session, job, entry, compute, check), daemon=True,
                     name=f"multivariate-{method}").start()
    return job_id


def job_of(session, job_id: str) -> Dict[str, Any]:
    job = session.mva_jobs.get(job_id)
    if job is None and session.get_mva_registry().get(job_id):          # from before the program was closed
        return {"status": "completed", "message": "", "error": None}
    if job is None:
        raise Gone("This calculation is not running any more. Run the method again.")
    return job


def stop_job(session, job_id: str) -> bool:
    """It gives up at the next step; what a library computes in one go runs to its end for nothing."""
    with session.lock:
        job = session.mva_jobs.get(job_id)
        if job is None or job["status"] != "running":
            return False
        job["status"] = "cancelled"
        return True


def _work(session, job: Dict[str, Any], entry: Dict[str, Any], compute, check: Callable[[], None]) -> None:
    def report(message: str) -> None:
        check()
        job["message"] = message

    def failed(sentence: str) -> None:
        if job["status"] == "running":
            job.update(error=sentence, status="error")

    with session.in_use():
        try:
            artifact = compute(report)
            with session.lock:              # what makes it outdated comes before, or removes it
                check()
                session.get_mva_registry().put(job["id"], **entry, artifact=artifact)
                job.update(status="completed", message="")
            session.request_save()
        except _Unwanted:
            failed("The data changed while the method was running. Run it again.")
        except (MvaError, ExpressionError) as exc:
            failed(str(exc))
        except Exception as exc:  # noqa: BLE001 - the user must see it, not a progress bar that never ends
            logger.exception("%s failed", entry["method"])
            failed(f"The calculation failed ({type(exc).__name__}: {exc}).")
