"""
Settings files ("presets"): everything needed to repeat an analysis on another file.

A file has the processing of the spectra (cosmic rays, background, crop) and the fit:
method, peak shape and the whole peak table, with the start, the label and the limits
of every peak. What is missing stays in the analysis as it is: the built-in presets only
have peaks. Version 1.1 had the same sections but was always written without peaks, shape
and limits; such a file still loads, with a note that says so.

Widths are FWHM in cm^-1.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from pydantic import ValidationError

from models.schemas import BackgroundMethod, BackgroundParams, FitSettings, PeakRow

FILE_VERSION = "2.0"
_LIMITS = ("amplitude", "position", "width")


class SettingsError(ValueError):
    """The file cannot be used; the message is written for the user."""


class LoadedSettings(NamedTuple):
    session: Dict[str, Any]          # what SessionData.apply_settings takes
    fit: FitSettings                 # for the Fit page; what the file does not say is not set in it
    notes: List[str]                 # what the user should know


def build_settings(session, fit: Optional[FitSettings] = None, name: Optional[str] = None) -> Dict[str, Any]:
    """The settings of a session as a JSON-ready dictionary.

    ``fit`` is the peak table of the interface. Without it the last fit is stored, so a
    file never silently comes without peaks when there are some.
    """
    fit = fit or fit_settings_of(session)
    rows = fit.peaks
    active = [row for row in rows if row.enabled]
    crop = session.crop_min is not None and session.crop_max is not None
    return {
        "metadata": {
            "export_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version": FILE_VERSION,
            "app_name": "Nitida",
            **({"name": name} if name else {}),
        },
        "cosmic_ray_removal": session.cosmic_ray_removal,
        "background_subtraction": {
            "enabled": session.background_subtracted,
            "params": BackgroundParams(**session.background_params).model_dump(mode="json"),
            "excluded_regions": [list(region) for region in session.excluded_regions],
        },
        "spectrum_cropping": {
            "enabled": crop,
            "params": [session.crop_min, session.crop_max] if crop else {},
        },
        "fitting": {
            "method": fit.method.value,
            "peak_shape": fit.peak_shape.value,
            "num_peaks": len(active) or fit.num_peaks,
            "max_shift": fit.max_shift,
            "detection": {**fit.detection.model_dump(), "count": fit.num_peaks},
        },
        "manual_peaks": {
            "enabled": bool(rows),
            "peak_data": [row.model_dump(exclude={"limits"}) for row in rows],
            "use_rigid_constraints": fit.use_rigid_constraints,
            "constraints": {str(i): row.limits for i, row in enumerate(rows) if row.limits},
        },
    }


_PROCESSING = ("cosmic_ray_removal", "background_subtraction", "spectrum_cropping")


def on_top_of(before: Optional[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Any]:
    """``settings`` for the next file, after others that were waiting for it: what these do not
    mention stays as the others wanted it, as on a file that is loaded."""
    return {**{name: part for name, part in (before or {}).items() if name in _PROCESSING}, **settings}


def in_use(session, settings: Dict[str, Any]) -> Dict[str, Any]:
    """``settings`` with the processing as the session uses it, for the pages that show it.
    What the file does not mention stays out."""
    names = {name for name in _PROCESSING if name in settings}
    if "background_subtraction" in names:
        names.add("cosmic_ray_removal")       # one page, one "Applied" for both
    used = build_settings(session)
    return {**settings, **{name: used[name] for name in names}}


def fit_settings_of(session) -> FitSettings:
    """The peak table that repeats the last fit of the session."""
    info = session.fit_info
    if not info:
        return FitSettings(method=session.fit_method, peak_shape=session.peak_shape)
    spec = info["spec"]
    labels = list(spec["labels"]) + [None] * len(info["start"])
    return FitSettings(
        method=spec["method"], peak_shape=spec["peak_shape"], num_peaks=spec["num_peaks"],
        max_shift=spec["max_shift"], use_rigid_constraints=spec["use_rigid_constraints"],
        peaks=[PeakRow(position=start["position"], width=start["width"], amplitude=peak["amplitude"],
                       label=label, limits=spec["rigid_constraints"].get(str(i)))
               for i, (start, peak, label) in enumerate(zip(info["start"], info["peaks"], labels))],
    )


# ---------------------------------------------------------------------------
# Reading. A file can come from anywhere: whatever is wrong in it is said in the words
# of the screen, and before anything has changed.
# ---------------------------------------------------------------------------

_BACKGROUND_WORDS = {
    "degree": "polynomial degree", "lambda_val": "smoothness λ", "ratio": "convergence ratio",
    "iterations": "number of iterations", "window_size": "window size", "num_points": "baseline points",
}
_PEAK_WORDS = {"width": "FWHM", "amplitude": "height", "label": "name", "enabled": "on/off switch"}
_FIT_WORDS = {"peak_shape": "peak shape", "num_peaks": "number of peaks", "max_shift": "maximum shift",
              "detection": "auto-detect settings"}


def _refused(what: str) -> SettingsError:
    return SettingsError(f"This settings file cannot be used: {what}.")


def _part(parent: Dict[str, Any], name: str, what: str, kind: type = dict):
    """An entry that has to be a dictionary (or a list); empty when it is missing."""
    value = parent.get(name)
    if value is None:
        return kind()
    if not isinstance(value, kind):
        raise _refused(f"{what} cannot be read")
    return value


_LIMIT_WORDS = {"ge": "be at least", "gt": "be more than", "le": "be at most", "lt": "be less than"}


def _checked(model, values: Dict[str, Any], what: str, words: Dict[str, str]):
    """``model(**values)``, or an error that names the wrong entry."""
    try:
        return model(**values)
    except ValidationError as exc:
        wrong = exc.errors()[0]
        field = str(wrong["loc"][0])
        limit = [f"must {text} {wrong['ctx'][key]:g}" for key, text in _LIMIT_WORDS.items()
                 if key in wrong.get("ctx", {}) and len(wrong["loc"]) == 1]
        raise _refused(f"{what}: the {words.get(field, field)} {limit[0] if limit else 'cannot be used'}") from None


def _two_numbers(value: Any, what: str) -> Tuple[float, float]:
    try:
        low, high = (float(v) for v in value)
    except (TypeError, ValueError):
        low = high = math.nan
    if not (math.isfinite(low) and math.isfinite(high)):
        raise _refused(f"{what} must be two numbers")
    return low, high


def _read_crop(section: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if not section.get("enabled"):
        return None
    limits = section.get("params")
    if isinstance(limits, dict):
        limits = [limits.get("min"), limits.get("max")]
    low, high = _two_numbers(limits, "the crop")
    if low >= high:
        raise _refused(f"the crop starts at {low:g} and ends at {high:g} cm⁻¹")
    return low, high


def read_settings(settings: Any) -> LoadedSettings:
    """Check a settings dictionary and split it. Raises ``SettingsError``."""
    if not isinstance(settings, dict) or not isinstance(settings.get("metadata"), dict):
        raise SettingsError("This is not a Nitida settings file.")
    if "fitting" not in settings:
        raise _refused("the fitting section is missing")
    state: Dict[str, Any] = {}
    background = _part(settings, "background_subtraction", "the background section")
    if background:
        params = _checked(BackgroundParams, _part(background, "params", "the background parameters"),
                          "background", _BACKGROUND_WORDS)
        state["background_params"] = params.model_dump(mode="json")
        state["background_subtracted"] = bool(background.get("enabled")) and params.method != BackgroundMethod.none
        regions = _part(background, "excluded_regions", "the excluded regions", list)
        state["excluded_regions"] = [tuple(sorted(_two_numbers(region, "each of the excluded regions")))
                                     for region in regions]
    crop = _part(settings, "spectrum_cropping", "the crop section")
    if crop:
        state["crop"] = _read_crop(crop)
    if "cosmic_ray_removal" in settings:
        state["cosmic_ray_removal"] = bool(settings["cosmic_ray_removal"])

    fit, notes = _read_fit(settings)
    if "method" in fit.model_fields_set:
        state["fit_method"] = fit.method.value
    if "peak_shape" in fit.model_fields_set:
        state["peak_shape"] = fit.peak_shape.value
    return LoadedSettings(state, fit, notes)


def _read_row(number: int, peak: Any, limits: Any = None) -> PeakRow:
    if not isinstance(peak, dict):
        raise _refused(f"peak {number} of the table cannot be read")
    if not isinstance(limits or {}, dict):
        raise _refused(f"the limits of peak {number} cannot be read")
    own = {name: limits[name] for name in _LIMITS if (limits or {}).get(name) is not None}
    return _checked(PeakRow, {**peak, "limits": own or None}, f"peak {number}", _PEAK_WORDS)


def _read_fit(settings: Dict[str, Any]) -> Tuple[FitSettings, List[str]]:
    fitting = _part(settings, "fitting", "the fitting section")
    table = _part(settings, "manual_peaks", "the peak table")
    limits = _part(table, "constraints", "the limits of the peaks")
    rows = [_read_row(i + 1, peak, limits.get(str(i)))
            for i, peak in enumerate(_part(table, "peak_data", "the peak table", list))]
    if not rows:       # the built-in presets, and files of older versions
        words = {"position": "position", "width": "width", "assignment": "label", "height": "amplitude"}
        found = _part(settings["peaks"], "filtered_peaks", "the peak table", list) if settings.get("peaks") else []
        rows = [_read_row(i, {new: peak[old] for old, new in words.items() if peak.get(old) is not None}
                          if isinstance(peak, dict) else peak) for i, peak in enumerate(found, 1)]
    without_peaks = not rows and str(settings["metadata"].get("version")) != FILE_VERSION
    said: Dict[str, Any] = {name: fitting[name] for name in ("method", "peak_shape") if fitting.get(name)}
    if "max_shift" in fitting:
        said["max_shift"] = fitting["max_shift"]
    # Older versions wrote "no rigid limits" also after a fit with them.
    if "use_rigid_constraints" in table and not without_peaks:
        said["use_rigid_constraints"] = bool(table["use_rigid_constraints"])
    detection = dict(_part(fitting, "detection", "the auto-detect settings"))
    number = fitting.get("num_peaks")
    # How many peaks to look for. Older versions only knew how many there are.
    if "count" in detection:
        said["num_peaks"] = detection.pop("count")
    elif number and not rows:
        said["num_peaks"] = number
    if detection:
        said["detection"] = detection
    fit = _checked(FitSettings, {**said, "peaks": rows}, "fitting", _FIT_WORDS)
    notes = []
    if without_peaks:
        notes.append(
            "This file was saved by an older version, which did not store the peaks, their shape and their limits"
            + (f" (it only says there were {number})" if number else "")
            + ": these stay as they are on the Fit page. Set them again and save the preset once more: from now on "
              "they are included.")
    return fit, notes


def _preset(material: str, peaks: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "metadata": {"preset_type": "built-in", "material": material, "version": FILE_VERSION},
        "fitting": {"method": "lmfit", "num_peaks": len(peaks)},
        "peaks": {"filtered_peaks": peaks},
    }


def get_built_in_presets() -> Dict[str, Dict[str, Any]]:
    """Starting points for common materials."""
    return {
        "Graphene (D+G bands)": _preset("Graphene", [
            {"position": 1350, "assignment": "D band", "height": 1000, "width": 50},
            {"position": 1580, "assignment": "G band", "height": 1500, "width": 30},
        ]),
        "MoS₂ (E¹₂g + A₁g)": _preset("MoS2", [
            {"position": 383, "assignment": "E2g", "width": 5},
            {"position": 408, "assignment": "A1g", "width": 6},
        ]),
        "Silicon (520 cm⁻¹)": _preset("Silicon", [
            {"position": 520, "assignment": "Si-Si", "height": 2000, "width": 10},
        ]),
        "Diamond (1332 cm⁻¹)": _preset("Diamond", [
            {"position": 1332, "assignment": "C-C", "height": 3000, "width": 5},
        ]),
    }
