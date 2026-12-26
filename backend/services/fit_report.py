"""
Excel output of the fits, and the report of the conditions they were made with.

The sheet "Fit conditions" (in the single-spectrum and in the map workbook) holds
everything needed to repeat the analysis: how the spectra were prepared, where each
peak started, within which limits, with which engine, and how it went. It is read
from the record stored WITH the results, never from the current settings.
"""

from __future__ import annotations

import io
import math
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.fitting import default_max_shift
from services.fitting_service import now_utc

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CONDITIONS_SHEET = "Fit conditions"

_BACKGROUND_PARAMETERS = {
    "degree": "Polynomial degree",
    "lambda_val": "Smoothness λ",
    "ratio": "Convergence ratio",
    "iterations": "Iterations",
    "window_size": "Window size (points)",
    "num_points": "Anchor points",
    "smoothing": "Smoothing",
    "non_negative": "Negative values set to zero",
}
_ENGINES = {"lmfit": "Enhanced (lmfit, many starting points)",
            "curve_fit": "Standard (scipy curve_fit, one starting point)"}
_SHAPES = {"lorentzian": "Lorentzian", "gaussian": "Gaussian", "voigt": "pseudo-Voigt"}
_QUANTITIES = {"position": "position", "fwhm": "FWHM", "amplitude": "amplitude"}

Section = Tuple[str, List[Tuple[str, Any]]]


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def finite(value) -> Optional[float]:
    """float, or None for missing / NaN / inf (an empty cell: Excel rejects NaN)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def cell(value):
    """Python value -> cell content: words for booleans, plain text for the rest."""
    if value is None:
        return None
    if isinstance(value, Enum):
        value = value.value          # "arPLS", not "BackgroundMethod.arPLS"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return finite(value)
    # openpyxl raises on control characters.
    return "".join(ch for ch in str(value) if ch in "\t\n" or ord(ch) >= 32).strip()


def plain_text(row) -> None:
    """User text stays text: openpyxl turns any string starting with "=" into a formula,
    so a peak called "=D band" would open as an error in Excel."""
    for item in row:
        if isinstance(item.value, str):
            item.data_type = "s"


def append(sheet, values: Sequence[Any]) -> None:
    """Add a row."""
    sheet.append([cell(v) for v in values])
    plain_text(sheet[sheet.max_row])


def bold_row(sheet, row: int) -> None:
    from openpyxl.styles import Font
    for item in sheet[row]:
        item.font = Font(bold=True)


def fit_columns(sheet, widest: int = 48, rows: Optional[int] = None) -> None:
    """Columns as wide as their texts; ``rows`` = how many rows to look at (all)."""
    from openpyxl.utils import get_column_letter
    for number, column in enumerate(sheet.iter_cols(max_row=rows), start=1):
        longest = max((len(str(c.value)) for c in column if c.value is not None), default=0)
        sheet.column_dimensions[get_column_letter(number)].width = min(max(10, longest + 2), widest)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def preparation(prep: Dict[str, Any]) -> Section:
    """From the record of ``Preprocessing.describe``."""
    rows: List[Tuple[str, Any]] = [("Cosmic rays removed", prep["cosmic_ray_removal"])]
    background = prep["background"]
    rows.append(("Background subtracted", cell(background["method"]) if background else False))
    for key, value in (background or {}).items():
        if key != "method":
            rows.append((_BACKGROUND_PARAMETERS.get(key, key), value))
    if background:
        regions = "; ".join(f"{a:g} to {b:g}" for a, b in prep["excluded_regions"])
        rows.append(("Regions left out of the background (cm⁻¹)", regions or "none"))
    low, high = prep["crop"] or (None, None)
    rows.append(("Crop min (cm⁻¹)", "full range" if low is None else low))
    rows.append(("Crop max (cm⁻¹)", "full range" if high is None else high))
    return "Spectrum preparation", rows


def _model(spec: Dict[str, Any], start_source: str, start: List[Dict[str, float]]) -> Section:
    if spec["max_shift"] is None:
        reach = sorted({round(default_max_shift(s["width"]), 1) for s in start})
        shift = "automatic: ±" + (f"{reach[0]:g}" if len(reach) == 1 else f"{reach[0]:g} to {reach[-1]:g}") \
            if reach else "automatic"
    else:
        shift = f"±{spec['max_shift']:g}"
    return "Fit", [
        ("Method", _ENGINES.get(spec["method"], spec["method"])),
        ("Peak shape", _SHAPES.get(spec["peak_shape"], spec["peak_shape"])),
        ("Number of peaks", spec["num_peaks"]),
        ("Baseline", "one constant, fitted together with the peaks"),
        ("Starting peaks", start_source),
        ("Rigid constraints", spec["use_rigid_constraints"]),
        ("Largest shift without a position limit (cm⁻¹)", shift),
    ]


_TABLE_HEADER = [
    "Peak", "Assignment", "Start position (cm⁻¹)", "Start FWHM (cm⁻¹)",
    "Position min (cm⁻¹)", "Position max (cm⁻¹)", "FWHM min (cm⁻¹)", "FWHM max (cm⁻¹)",
    "Amplitude min", "Amplitude max", "Limits set by the user",
]


def _peak_rows(start, limits, labels, last_column) -> List[List[Any]]:
    rows = []
    for i, limit in enumerate(limits):
        own = [word for name, word in _QUANTITIES.items() if limit[name]["user"]]
        low, high = limit["amplitude"]["min"], limit["amplitude"]["max"]
        rows.append([
            i + 1, labels[i] if i < len(labels) else None,
            start[i]["position"], start[i]["width"],
            limit["position"]["min"], limit["position"]["max"],
            limit["fwhm"]["min"], limit["fwhm"]["max"],
            low, "5 × the intensity range" if high is None else high,
            ", ".join(own) or "none (automatic)", last_column[i],
        ])
    return rows


def write_sections(sheet, sections: Sequence[Section]) -> None:
    from openpyxl.styles import Alignment
    for title, rows in sections:
        append(sheet, [title])
        bold_row(sheet, sheet.max_row)
        for name, value in rows:
            append(sheet, [name, value])
            sheet.cell(sheet.max_row, 2).alignment = Alignment(horizontal="left", wrap_text=True, vertical="top")
        sheet.append([])


def write_conditions(sheet, sections: List[Section], table_header: List[str], table: List[List[Any]]) -> None:
    write_sections(sheet, sections)
    append(sheet, ["Peaks: start and limits"])
    bold_row(sheet, sheet.max_row)
    append(sheet, table_header)
    bold_row(sheet, sheet.max_row)
    for row in table:
        append(sheet, row)
    fit_columns(sheet)


def _origin(session, app_version: str) -> List[Tuple[str, Any]]:
    return [
        ("Application", f"Nitida {app_version}"),
        ("Exported at (UTC)", now_utc()),
        ("Data file", session.data_name),
        ("Data format", session.data_format),
    ]


def single_fit_conditions(session, labels: Sequence[Optional[str]], app_version: str):
    """``(sections, table header, table rows)`` of the fit in the session."""
    info = session.fit_info
    context, spec = info["fit_context"], info["spec"]
    x, y = context["sample_coords"]
    which: List[Tuple[str, Any]] = []
    if session.data_mode == "map":
        which = [("Spectrum x (µm)", x), ("Spectrum y (µm)", y),
                 ("Spectrum chosen by", "map centre (default)" if context["sample_is_default"] else "the user")]
    elif session.data_mode == "collection":
        which = [("Spectrum", " · ".join(filter(None, [f"#{x:g}", session.spectrum_name(x)]))),
                 ("Spectrum chosen by", "the one in the middle (default)" if context["sample_is_default"] else "the user")]
    sections: List[Section] = [
        ("Data", _origin(session, app_version) + which + [("Fitted at (UTC)", context["fitted_at"])]),
        preparation(info["conditions"]["preprocessing"]),
        _model(spec, info["start_source"], info["start"]),
        ("Result", [
            ("R²", info["r_squared"]), ("Reduced χ²", info["redchi"]),
            ("Converged", bool(info["stats"]["success"])),
            ("Notes", " ".join(info["warnings"]) or "none"),
        ]),
    ]
    names = list(labels) or list(spec["labels"])
    reached = [", ".join(peak["at_limit"]) or "none" for peak in info["peaks"]]
    table = _peak_rows(info["start"], [peak["limits"] for peak in info["peaks"]], names, reached)
    return sections, _TABLE_HEADER + ["Limits reached"], table


def map_conditions(session, labels: Sequence[Optional[str]], app_version: str):
    """The same report for the map in the session."""
    from services.map_service import own_formulas
    info = session.map_info
    spec, reference = info["spec"], info["reference"]
    refitted = [session.spectra.coords(pixel) for pixel in session.refitted_points]
    failed = info["pixels_failed"]
    result: List[Tuple[str, Any]] = [
        ("Pixels", info["pixels"]), ("Pixels fitted", info["pixels_fitted"]), ("Pixels without a result", failed),
    ]
    result += [(f"… because {reason}", count) for reason, count in info["failure_reasons"].items()]
    result += [
        ("Median R²", info["r_squared_median"]), ("Lowest R²", info["r_squared_min"]),
        ("Pixels where the baseline stopped at its limit", info.get("baseline_at_limit", 0)),
        ("Pixels refitted by hand", len(refitted)),
    ]
    if refitted:
        shown = "; ".join(f"({x:g}, {y:g})" for x, y in refitted[:200])
        result.append(("Refitted pixels (x, y)", shown + ("; …" if len(refitted) > 200 else "")))
    result.append(("Calculation time (s)", info["seconds"]))
    title, model = _model(spec, reference["start_source"], reference["start"])
    model[0] = ("Method", info["engine"])
    sections: List[Section] = [
        ("Data", _origin(session, app_version) + [("Fitted at (UTC)", info["fitted_at"])]),
        preparation(info["preprocessing"]),
        (title, model),
        ("Reference spectrum (fitted first; every pixel starts from it)", [
            ("x (µm)", reference["x"]), ("y (µm)", reference["y"]), ("R²", reference["r_squared"]),
            ("Notes", " ".join(info["warnings"]) or "none"),
        ]),
        ("Result", result),
    ]
    if formulas := own_formulas(session):
        sections.append(("Parameters made by the user", list(formulas.items())))
    names = list(labels) or list(spec["labels"])
    start = [{"position": peak["position"], "width": peak["fwhm"]} for peak in reference["peaks"]]
    counted = (("position", "pixels_at_limit", "position"), ("fwhm", "pixels_at_limit", "FWHM"),
               ("amplitude", "pixels_at_limit", "amplitude"), ("amplitude", "pixels_at_zero", "amplitude 0 (no such peak)"))
    at_limit = [", ".join(f"{word}: {limit[name][number]}" for name, number, word in counted if limit[name][number]) or "none"
                for limit in info["limits"]]
    table = _peak_rows(reference["start"], info["limits"], names, at_limit)
    header = _TABLE_HEADER + ["Pixels at a limit", "Reference position (cm⁻¹)", "Reference FWHM (cm⁻¹)"]
    table = [row + [found["position"], found["width"]] for row, found in zip(table, start)]
    return sections, header, table


# ---------------------------------------------------------------------------
# Workbook of the single-spectrum fit
# ---------------------------------------------------------------------------

def fit_workbook(session, labels: Sequence[Optional[str]], data_label: Optional[str], app_version: str) -> bytes:
    """Sheets "Peaks" (one row per peak), "Fit info" (statistics) and "Fit conditions"."""
    from openpyxl import Workbook

    info = session.fit_info
    context, stats = info["fit_context"], info["stats"]
    shape = context["peak_shape"]

    book = Workbook()
    peaks = book.active
    peaks.title = "Peaks"
    width_header = {"gaussian": "Sigma σ (cm⁻¹)", "lorentzian": "HWHM γ (cm⁻¹)"}.get(shape)
    header = ["Peak", "Assignment", "Position (cm⁻¹)", "Amplitude", "FWHM (cm⁻¹)"]
    header += [width_header] if width_header else ["Eta (Lorentzian fraction)"]
    header += ["Area", "Standard error of the position (cm⁻¹)", "Standard error of the amplitude",
               "Standard error of the FWHM (cm⁻¹)"]
    header += [] if width_header else ["Standard error of eta"]
    append(peaks, header + ["Stopped at a limit"])
    for i, peak in enumerate(info["peaks"]):
        append(peaks, [
            peak["index"], (labels[i] if i < len(labels) else None) or "",
            peak["position"], peak["amplitude"], peak["fwhm"],
            peak["sigma"] if width_header else peak["eta"], peak["area"],
            *(peak["stderr"][name] for name in ("position", "amplitude", "fwhm", *([] if width_header else ["eta"]))),
            ", ".join(_QUANTITIES.get(name, name) for name in peak["at_limit"]),
        ])

    sheet = book.create_sheet("Fit info")
    append(sheet, ["Quantity", "Value"])
    prep = info["conditions"]["preprocessing"]
    x, y = context["sample_coords"]
    rows = [
        ("R²", stats["r_squared"]), ("Reduced χ²", stats["redchi"]), ("χ²", stats["chisqr"]),
        ("AIC", stats["aic"]), ("BIC", stats["bic"]), ("RMSE", stats["rmse"]),
        ("Data points", stats["ndata"]), ("Free parameters", stats["nvarys"]),
        ("Function evaluations", stats["nfev"]), ("Converged", bool(stats["success"])),
        ("Baseline (global offset)", float(session.fit_params[-1])),
        ("Number of peaks", len(info["peaks"])),
        ("Method", context["method"]), ("Peak shape", shape),
        ("Sample x", x), ("Sample y", y),
        ("Sample point", "map centre (default)" if context["sample_is_default"] else "selected by the user"),
        ("Data mode", context["data_mode"]), ("Data format", session.data_format),
    ]
    if name := session.spectrum_name(x):
        rows.append(("Sample name", name))
    if data_label:
        rows.append(("Data file / label", data_label))
    rows.append(("Background subtracted", cell(prep["background"]["method"]) if prep["background"] else False))
    if prep["crop"]:
        rows += [("Crop min (cm⁻¹)", prep["crop"][0]), ("Crop max (cm⁻¹)", prep["crop"][1])]
    rows += [
        ("Fitted at (UTC)", context["fitted_at"]), ("Exported at (UTC)", now_utc()),
        ("Application", "Nitida"), ("App version", app_version),
    ]
    for row in rows:
        append(sheet, row)
    for each in (peaks, sheet):
        bold_row(each, 1)
        each.freeze_panes = "A2"
        fit_columns(each)

    write_conditions(book.create_sheet(CONDITIONS_SHEET), *single_fit_conditions(session, labels, app_version))
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()
