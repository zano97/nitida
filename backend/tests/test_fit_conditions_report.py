"""
The sheet "Fit conditions" in the workbook of a fit and in that of a map: a colleague
must be able to repeat the analysis from it, so it has to say what was really done.
"""
import io
import time
from typing import NamedTuple

import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from main import app

SHIFT = np.round(np.linspace(1200.0, 1700.0, 126), 3)
XS, YS = (10.5, 11.0, 11.5), (-3.25, -3.0)
FLAT_PIXEL = 5                    # x = 11.5, y = -3.0

MODEL = {
    "num_peaks": 2, "method": "lmfit", "peak_shape": "lorentzian",
    "peaks": [{"position": 1345.0, "width": 35.0, "assignment": "D"},
              {"position": 1585.5, "width": 30.0, "assignment": "G"}],
    "use_rigid_constraints": True,
    "rigid_constraints": {"0": {"position": [1340.0, None], "width": [None, 60.5]},
                          "1": {"amplitude": [10.0, 5000.0]}},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def map_file():
    rng = np.random.default_rng(11)
    lines = []
    for n in range(len(XS) * len(YS)):
        y = 100.0 + rng.normal(0.0, 4.0, len(SHIFT))
        for height, centre, fwhm in ((300.0 + 10 * n, 1350.0, 40.0), (800.0 - 10 * n, 1580.0, 28.0)):
            y += height / (1.0 + ((SHIFT - centre) / (0.5 * fwhm)) ** 2)
        if n == FLAT_PIXEL:
            y[:] = 100.0
        lines.append(f"Frame {n + 1} (Position: {XS[n % len(XS)]};{YS[n // len(XS)]};0)")
        lines += [f"{a};{b:.3f}" for a, b in zip(SHIFT, y)]
    return "\r\n".join(lines).encode()


def ok(reply):
    assert reply.status_code == 200, reply.text
    return reply


def load(client):
    """The map, with the spectrum at (10.5, -3) picked by the user."""
    ok(client.post("/api/data/upload", files={"file": ("graphene map.csv", map_file())},
                   data={"data_format": "Auto"}))
    ok(client.post("/api/data/set-sample", json={"x": 10.5, "y": -3.0}))


def prepare(client):
    ok(client.post("/api/background/apply", json={
        "params": {"method": "SNIP", "iterations": 60, "window_size": 5, "smoothing": False, "non_negative": False},
        "excluded_regions": [[1440.0, 1460.5]], "cosmic_ray_removal": True}))
    ok(client.post("/api/fitting/crop?min_shift=1250.5&max_shift=1660"))


def fit(client, **changes):
    return ok(client.post("/api/fitting/fit", json={**MODEL, **changes})).json()


def run_map(client):
    ok(client.post("/api/map/analyze", json=MODEL))
    deadline = time.monotonic() + 60
    while client.get("/api/map/status").json()["status"] == "running":
        assert time.monotonic() < deadline, "the map analysis does not end"
        time.sleep(0.01)
    return ok(client.get("/api/map/results")).json()["info"]


def fit_workbook(client, **body):
    return ok(client.post("/api/fitting/export-results", json=body)).content


def map_workbook(client, **body):
    return ok(client.post("/api/viz/export-data", json={"format": "excel", "scope": "all", **body})).content


class Report(NamedTuple):
    sections: dict      # title -> {name: value}
    peaks: list         # one dictionary per row of the peak table


def read(content):
    """The sheet as a person reads it: blocks under a title, an empty row between them."""
    blocks = [[]]
    for row in load_workbook(io.BytesIO(content))["Fit conditions"].iter_rows(values_only=True):
        if row[0] is None:
            blocks.append([])
        else:
            blocks[-1].append(row)
    *sections, (_title, header, *peaks) = blocks
    return Report({title[0]: {row[0]: row[1] for row in rows} for title, *rows in sections},
                  [dict(zip(header, row)) for row in peaks])


# ---------------------------------------------------------------------------
# One analysis, two workbooks
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exported():
    """(what the API says, the workbook) of a fit and of the map made with the same peaks."""
    client = TestClient(app, base_url="http://localhost")
    client.headers["X-Session-ID"] = client.get("/api/status").headers["X-Session-ID"]
    load(client)
    prepare(client)
    result = fit(client)
    single = fit_workbook(client)
    info = run_map(client)
    return {"fit": (result, single), "map": (info, map_workbook(client))}


@pytest.fixture(params=["fit", "map"])
def workbook(request, exported):
    return exported[request.param][1]


@pytest.fixture()
def report(workbook):
    return read(workbook)


@pytest.fixture()
def of_fit(exported):
    result, content = exported["fit"]
    return result, read(content)


@pytest.fixture()
def of_map(exported):
    info, content = exported["map"]
    return info, read(content)


def test_program_and_file_are_named(report):
    data = report.sections["Data"]
    assert data["Application"] == f"Nitida {app.version}"
    assert data["Data file"] == "graphene map.csv"


def test_preparation_of_the_spectra(report):
    assert report.sections["Spectrum preparation"] == {
        "Cosmic rays removed": "yes",
        "Background subtracted": "SNIP",
        "Iterations": 60, "Window size (points)": 5, "Smoothing": "no", "Negative values set to zero": "no",
        "Regions left out of the background (cm⁻¹)": "1440 to 1460.5",
        "Crop min (cm⁻¹)": 1250.5, "Crop max (cm⁻¹)": 1660,
    }


def test_model(report):
    model = report.sections["Fit"]
    assert model["Method"].startswith("Enhanced")
    assert (model["Peak shape"], model["Number of peaks"], model["Rigid constraints"]) == ("Lorentzian", 2, "yes")


def test_names_and_start_of_every_peak(report):
    assert [(p["Peak"], p["Assignment"], p["Start position (cm⁻¹)"], p["Start FWHM (cm⁻¹)"]) for p in report.peaks] \
        == [(1, "D", 1345, 35), (2, "G", 1585.5, 30)]


def test_limits_the_user_typed(report):
    first, second = report.peaks
    assert (first["Position min (cm⁻¹)"], first["FWHM max (cm⁻¹)"]) == (1340, 60.5)
    assert (second["Amplitude min"], second["Amplitude max"]) == (10, 5000)
    assert first["Limits set by the user"] == "position, FWHM"
    assert second["Limits set by the user"] == "amplitude"


def compare_limits(rows, limits):
    """Every limit of the sheet against the API, also the automatic ones."""
    for row, limit in zip(rows, limits, strict=True):
        for name, column, unit in (("position", "Position", " (cm⁻¹)"), ("fwhm", "FWHM", " (cm⁻¹)"),
                                   ("amplitude", "Amplitude", "")):
            for end in ("min", "max"):
                shown = row[f"{column} {end}{unit}"]
                if limit[name][end] is None:         # follows the height of each spectrum
                    assert shown == "5 × the intensity range"
                else:
                    assert shown == pytest.approx(limit[name][end], rel=1e-12)


def test_limits_of_a_fit_agree_with_the_api(of_fit):
    result, report = of_fit
    compare_limits(report.peaks, [peak["limits"] for peak in result["peaks"]])


def test_limits_of_a_map_agree_with_the_api(of_map):
    info, report = of_map
    compare_limits(report.peaks, info["limits"])


def test_result_of_a_fit_agrees_with_the_api(of_fit):
    result, report = of_fit
    shown = report.sections["Result"]
    assert shown["R²"] == pytest.approx(result["r_squared"], rel=1e-12)
    assert shown["Reduced χ²"] == pytest.approx(result["redchi"], rel=1e-12)
    data = report.sections["Data"]
    assert (data["Spectrum x (µm)"], data["Spectrum y (µm)"]) == (10.5, -3) == tuple(result["fit_context"]["sample_coords"])
    assert data["Spectrum chosen by"] == "the user"
    assert data["Fitted at (UTC)"] == result["fit_context"]["fitted_at"]


def test_result_of_a_map_agrees_with_the_api(of_map):
    info, report = of_map
    shown = report.sections["Result"]
    assert (shown["Pixels"], shown["Pixels fitted"], shown["Pixels without a result"]) == (6, 5, 1)
    assert shown["… because the spectrum is flat"] == 1
    assert shown["Median R²"] == pytest.approx(info["r_squared_median"], rel=1e-12)
    assert shown["Lowest R²"] == pytest.approx(info["r_squared_min"], rel=1e-12)
    assert report.sections["Data"]["Fitted at (UTC)"] == info["fitted_at"]


def test_reference_of_a_map_agrees_with_the_api(of_map):
    info, report = of_map
    title = next(name for name in report.sections if name.startswith("Reference spectrum"))
    shown = report.sections[title]
    assert (shown["x (µm)"], shown["y (µm)"]) == (10.5, -3)
    assert shown["R²"] == pytest.approx(info["reference"]["r_squared"], rel=1e-12)
    assert shown["Notes"] == (" ".join(info["warnings"]) or "none")
    for row, peak in zip(report.peaks, info["reference"]["peaks"], strict=True):
        assert row["Reference position (cm⁻¹)"] == pytest.approx(peak["position"], rel=1e-12)
        assert row["Reference FWHM (cm⁻¹)"] == pytest.approx(peak["fwhm"], rel=1e-12)


def test_no_number_is_stored_as_text(workbook):
    """In an Excel with another decimal separator such a cell cannot be calculated with."""
    for sheet in load_workbook(io.BytesIO(workbook)):
        for row in sheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, str):
                    with pytest.raises(ValueError):
                        float(cell.value.replace(",", "."))


# ---------------------------------------------------------------------------
# Other analyses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method, engine", [("lmfit", "Enhanced"), ("curve_fit", "Standard")])
@pytest.mark.parametrize("shape, name", [("gaussian", "Gaussian"), ("voigt", "pseudo-Voigt")])
def test_every_engine_and_shape_is_named(client, method, engine, shape, name):
    load(client)
    fit(client, method=method, peak_shape=shape)
    model = read(fit_workbook(client)).sections["Fit"]
    assert model["Method"].startswith(engine)
    assert model["Peak shape"] == name


def test_what_was_not_done_is_said_too(client):
    load(client)
    ok(client.post("/api/background/apply", json={"params": {"method": "None"}, "cosmic_ray_removal": False}))
    fit(client, use_rigid_constraints=False)
    report = read(fit_workbook(client))
    assert report.sections["Spectrum preparation"] == {
        "Cosmic rays removed": "no", "Background subtracted": "no",
        "Crop min (cm⁻¹)": "full range", "Crop max (cm⁻¹)": "full range"}
    assert report.sections["Fit"]["Rigid constraints"] == "no"
    assert {peak["Limits set by the user"] for peak in report.peaks} == {"none (automatic)"}


def test_names_the_user_changed_after_the_fit_are_used(client):
    load(client)
    fit(client)
    run_map(client)
    for workbook in (fit_workbook(client, labels=["D band", "G band"]), map_workbook(client, labels=["D band", "G band"])):
        assert [peak["Assignment"] for peak in read(workbook).peaks] == ["D band", "G band"]


def test_report_tells_how_the_results_were_made_not_the_settings_of_now(client):
    load(client)
    prepare(client)
    fit(client)
    run_map(client)
    before = read(fit_workbook(client)), read(map_workbook(client))
    ok(client.post("/api/background/apply", json={"params": {"method": "rubberband"}, "cosmic_ray_removal": False}))
    ok(client.post("/api/fitting/crop?min_shift=1300&max_shift=1600"))
    after = read(fit_workbook(client)), read(map_workbook(client))
    for old, new in zip(before, after):
        assert new.sections["Spectrum preparation"] == old.sections["Spectrum preparation"]
        assert new.peaks == old.peaks


def test_refitted_pixels_are_listed(client):
    load(client)
    run_map(client)
    result = read(map_workbook(client)).sections["Result"]
    assert result["Pixels refitted by hand"] == result["Pixels where the baseline stopped at its limit"] == 0
    ok(client.post("/api/map/refit-point", json={"x": 11.0, "y": -3.25, **MODEL}))
    result = read(map_workbook(client)).sections["Result"]
    assert result["Pixels refitted by hand"] == 1
    assert result["Refitted pixels (x, y)"] == "(11, -3.25)"
