"""Fit results → Excel (POST /api/fitting/export-results) and the fit-time context.

Two review findings:

* A comma-separated CSV opens as ONE column in an Excel whose list separator is
  ";" and decimal separator "," (Belgium, Italy, …). The .xlsx carries real
  numeric cells, so it is locale-proof.
* Exports were labelled with the CURRENTLY selected sample point / method / peak
  shape. All three can be changed after a fit without refitting, so the backend
  now records them when the fit runs (``fit_context``) and every export reads that.
"""
import io
import math

import numpy as np
import pytest
from openpyxl import load_workbook

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _upload(client, fixtures_dir):
    fixture = fixtures_dir / "small_map_standard.txt"
    with fixture.open("rb") as f:
        resp = client.post(
            "/api/data/upload",
            files={"file": ("small.txt", f, "text/plain")},
            data={"data_format": "Standard"},
        )
    assert resp.status_code == 200


def _fit(client, **overrides):
    body = {"num_peaks": 2, "method": "lmfit", "max_iterations": 5, **overrides}
    resp = client.post("/api/fitting/fit", json=body)
    assert resp.status_code == 200, resp.text
    fit = resp.json()
    assert fit["success"] is True
    return fit


def _workbook(resp):
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith(XLSX_MIME)
    assert "nitida_fit_results.xlsx" in resp.headers["content-disposition"]
    assert resp.content[:2] == b"PK"  # a zip container
    return load_workbook(io.BytesIO(resp.content))


def _rows(sheet):
    return [list(r) for r in sheet.iter_rows(values_only=True)]


def _info(wb):
    rows = _rows(wb["Fit info"])
    assert rows[0] == ["Quantity", "Value"]
    return {k: v for k, v in rows[1:]}


def test_export_without_fit_is_a_clear_400(client, fixtures_dir):
    # no data at all
    resp = client.post("/api/fitting/export-results", json={})
    assert resp.status_code == 400
    assert "no fit" in resp.json()["detail"].lower()

    # data, but still no fit
    _upload(client, fixtures_dir)
    resp = client.post("/api/fitting/export-results", json={"labels": ["D", "G"]})
    assert resp.status_code == 400
    assert "run a fit" in resp.json()["detail"].lower()


def test_export_lorentzian_fit_workbook(client, fixtures_dir):
    _upload(client, fixtures_dir)
    fit = _fit(client)

    resp = client.post("/api/fitting/export-results", json={
        "labels": ["D band", "=G band"],       # "=…" must stay text, not a formula
        "method": "lmfit",
        "peak_shape": "lorentzian",
        "sample_coords": fit["fit_context"]["sample_coords"],
        "data_label": "small.txt",
    })
    wb = _workbook(resp)
    assert wb.sheetnames == ["Peaks", "Fit info", "Fit conditions"]

    peaks = _rows(wb["Peaks"])
    assert peaks[0] == [
        "Peak", "Assignment", "Position (cm⁻¹)", "Amplitude", "FWHM (cm⁻¹)", "HWHM γ (cm⁻¹)", "Area",
        "Standard error of the position (cm⁻¹)", "Standard error of the amplitude", "Standard error of the FWHM (cm⁻¹)",
        "Stopped at a limit",
    ]
    assert len(peaks) == 1 + len(fit["peaks"]) == 3
    for row, pk in zip(peaks[1:], fit["peaks"]):
        number, label, position, amplitude, fwhm, hwhm, area, *errors, stopped = row
        assert number == pk["index"]
        assert errors == pytest.approx([pk["stderr"][name] for name in ("position", "amplitude", "fwhm")]) and all(errors)
        assert stopped in (None, "") and pk["at_limit"] == []
        # real numbers, full precision — not text
        assert all(isinstance(v, float) for v in (position, amplitude, fwhm, hwhm, area))
        assert position == pytest.approx(pk["position"])
        assert amplitude == pytest.approx(pk["amplitude"])
        assert fwhm == pytest.approx(pk["fwhm"])
        assert hwhm == pytest.approx(pk["sigma"])
        assert fwhm == pytest.approx(2 * hwhm)
        assert area == pytest.approx(math.pi * amplitude * hwhm)  # Lorentzian integral
    assert [r[1] for r in peaks[1:]] == ["D band", "=G band"]
    label_cell = wb["Peaks"].cell(row=3, column=2)
    assert label_cell.data_type == "s"

    info = _info(wb)
    assert info["R²"] == pytest.approx(fit["r_squared"])
    assert info["Reduced χ²"] == pytest.approx(fit["redchi"])
    assert info["χ²"] == pytest.approx(fit["stats"]["chisqr"])
    assert info["AIC"] == pytest.approx(fit["stats"]["aic"])
    assert info["BIC"] == pytest.approx(fit["stats"]["bic"])
    assert info["Baseline (global offset)"] == pytest.approx(fit["popt"][-1])
    assert info["Number of peaks"] == 2
    assert info["Converged"] == "yes"                      # booleans as words, not TRUE/1
    assert info["Function evaluations"] == fit["stats"]["nfev"]
    assert info["Method"] == "lmfit"
    assert info["Peak shape"] == "lorentzian"
    assert [info["Sample x"], info["Sample y"]] == fit["fit_context"]["sample_coords"]
    assert info["Sample point"] == "map centre (default)"
    assert info["Data mode"] == "map"
    assert info["Data file / label"] == "small.txt"
    assert info["Background subtracted"] == "no"
    assert info["Application"] == "Nitida"
    from main import app
    assert info["App version"] == app.version
    assert info["Fitted at (UTC)"] == fit["fit_context"]["fitted_at"]


def test_export_needs_no_body_and_has_voigt_columns(client, fixtures_dir):
    _upload(client, fixtures_dir)
    fit = _fit(client, method="curve_fit", peak_shape="voigt")
    assert fit["fit_context"]["method"] == "curve_fit"
    assert fit["fit_context"]["peak_shape"] == "voigt"

    wb = _workbook(client.post("/api/fitting/export-results"))  # no body at all
    peaks = _rows(wb["Peaks"])
    assert peaks[0] == [
        "Peak", "Assignment", "Position (cm⁻¹)", "Amplitude", "FWHM (cm⁻¹)",
        "Eta (Lorentzian fraction)", "Area", "Standard error of the position (cm⁻¹)", "Standard error of the amplitude",
        "Standard error of the FWHM (cm⁻¹)", "Standard error of eta", "Stopped at a limit",
    ]
    for row, pk in zip(peaks[1:], fit["peaks"]):
        _n, label, position, amplitude, fwhm, eta, area, *errors, _stopped = row
        assert errors == pytest.approx([pk["stderr"][name] for name in ("position", "amplitude", "fwhm", "eta")])
        assert label in (None, "")
        assert position == pytest.approx(pk["position"])
        assert fwhm == pytest.approx(pk["fwhm"])
        assert eta == pytest.approx(pk["eta"])
        assert 0.0 <= eta <= 1.0
        lorentz = math.pi * amplitude * fwhm / 2
        gauss = amplitude * fwhm / (2 * math.sqrt(2 * math.log(2))) * math.sqrt(2 * math.pi)
        assert area == pytest.approx(eta * lorentz + (1 - eta) * gauss)

    info = _info(wb)
    assert info["Method"] == "curve_fit"
    assert info["Peak shape"] == "voigt"
    assert "Data file / label" not in info


def test_gaussian_area_and_sigma_column(client, fixtures_dir):
    _upload(client, fixtures_dir)
    fit = _fit(client, method="lmfit", peak_shape="gaussian")
    wb = _workbook(client.post("/api/fitting/export-results", json={}))
    peaks = _rows(wb["Peaks"])
    assert peaks[0][5] == "Sigma σ (cm⁻¹)"
    for row, pk in zip(peaks[1:], fit["peaks"]):
        _n, _label, _pos, amplitude, fwhm, sigma, area = row[:7]
        assert sigma == pytest.approx(pk["sigma"])
        assert fwhm == pytest.approx(2 * math.sqrt(2 * math.log(2)) * sigma)
        assert area == pytest.approx(amplitude * sigma * math.sqrt(2 * math.pi))


def test_a_value_that_stopped_at_a_limit_is_told_and_has_no_error(client, fixtures_dir):
    _upload(client, fixtures_dir)
    fit = _fit(client, use_rigid_constraints=True, rigid_constraints={"0": {"width": [1.0, 3.0]}})
    assert [peak["at_limit"] for peak in fit["peaks"]] == [["fwhm"], []]
    first, second = _rows(_workbook(client.post("/api/fitting/export-results", json={}))["Peaks"])[1:]
    assert first[4] == 3.0 and first[9] is None and first[7] > 0 and first[-1] == "FWHM"
    assert second[9] > 0 and second[-1] in (None, "")


def test_a_line_shape_that_stopped_at_its_end_is_told_too(client):
    """A Lorentzian fitted with a mixture of the two shapes: eta stops at 1."""
    x = np.linspace(1000, 1600, 301)
    y = 50 + 500 / (1 + ((x - 1300) / 20) ** 2) + np.random.default_rng(0).normal(0, 10, len(x))
    text = "\n".join(f"{a}\t{b}" for a, b in zip(x, y))
    assert client.post("/api/data/upload", files={"file": ("line.txt", text)}, data={"data_format": "Auto"}).status_code == 200
    fit = _fit(client, num_peaks=1, peaks=[{"position": 1295, "width": 35}], peak_shape="voigt")
    assert (fit["peaks"][0]["eta"], fit["peaks"][0]["at_limit"], fit["warnings"]) == (1.0, ["eta"], [])
    book = _workbook(client.post("/api/fitting/export-results", json={}))
    row = dict(zip(*_rows(book["Peaks"])))
    assert row["Eta (Lorentzian fraction)"] == 1.0 and row["Standard error of eta"] is None
    assert row["Standard error of the FWHM (cm⁻¹)"] > 0 and row["Stopped at a limit"] == "eta"
    conditions = _rows(book["Fit conditions"])
    assert dict(zip(*conditions[-2:]))["Limits reached"] == "eta"


def test_results_are_labelled_with_the_point_that_was_fitted(client, fixtures_dir):
    """Pick a sample, fit, then pick ANOTHER sample without refitting: the context
    (and so every export) still names the fitted point, method and shape."""
    _upload(client, fixtures_dir)
    info = client.get("/api/data/info").json()
    x0, y0 = info["x_range"][0], info["y_range"][0]
    x1, y1 = info["x_range"][1], info["y_range"][1]
    assert (x0, y0) != (x1, y1)

    assert client.post("/api/data/set-sample", json={"x": x0, "y": y0}).status_code == 200
    fit = _fit(client)
    ctx = fit["fit_context"]
    assert ctx["sample_coords"] == [x0, y0]
    assert ctx["sample_is_default"] is False
    assert ctx["method"] == "lmfit" and ctx["peak_shape"] == "lorentzian"

    # the user moves on to another pixel — no refit
    assert client.post("/api/data/set-sample", json={"x": x1, "y": y1}).status_code == 200
    assert client.get("/api/data/info").json()["sample_coords"] == [x1, y1]

    results = client.get("/api/fitting/results").json()
    assert results["fit_context"] == ctx

    # a stale client belief does not override what the server recorded
    wb = _workbook(client.post("/api/fitting/export-results", json={
        "sample_coords": [x1, y1], "method": "curve_fit", "peak_shape": "gaussian",
    }))
    sheet = _info(wb)
    assert [sheet["Sample x"], sheet["Sample y"]] == [x0, y0]
    assert sheet["Sample point"] == "selected by the user"
    assert sheet["Method"] == "lmfit"
    assert sheet["Peak shape"] == "lorentzian"
    assert _rows(wb["Peaks"])[0][5] == "HWHM γ (cm⁻¹)"


def test_new_dataset_drops_the_fit_and_its_context(client, fixtures_dir):
    _upload(client, fixtures_dir)
    _fit(client)
    assert client.post("/api/fitting/export-results", json={}).status_code == 200

    _upload(client, fixtures_dir)  # a new dataset resets the pipeline
    assert client.get("/api/fitting/results").json() == {"has_fit": False}
    assert client.post("/api/fitting/export-results", json={}).status_code == 400


def test_default_sample_is_reported_as_the_map_centre(client, fixtures_dir):
    _upload(client, fixtures_dir)
    fit = _fit(client)
    ctx = fit["fit_context"]
    assert ctx["sample_is_default"] is True
    info = client.get("/api/data/info").json()
    # 3×3 fixture: the centre pixel, inside the map — and NOT "unknown"
    assert info["x_range"][0] < ctx["sample_coords"][0] < info["x_range"][1]
    assert info["y_range"][0] < ctx["sample_coords"][1] < info["y_range"][1]


def test_background_method_is_written_as_its_name_not_the_enum_repr(client, fixtures_dir):
    """/background/apply stores a (str, Enum) member; str() of it is 'BackgroundMethod.polynomial'."""
    _upload(client, fixtures_dir)
    resp = client.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 3}})
    assert resp.status_code == 200, resp.text
    _fit(client)
    info = _info(_workbook(client.post("/api/fitting/export-results", json={})))
    assert info["Background subtracted"] == "polynomial"
    assert not any(isinstance(v, str) and "BackgroundMethod" in v for v in info.values())
