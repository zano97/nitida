"""/viz/export-data — "one file with ALL map parameters" (tester bug B4).

The map results are synthetic and built in-test (a 2×3 grid), in exactly the shape
core/map_analysis.py and the custom-parameter route store them: one pivot per
parameter with index "y" and columns "x".
"""
import csv
import io
import json
import time

import numpy as np
import pandas as pd
import pytest

from api import routes_visualization
from api.routes_visualization import (
    _map_results_wide_table,
    _safe_sheet_name,
    _wide_parameter_titles,
)
from services.session import session_manager

XS = [0.0, 1.5, 3.0]
YS = [10.0, 11.0]
LONG_A = "custom_parameter_with_a_very_long_name_A"
LONG_B = "custom_parameter_with_a_very_long_name_B"


def _synthetic_map_results():
    rows = []
    for yi, y in enumerate(YS):
        for xi, x in enumerate(XS):
            k = yi * len(XS) + xi
            rows.append({
                "x": x, "y": y,
                "peak1_pos": 1350.0 + k, "peak1_amp": 100.0 + 10 * k, "peak1_fwhm": 40.0 + k,
                "peak2_pos": 1580.0 + k, "peak2_amp": 200.0 + 10 * k, "peak2_fwhm": 20.0 + k,
                "r_squared": 0.99 - 0.01 * k, "fit_redchi": 1.0 + 0.1 * k,
                "ratio_p1_p2": (100.0 + 10 * k) / (200.0 + 10 * k),
                "popt_json": ",".join(str(float(v)) for v in (k, k + 1, k + 2)),
            })
    # A failed pixel: NaN in one parameter only.
    rows[4]["ratio_p1_p2"] = float("nan")
    df = pd.DataFrame(rows)
    results = {col: df.pivot(index="y", columns="x", values=col)
               for col in df.columns if col not in ("x", "y")}
    # Custom parameters exactly as routes_map.calculate_custom_parameter stores them;
    # the names are user-typed, so they can hold characters Excel forbids.
    template = results["peak1_pos"]
    ratio = results["peak1_amp"].values / results["peak2_amp"].values
    results["I_D/I_G"] = pd.DataFrame(ratio, index=template.index, columns=template.columns)
    results[LONG_A] = pd.DataFrame(ratio * 2, index=template.index, columns=template.columns)
    results[LONG_B] = pd.DataFrame(ratio * 3, index=template.index, columns=template.columns)
    return results


EXPECTED_PARAMS = [
    "peak1_pos", "peak1_amp", "peak1_fwhm", "peak2_pos", "peak2_amp", "peak2_fwhm",
    "r_squared", "fit_redchi", "ratio_p1_p2", "I_D/I_G", LONG_A, LONG_B,
]


@pytest.fixture()
def map_client(client):
    assert client.get("/api/data/info").status_code == 200  # creates the session
    session = session_manager.get_session(client.session_id)
    session.map_results = _synthetic_map_results()
    return client


def _export(client, **body):
    return client.post("/api/viz/export-data", json=body)


def test_csv_all_is_one_wide_table(map_client):
    resp = _export(map_client, format="csv", scope="all")
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/csv")
    assert 'filename="nitida_map_all_parameters.csv"' in resp.headers["content-disposition"]

    header = resp.content.decode("utf-8").splitlines()[0]
    assert header == ",".join(["x", "y", *EXPECTED_PARAMS])  # deterministic order

    wide = pd.read_csv(io.BytesIO(resp.content))
    assert list(wide.columns) == ["x", "y", *EXPECTED_PARAMS]
    assert "popt_json" not in wide.columns
    assert len(wide) == len(XS) * len(YS)  # one row per pixel
    # y-major reading order of the grid
    assert wide["x"].tolist() == XS * len(YS)
    assert wide["y"].tolist() == [YS[0]] * len(XS) + [YS[1]] * len(XS)

    source = _synthetic_map_results()
    for name in EXPECTED_PARAMS:
        np.testing.assert_allclose(
            wide[name].to_numpy(dtype=float),
            source[name].to_numpy(dtype=float).ravel(),
            rtol=0, atol=1e-12, equal_nan=True,
        )
    # the failed pixel keeps its row; only that cell is empty
    failed = wide[(wide["x"] == 1.5) & (wide["y"] == 11.0)].iloc[0]
    assert np.isnan(failed["ratio_p1_p2"])
    assert failed["peak1_pos"] == 1354.0
    assert int(wide.isna().sum().sum()) == 1


def measured(client, places):
    """A map of one band whose pixels lie at ``places``."""
    shift = np.arange(300.0, 420.0, 4.0)
    lines = [f"{x:.4f}\t{y:.4f}\t{a}\t{50 + (300 + 10 * n) / (1 + ((a - 360 - n / 9) / 6) ** 2):.4f}"
             for n, (x, y) in enumerate(places) for a in shift]
    reply = client.post("/api/data/upload", files={"file": ("map.txt", "\n".join(lines).encode())}, data={"data_format": "Auto"})
    assert reply.status_code == 200 and reply.json()["num_spectra"] == len(places), reply.text
    assert client.post("/api/map/analyze", json={"num_peaks": 1, "peaks": [{"position": 360, "width": 12}]}).status_code == 200
    while client.get("/api/map/status").json()["status"] == "running":
        time.sleep(0.01)


@pytest.mark.parametrize("angle, grid", [(0, True), (10, False)], ids=["straight", "at an angle"])
def test_a_row_is_a_pixel_wherever_the_pixels_lie(client, angle, grid):
    """In an area measured at an angle no two pixels share an x: the table had a row for every x with every y."""
    turn = np.exp(1j * np.radians(angle))
    points = [complex(i, j) * turn for j in range(6) for i in range(7) if (i, j) != (3, 2)]        # one was not measured
    places = sorted((round(p.imag, 4), round(p.real, 4)) for p in points)
    measured(client, [(x, y) for y, x in places])
    wide = pd.read_csv(io.BytesIO(_export(client, format="csv", scope="all").content))
    np.testing.assert_allclose(wide[["y", "x"]], places, atol=1e-6)
    np.testing.assert_allclose(wide["peak1_pos"], 360 + np.arange(41) / 9, atol=0.02)
    assert _export(client, format="json", scope="all").json()["rows"][0]["peak1_amp"] == pytest.approx(300, abs=2)
    sheets = pd.read_excel(io.BytesIO(_export(client, format="excel", scope="all").content), sheet_name=None)
    assert len(sheets["All parameters"]) == 41
    assert ("peak1_pos" in sheets) == grid
    if grid:
        assert sheets["peak1_pos"].shape == (6, 8) and sheets["peak1_pos"].isna().to_numpy().sum() == 1


def test_a_map_that_no_sheet_can_hold_says_so(map_client, monkeypatch):
    monkeypatch.setattr(routes_visualization, "_SHEET_ROWS", 6)
    reply = _export(map_client, format="excel", scope="all")
    assert reply.status_code == 400 and "Use the CSV export" in reply.json()["detail"]
    monkeypatch.setattr(routes_visualization, "_SHEET_ROWS", 7)
    monkeypatch.setattr(routes_visualization, "_SHEET_COLUMNS", 3)
    reply = _export(map_client, format="excel", scope="all")
    assert reply.status_code == 200 and "peak1_pos" not in pd.read_excel(io.BytesIO(reply.content), sheet_name=None)


def test_csv_all_can_be_restricted_to_selected_parameters(map_client):
    resp = _export(map_client, format="csv", scope="all", parameters=["r_squared", "peak1_pos"])
    assert resp.status_code == 200
    wide = pd.read_csv(io.BytesIO(resp.content))
    assert list(wide.columns) == ["x", "y", "peak1_pos", "r_squared"]

    resp = _export(map_client, format="csv", scope="all", parameters=["nope"])
    assert resp.status_code == 404


def test_xlsx_has_all_parameters_sheet_then_one_grid_per_parameter(map_client):
    resp = _export(map_client, format="excel", scope="all")
    assert resp.status_code == 200, resp.text
    assert 'filename="nitida_map_all_parameters.xlsx"' in resp.headers["content-disposition"]

    sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
    names = list(sheets)
    assert names[0] == "All parameters"
    assert "popt_json" not in names
    assert len(names) == 1 + len(EXPECTED_PARAMS)
    assert len({n.lower() for n in names}) == len(names)
    assert all(len(n) <= 31 for n in names)

    wide = sheets["All parameters"]
    assert list(wide.columns) == ["x", "y", *EXPECTED_PARAMS]
    assert wide.shape == (len(XS) * len(YS), 2 + len(EXPECTED_PARAMS))
    assert int(wide.isna().sum().sum()) == 1

    # every column is wide enough for its title
    from openpyxl import load_workbook
    sheet = load_workbook(io.BytesIO(resp.content))["All parameters"]
    for title in sheet[1]:
        assert sheet.column_dimensions[title.column_letter].width >= len(title.value)

    # "/" is illegal in a sheet title → sanitised, the export no longer crashes
    assert "I_D_I_G" in names
    # two names that truncate to the same 31 characters stay distinct
    assert LONG_A[:31] in names
    assert LONG_A[:29] + "_2" in names

    # the per-parameter grid sheets are unchanged (y rows × x columns)
    grid = pd.read_excel(io.BytesIO(resp.content), sheet_name="peak1_pos", index_col=0)
    np.testing.assert_allclose(grid.to_numpy(dtype=float),
                               _synthetic_map_results()["peak1_pos"].to_numpy(dtype=float))
    assert [float(c) for c in grid.columns] == XS
    assert [float(i) for i in grid.index] == YS


def test_a_parameter_whose_name_begins_like_a_formula_is_no_formula(map_client):
    from openpyxl import load_workbook
    results = session_manager.get_session(map_client.session_id).map_results
    results["=D/G"] = results["I_D/I_G"]
    book = load_workbook(io.BytesIO(_export(map_client, format="excel", scope="all").content))
    assert [title.value for title in book["All parameters"][1]][-1] == "=D/G"
    assert [title.data_type for title in book["All parameters"][1]] == ["s"] * (3 + len(EXPECTED_PARAMS))


def test_json_is_valid_and_nan_becomes_null(map_client):
    resp = _export(map_client, format="json", scope="all")
    assert resp.status_code == 200
    # strict parse: a bare NaN token would be rejected
    payload = json.loads(resp.content, parse_constant=lambda tok: pytest.fail(f"invalid JSON token {tok}"))
    assert payload["columns"] == ["x", "y", *EXPECTED_PARAMS]
    assert len(payload["rows"]) == len(XS) * len(YS)
    failed = [r for r in payload["rows"] if r["x"] == 1.5 and r["y"] == 11.0][0]
    assert failed["ratio_p1_p2"] is None
    assert failed["peak2_pos"] == 1584.0


# --- a custom parameter literally called "x" / "y" (review finding C2) -------------

COORD_X = [x for _ in YS for x in XS]          # y-major reading order
COORD_Y = [y for y in YS for _ in XS]
# Values no coordinate could be mistaken for.
PARAM_X = [-101.0, -102.0, -103.0, -104.0, -105.0, -106.0]
PARAM_Y = [-201.0, -202.0, -203.0, -204.0, -205.0, -206.0]


@pytest.fixture()
def colliding_client(map_client):
    session = session_manager.get_session(map_client.session_id)
    template = session.map_results["peak1_pos"]
    shape = (len(YS), len(XS))
    session.map_results["x"] = pd.DataFrame(np.array(PARAM_X).reshape(shape),
                                            index=template.index, columns=template.columns)
    session.map_results["y"] = pd.DataFrame(np.array(PARAM_Y).reshape(shape),
                                            index=template.index, columns=template.columns)
    return map_client


COLLIDING_COLUMNS = ["x", "y", *EXPECTED_PARAMS, "x (parameter)", "y (parameter)"]


def _assert_coordinates_won(wide: pd.DataFrame):
    assert list(wide.columns) == COLLIDING_COLUMNS
    assert wide["x"].tolist() == COORD_X            # still the pixel position …
    assert wide["y"].tolist() == COORD_Y
    assert wide["x (parameter)"].tolist() == PARAM_X  # … and the parameter is not lost
    assert wide["y (parameter)"].tolist() == PARAM_Y


def test_csv_parameter_named_x_or_y_does_not_replace_the_coordinates(colliding_client):
    resp = _export(colliding_client, format="csv", scope="all")
    assert resp.status_code == 200, resp.text
    header = resp.content.decode("utf-8").splitlines()[0]
    assert header == ",".join(COLLIDING_COLUMNS)
    _assert_coordinates_won(pd.read_csv(io.BytesIO(resp.content)))


def test_csv_selected_parameter_named_x_keeps_both_columns(colliding_client):
    resp = _export(colliding_client, format="csv", scope="all", parameters=["x"])
    assert resp.status_code == 200, resp.text
    wide = pd.read_csv(io.BytesIO(resp.content))
    assert list(wide.columns) == ["x", "y", "x (parameter)"]
    assert wide["x"].tolist() == COORD_X
    assert wide["x (parameter)"].tolist() == PARAM_X


def test_xlsx_parameter_named_x_or_y_does_not_replace_the_coordinates(colliding_client):
    resp = _export(colliding_client, format="excel", scope="all")
    assert resp.status_code == 200, resp.text
    sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
    _assert_coordinates_won(sheets["All parameters"])
    # The per-parameter grid sheets keep the parameter's own name.
    grid = pd.read_excel(io.BytesIO(resp.content), sheet_name="x", index_col=0)
    assert grid.to_numpy(dtype=float).ravel().tolist() == PARAM_X


def test_json_parameter_named_x_or_y_does_not_replace_the_coordinates(colliding_client):
    resp = _export(colliding_client, format="json", scope="all")
    assert resp.status_code == 200, resp.text
    payload = json.loads(resp.content)
    assert payload["columns"] == COLLIDING_COLUMNS
    assert all(list(row) == COLLIDING_COLUMNS for row in payload["rows"])
    _assert_coordinates_won(pd.DataFrame(payload["rows"], columns=payload["columns"]))


def test_wide_parameter_titles_are_deterministic_and_unique():
    # nothing collides → every name is its own title
    assert _wide_parameter_titles(["peak1_pos", "I_D/I_G"]) == {
        "peak1_pos": "peak1_pos", "I_D/I_G": "I_D/I_G"}
    # coordinates are reserved whatever the case; other parameters are untouched
    assert _wide_parameter_titles(["x", "Y", "xy", "x0"]) == {
        "x": "x (parameter)", "Y": "Y (parameter)", "xy": "xy", "x0": "x0"}
    # the replacement title may itself be a (later OR earlier) parameter name
    assert _wide_parameter_titles(["x", "x (parameter)"]) == {
        "x": "x (parameter 2)", "x (parameter)": "x (parameter)"}
    assert _wide_parameter_titles(["x (parameter)", "x (parameter 2)", "x"]) == {
        "x (parameter)": "x (parameter)", "x (parameter 2)": "x (parameter 2)",
        "x": "x (parameter 3)"}
    titles = _wide_parameter_titles(["x", "X", "y"])
    assert titles == {"x": "x (parameter)", "X": "X (parameter)", "y": "y (parameter)"}
    assert len(set(titles.values()) | {"x", "y"}) == 5


def test_wide_table_helper_never_loses_a_column():
    grid = pd.DataFrame([[1.0, 2.0]], index=pd.Index([7.0], name="y"),
                        columns=pd.Index([3.0, 4.0], name="x"))
    wide = _map_results_wide_table({"x": grid * 10, "x (parameter)": grid * 100, "amp": grid})
    assert list(wide.columns) == ["x", "y", "x (parameter 2)", "x (parameter)", "amp"]
    assert wide["x"].tolist() == [3.0, 4.0]
    assert wide["y"].tolist() == [7.0, 7.0]
    assert wide["x (parameter 2)"].tolist() == [10.0, 20.0]
    assert wide["x (parameter)"].tolist() == [100.0, 200.0]
    assert wide["amp"].tolist() == [1.0, 2.0]
    assert list(_map_results_wide_table({}).columns) == ["x", "y"]


def test_single_parameter_csv_is_unchanged(map_client):
    resp = _export(map_client, format="csv", scope="current", parameter="peak1_pos")
    assert resp.status_code == 200
    grid = pd.read_csv(io.BytesIO(resp.content), index_col=0)
    assert grid.shape == (len(YS), len(XS))
    np.testing.assert_allclose(grid.to_numpy(dtype=float),
                               _synthetic_map_results()["peak1_pos"].to_numpy(dtype=float))

    # a name with "/" or non-latin-1 characters must not break the response header
    resp = _export(map_client, format="csv", scope="current", parameter="I_D/I_G")
    assert resp.status_code == 200
    assert 'filename="nitida_map_I_D_I_G.csv"' in resp.headers["content-disposition"]

    session = session_manager.get_session(map_client.session_id)
    session.map_results["Γ_G"] = session.map_results["peak2_fwhm"].copy()
    resp = _export(map_client, format="csv", scope="current", parameter="Γ_G")
    assert resp.status_code == 200
    resp = _export(map_client, format="csv", scope="all")
    assert resp.status_code == 200
    assert "Γ_G" in resp.content.decode("utf-8").splitlines()[0]

    resp = _export(map_client, format="csv", scope="current", parameter="does_not_exist")
    assert resp.status_code == 404


def test_default_single_parameter_is_never_popt_json(map_client):
    session = session_manager.get_session(map_client.session_id)
    results = session.map_results
    session.map_results = {"popt_json": results["popt_json"],
                           **{k: v for k, v in results.items() if k != "popt_json"}}
    resp = _export(map_client, format="csv", scope="current")
    assert resp.status_code == 200
    assert 'filename="nitida_map_peak1_pos.csv"' in resp.headers["content-disposition"]


def test_export_without_map_results_is_a_400(client):
    for fmt in ("csv", "excel", "json"):
        resp = _export(client, format=fmt, scope="all")
        assert resp.status_code == 400
        assert "No map results" in resp.json()["detail"]


def test_safe_sheet_name_rules():
    used = {"all parameters"}
    assert _safe_sheet_name("I_D/I_G", used) == "I_D_I_G"
    assert _safe_sheet_name("i_d/i_g", used) == "i_d_i_g_2"  # Excel titles are case-insensitive
    assert _safe_sheet_name("a[b]:c*d?e\\f", used) == "a_b__c_d_e_f"
    assert _safe_sheet_name("All parameters", used) == "All parameters_2"
    assert _safe_sheet_name("'quoted'", used) == "quoted"
    assert _safe_sheet_name("History", used) == "History_"
    assert _safe_sheet_name("   ", used) == "parameter"
    first = _safe_sheet_name("x" * 40, used)
    second = _safe_sheet_name("x" * 40, used)
    assert first == "x" * 31 and second == "x" * 29 + "_2"
    assert len(second) == 31


# ---- CSV dialect (tester bug: the map CSV opens as ONE column in Belgian Excel) ----
#
# Excel's list separator is ";" exactly where its decimal mark is ",", so the two
# always move together. The API default stays comma+point — an absent field must
# reproduce the bytes every existing script already reads.

def test_csv_default_is_byte_for_byte_the_file_scripts_already_read(map_client):
    """No dialect asked for → nothing about the bytes may change, BOM included.

    A byte-order mark would fix Excel's decoding but break the readers that were
    never broken: `csv.DictReader` reports the first column as "\ufeffx", so
    `row["x"]` raises KeyError, and R's read.csv names it "ï..x". Those callers
    never send a dialect, so they never get a mark — see _csv_response.
    """
    resp = _export(map_client, format="csv", scope="all")
    assert resp.status_code == 200, resp.text
    assert not resp.content.startswith(b"\xef\xbb\xbf")
    text = resp.content.decode("utf-8")
    assert text.splitlines()[0] == ",".join(["x", "y", *EXPECTED_PARAMS])
    assert "1354.0" in text and "1354,0" not in text

    row = next(iter(csv.DictReader(io.StringIO(text))))
    assert row["x"] == "0.0"

    # ... and the same for the single-parameter grid.
    grid = _export(map_client, format="csv", scope="current", parameter="peak1_pos")
    assert not grid.content.startswith(b"\xef\xbb\xbf")
    assert grid.content.decode("utf-8").splitlines()[0] == "y,0.0,1.5,3.0"


def test_csv_all_honours_the_requested_dialect(map_client):
    resp = _export(map_client, format="csv", scope="all", delimiter=";", decimal=",")
    assert resp.status_code == 200, resp.text
    assert resp.content.startswith(b"\xef\xbb\xbf")

    text = resp.content.decode("utf-8-sig")
    assert text.splitlines()[0].split(";") == ["x", "y", *EXPECTED_PARAMS]
    # The decimal mark moved with the delimiter — otherwise the columns split but
    # every number lands in the sheet as text.
    assert "1354,0" in text
    assert "1354.0" not in text

    wide = pd.read_csv(io.BytesIO(resp.content), sep=";", decimal=",", encoding="utf-8-sig")
    assert list(wide.columns) == ["x", "y", *EXPECTED_PARAMS]
    assert wide["x"].tolist() == XS * len(YS)
    source = _synthetic_map_results()
    for name in EXPECTED_PARAMS:
        np.testing.assert_allclose(
            wide[name].to_numpy(dtype=float),
            source[name].to_numpy(dtype=float).ravel(),
            rtol=0, atol=1e-12, equal_nan=True,
        )
    # na_rep="" must still be an EMPTY cell, not a 0, under decimal=","
    failed = wide[(wide["x"] == 1.5) & (wide["y"] == 11.0)].iloc[0]
    assert np.isnan(failed["ratio_p1_p2"])
    assert int(wide.isna().sum().sum()) == 1


def test_single_parameter_grid_csv_honours_the_dialect(map_client):
    resp = _export(map_client, format="csv", scope="current", parameter="peak1_pos",
                   delimiter=";", decimal=",")
    assert resp.status_code == 200, resp.text
    assert resp.content.startswith(b"\xef\xbb\xbf")
    # pandas applies `decimal` to the index and the column labels too, so the y
    # index and the x header are written with a comma as well — that is the whole
    # point, an Excel that reads "11.0" as text sorts the rows wrong.
    text = resp.content.decode("utf-8-sig")
    assert text.splitlines()[0] == "y;0,0;1,5;3,0"
    assert text.splitlines()[1].startswith("10,0;")

    grid = pd.read_csv(io.BytesIO(resp.content), sep=";", decimal=",",
                       index_col=0, encoding="utf-8-sig")
    assert grid.shape == (len(YS), len(XS))
    np.testing.assert_allclose(grid.to_numpy(dtype=float),
                               _synthetic_map_results()["peak1_pos"].to_numpy(dtype=float))
    assert grid.index.tolist() == YS


def test_non_ascii_parameter_survives_excel_thanks_to_the_bom(map_client):
    session = session_manager.get_session(map_client.session_id)
    session.map_results["Γ_G"] = session.map_results["peak2_fwhm"].copy()
    resp = _export(map_client, format="csv", scope="all", delimiter=";", decimal=",")
    assert resp.status_code == 200
    assert resp.content[:3] == b"\xef\xbb\xbf"
    assert "Γ_G" in resp.content.decode("utf-8").splitlines()[0]


def test_an_ambiguous_or_unknown_dialect_is_refused(map_client):
    # "," for both would produce a file nothing can split again.
    assert _export(map_client, format="csv", scope="all",
                   delimiter=",", decimal=",").status_code == 422
    assert _export(map_client, format="csv", scope="all", delimiter="|").status_code == 422
    assert _export(map_client, format="csv", scope="all", decimal=" ").status_code == 422


def test_xlsx_and_json_ignore_the_dialect(map_client):
    # The dialect is a CSV concept; a client that sends it anyway must not get a
    # 422 or a mangled workbook.
    resp = _export(map_client, format="excel", scope="all", delimiter=";", decimal=",")
    assert resp.status_code == 200
    sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
    assert list(sheets["All parameters"].columns) == ["x", "y", *EXPECTED_PARAMS]

    resp = _export(map_client, format="json", scope="all", delimiter=";", decimal=",")
    assert resp.status_code == 200
    assert json.loads(resp.content)["columns"] == ["x", "y", *EXPECTED_PARAMS]


def test_a_semicolon_export_can_be_read_back_by_our_own_importer(map_client):
    """Round trip: what we write, we must be able to open again.

    Three numeric columns is the shape `process_custom_format` reads as
    (index, Raman_shift, Intensity); the point here is not the physics but the
    dialect — our importer only ever learned tab/comma/whitespace and a point
    decimal, so until it speaks ";" + decimal comma we ship an export our own
    Open button chokes on.
    """
    from io_utils.file_loader import process_custom_format

    resp = _export(map_client, format="csv", scope="all",
                   parameters=["peak1_pos"], delimiter=";", decimal=",")
    assert resp.status_code == 200, resp.text

    df, _mode = process_custom_format(resp.content.decode("utf-8-sig"))
    assert len(df) == len(XS) * len(YS)
    np.testing.assert_allclose(
        df["Intensity"].to_numpy(dtype=float),
        _synthetic_map_results()["peak1_pos"].to_numpy(dtype=float).ravel(),
        rtol=0, atol=1e-12,
    )
