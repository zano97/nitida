"""
The map analysis through the API, on what customers reported: a map where only one
pixel was fitted, limits that were not respected, refits that could not be undone.

The files imitate the instrument: Windows line ends, "Frame N (Position: X;Y;Z)"
headers, the middle of an axis printed as -2.6E-15.
"""
import io
import re
import threading
import time
import tracemalloc
from typing import NamedTuple

import numpy as np
import openpyxl
import pytest
from fastapi.testclient import TestClient

from core import peak_engine
from core.fitting import LOW_BASELINE, FitSpec, Seed
from core.map_analysis import Cancelled, fit_map
from core.preprocess import Preprocessing
from core.spectra import SpectraIndex
from io_utils.file_loader import process_leuven_format
from main import app
from models.schemas import MapAnalysisRequest
from services import map_service
from services.session import session_manager
from tests.test_plot_contract import numbers

SHIFT = np.round(np.linspace(300.0, 500.0, 130), 3)


# ---------------------------------------------------------------------------
# Synthetic files
# ---------------------------------------------------------------------------

def band(amplitude, centre, fwhm):
    return amplitude / (1.0 + ((SHIFT - centre) / (0.5 * fwhm)) ** 2)


def map_file(xs, ys, spectra, axes=None):
    """The export of the instrument, one row of the map after the other. ``axes``: the Raman axis of each spectrum."""
    lines = []
    for n, values in enumerate(spectra):
        lines.append(f"Frame {n + 1} (Position: {xs[n % len(xs)]};{ys[n // len(xs)]};0)")
        lines += [f"{shift};{value}" for shift, value in zip(axes[n] if axes else SHIFT, values)]
        lines.append("")
    return "\r\n".join(lines).encode()


def customer_map(count, step):
    """A square map with three bands. The first moves along y, the second along x, the
    third is weak in the left half. Returns the file and the centres (pixel, band)."""
    rng = np.random.default_rng(count)
    row, column = np.divmod(np.arange(count ** 2), count)
    centres = np.column_stack([383.0 + 1.5 * np.sin(row / 4), 405.0 + 2.0 * column / count,
                               np.full(count ** 2, 425.0)])
    height = np.where(column < count // 2, 25.0, 250.0)
    spectra = [np.round(100.0 + band(400.0, a, 5.0) + band(700.0, b, 6.0) + band(h, c, 9.0)
                        + rng.normal(0.0, 4.0, len(SHIFT)), 2)
               for (a, b, c), h in zip(centres, height)]
    places = (np.arange(count) - (count - 1) / 2) * step
    printed = ["-2.6E-15" if place == 0 else f"{place:g}" for place in places]
    return map_file(printed, printed, spectra), centres


def small_map(replaced=None):
    """4 x 3 pixels with two bands. ``replaced``: pixel number -> other values."""
    rng = np.random.default_rng(7)
    spectra = [np.round(100.0 + band(400.0 + 5 * n, 383.0, 5.0) + band(700.0 - 5 * n, 407.0, 6.0)
                        + rng.normal(0.0, 4.0, len(SHIFT)), 2) for n in range(12)]
    for pixel, values in (replaced or {}).items():
        spectra[pixel] = values(spectra[pixel])
    return map_file(range(4), range(3), spectra)


MODEL = {"num_peaks": 2, "peaks": [{"position": 384.0, "width": 5.0, "assignment": "E2g"},
                                   {"position": 406.0, "width": 7.0, "assignment": "A1g"}]}
ONE_PEAK = {"num_peaks": 1, "peaks": MODEL["peaks"][:1]}


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------

def load(client, content):
    reply = client.post("/api/data/upload", files={"file": ("map.csv", content)},
                        data={"data_format": "Auto"})
    assert reply.status_code == 200, reply.text


def start(client, body):
    reply = client.post("/api/map/analyze", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()["job_id"]


def wait(client):
    """The status of the analysis once it has ended."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = client.get("/api/map/status").json()
        if status["status"] != "running":
            return status
        time.sleep(0.01)
    raise AssertionError("the map analysis does not end")


def run(client, body):
    start(client, body)
    return wait(client)


def cells(client, parameter):
    """One parameter as the API sends it: rows y, columns x, ``None`` without a value."""
    reply = client.get("/api/map/table", params={"parameter": parameter})
    assert reply.status_code == 200, reply.text
    return reply.json()["z"]


def table(client, parameter):
    return np.array(cells(client, parameter), dtype=float)


def point(client, x, y):
    return client.get("/api/map/point-params", params={"x": x, "y": y}).json()


def refit(client, x, y, **body):
    return client.post("/api/map/refit-point", json={"x": x, "y": y, **MODEL, **body})


def capped(height):
    """A limit on the height of the first band, so that a refit surely changes the pixel."""
    return {"use_rigid_constraints": True, "rigid_constraints": {"0": {"amplitude": [None, height]}}}


def everything(client):
    """All that the pages show of a map, to compare before and after."""
    results = client.get("/api/map/results").json()
    del results["map_results_version"]        # a counter, not a result
    return {
        "results": results,
        "tables": {name: cells(client, name) for name in results["available_parameters"]},
        "points": [point(client, x, y) for y in results["y_values"] for x in results["x_values"]],
    }


# ---------------------------------------------------------------------------
# The two maps of the customers
# ---------------------------------------------------------------------------

class Run(NamedTuple):
    count: int
    step: float
    centres: np.ndarray     # where the bands are, (pixel, band)
    status: dict
    results: dict
    tables: dict

    def position(self, peak):
        """Fitted position of a peak in every pixel, in the order of the file."""
        return self.tables[f"peak{peak}_pos"].ravel()


def analysed(count, step, body):
    content, centres = customer_map(count, step)
    client = TestClient(app, base_url="http://localhost")
    client.headers["X-Session-ID"] = client.get("/api/status").headers["X-Session-ID"]
    load(client, content)
    status = run(client, body)
    results = client.get("/api/map/results").json()
    tables = {name: table(client, name) for name in results["available_parameters"]}
    return Run(count, step, centres, status, results, tables)


# Every quantity once with both ends, once only from below, once only from above. The
# true bands are close to the limits, so that many pixels push against them.
LIMITS = [
    {"position": [382.0, 384.0], "width": [None, 4.8], "amplitude": [None, 390.0]},
    {"position": [None, 406.0], "width": [6.1, None], "amplitude": [695.0, None]},
    {"position": [425.0, None], "width": [8.5, 9.0], "amplitude": [50.0, 200.0]},
]


@pytest.fixture(scope="module")
def limited_map():
    """21 x 21 pixels, 2.5 µm apart: the file of which only one pixel was fitted."""
    return analysed(21, 2.5, {
        "num_peaks": 3,
        "peaks": [{"position": 383.0, "width": 4.5}, {"position": 405.5, "width": 7.0},
                  {"position": 426.0, "width": 8.8}],
        "use_rigid_constraints": True,
        "rigid_constraints": {str(i): limits for i, limits in enumerate(LIMITS)},
    })


@pytest.fixture(scope="module")
def free_map():
    """26 x 26 pixels, 2 µm apart, no limits. The table is not in the order of the shift."""
    return analysed(26, 2.0, {
        "num_peaks": 3,
        "peaks": [{"position": 407.0, "width": 5.0}, {"position": 423.0, "width": 10.0},
                  {"position": 382.0, "width": 6.0}],
    })


@pytest.fixture(params=["limited_map", "free_map"])
def customers_map(request):
    return request.getfixturevalue(request.param)


def test_every_pixel_is_fitted(customers_map):
    pixels = customers_map.count ** 2
    info = customers_map.results["info"]
    assert customers_map.status["status"] == "completed"
    assert (info["pixels"], info["pixels_fitted"], info["pixels_failed"]) == (pixels, pixels, 0)
    for name, values in customers_map.tables.items():
        assert values.shape == (customers_map.count, customers_map.count), name
        assert np.isfinite(values).all(), name


def test_axes_are_the_positions_of_the_stage(customers_map):
    half = (customers_map.count - 1) / 2 * customers_map.step
    expected = np.linspace(-half, half, customers_map.count).tolist()
    assert customers_map.results["x_values"] == expected
    assert customers_map.results["y_values"] == expected


@pytest.mark.parametrize("peak", [1, 2, 3])
@pytest.mark.parametrize("quantity, column", [("position", "pos"), ("width", "fwhm"), ("amplitude", "amp")])
def test_no_pixel_leaves_the_rigid_limits(limited_map, peak, quantity, column):
    low, high = LIMITS[peak - 1][quantity]
    values = limited_map.tables[f"peak{peak}_{column}"]
    if low is not None:
        assert values.min() >= low - 1e-9
    if high is not None:
        assert values.max() <= high + 1e-9
    # Without a pixel at the limit the test would prove nothing.
    limit = limited_map.results["info"]["limits"][peak - 1]["fwhm" if quantity == "width" else quantity]
    assert limit["user"] and limit["pixels_at_limit"] > 0


def test_results_repeat_the_limits_of_the_user(limited_map):
    for asked, used in zip(LIMITS, limited_map.results["info"]["limits"], strict=True):
        for quantity, (low, high) in asked.items():
            limit = used["fwhm" if quantity == "width" else quantity]
            assert low is None or limit["min"] == low
            assert high is None or limit["max"] == high


@pytest.mark.parametrize("peak, band_number, tolerance", [
    (1, 1, 0.3), (3, 0, 0.3),       # strong everywhere
    (2, 2, 3.0),                    # weak in the left half
])
def test_peaks_keep_their_identity_over_the_map(free_map, peak, band_number, tolerance):
    """Peak 1 is the band the user put first in every pixel, also where another is weak."""
    miss = np.abs(free_map.position(peak) - free_map.centres[:, band_number])
    assert miss.max() < tolerance


@pytest.mark.parametrize("shape", ["lorentzian", "gaussian", "voigt"])
@pytest.mark.parametrize("method", ["lmfit", "curve_fit"])
def test_limits_hold_for_every_shape_and_method(client, method, shape):
    limits = {"0": {"position": [None, 382.5], "width": [None, 4.5], "amplitude": [None, 380.0]},
              "1": {"position": [407.2, None], "width": [6.5, None], "amplitude": [720.0, None]}}
    load(client, small_map())
    status = run(client, {"num_peaks": 2, "method": method, "peak_shape": shape,
                          "peaks": [{"position": 382.0, "width": 4.0}, {"position": 408.0, "width": 7.0}],
                          "use_rigid_constraints": True, "rigid_constraints": limits})
    assert status["status"] == "completed"
    for name, high in (("peak1_pos", 382.5), ("peak1_fwhm", 4.5), ("peak1_amp", 380.0)):
        assert table(client, name).max() <= high + 1e-9, name
    for name, low in (("peak2_pos", 407.2), ("peak2_fwhm", 6.5), ("peak2_amp", 720.0)):
        assert table(client, name).min() >= low - 1e-9, name


# ---------------------------------------------------------------------------
# Pixels without a usable spectrum
# ---------------------------------------------------------------------------

def constant(values):
    return np.full(len(values), 65535.0)      # a saturated detector


def holes(text):
    """The points under the first band are missing: ``text`` stands in their place."""
    return lambda values: [text if 370 < shift < 396 else value for shift, value in zip(SHIFT, values)]


@pytest.mark.parametrize("values, background, reason", [
    pytest.param(constant, None, "flat", id="constant"),
    pytest.param(constant, "rolling_ball", "flat", id="constant, rolling ball background"),
    pytest.param(constant, "polynomial", "flat", id="constant, polynomial background"),
    pytest.param(constant, "arPLS", "flat", id="constant, arPLS background"),
    pytest.param(holes("nan"), None, "gap", id="holes written as nan"),
    pytest.param(holes("nan"), "polynomial", "gap", id="holes written as nan, polynomial background"),
    pytest.param(holes(""), None, "gap", id="holes left blank"),
])
def test_pixel_that_cannot_be_fitted_has_a_reason_and_no_numbers(client, values, background, reason):
    load(client, small_map({1: values}))
    if background:
        client.post("/api/background/apply", json={
            "params": {"method": background, "degree": 3, "non_negative": False},
            "excluded_regions": [], "cosmic_ray_removal": False})
    assert run(client, MODEL)["status"] == "completed"

    seen = point(client, 1, 0)
    assert (seen["fitted"], seen["popt"], seen["peaks"], seen["r_squared"]) == (False, None, [], None)
    assert seen["reason"] and reason in seen["reason"]
    results = client.get("/api/map/results").json()
    for name in results["available_parameters"]:
        empty = [(y, x) for y, row in enumerate(cells(client, name)) for x, value in enumerate(row) if value is None]
        assert empty == [(0, 1)], name
    info = results["info"]
    assert (info["pixels"], info["pixels_fitted"], info["pixels_failed"]) == (12, 11, 1)
    assert info["failed_pixels"] == [[1.0, 0.0]]
    assert info["failure_reasons"] == {seen["reason"]: 1}


@pytest.mark.parametrize("background", ["None", "polynomial"])
def test_refit_of_a_constant_pixel_is_refused(client, background):
    load(client, small_map({1: constant}))
    client.post("/api/background/apply", json={
        "params": {"method": background, "degree": 3, "non_negative": False},
        "excluded_regions": [], "cosmic_ray_removal": False})
    run(client, MODEL)
    reply = refit(client, 1, 0)
    assert reply.status_code == 400
    assert "flat" in reply.json()["detail"]
    assert cells(client, "peak1_pos")[0][1] is None


# ---------------------------------------------------------------------------
# Refits of single pixels
# ---------------------------------------------------------------------------

def test_reverting_two_refits_gives_back_exactly_the_old_values(client):
    load(client, small_map())
    run(client, MODEL)
    before = everything(client)
    for height in (200.0, 100.0):
        assert refit(client, 3, 1, **capped(height)).status_code == 200
        assert table(client, "peak1_amp")[1, 3] == pytest.approx(height)
    assert client.post("/api/map/revert-point?x=3&y=1").status_code == 200
    assert everything(client) == before


def test_reverted_pixel_without_a_result_gets_its_reason_back(client):
    """The spectrum of the pixel ends before the second band: the map has no result
    there, a refit with other peaks has one."""
    load(client, small_map({1: lambda values: values[:60]}))
    run(client, MODEL)
    before = everything(client)
    assert not before["points"][1]["fitted"]
    reply = refit(client, 1, 0, peaks=[{"position": 383.0, "width": 5.0}, {"position": 340.0, "width": 10.0}])
    assert reply.status_code == 200, reply.text
    assert point(client, 1, 0)["fitted"]
    assert client.get("/api/map/results").json()["info"]["pixels_failed"] == 0
    # The noise of the spectrum comes with it: without the pixels below the noise this one is on the map all the same.
    shown = client.post("/api/viz/heatmap-plot", json={"parameter": "peak1_pos", "hide_noise": True}).json()
    assert np.isfinite(numbers(shown["data"][0]["z"])).all()
    assert client.post("/api/map/revert-point?x=1&y=0").status_code == 200
    assert everything(client) == before


def test_refit_changes_only_its_pixel(client):
    load(client, small_map())
    run(client, MODEL)
    names = client.get("/api/map/results").json()["available_parameters"]
    before = {name: table(client, name) for name in names}
    refit(client, 3, 1, **capped(200.0))
    changed = {name: np.argwhere(table(client, name) != before[name]).tolist() for name in names}
    assert changed["peak1_amp"] == changed["r_squared"] == [[1, 3]]
    assert all(where in ([], [[1, 3]]) for where in changed.values())


def test_twice_refitted_pixel_still_tells_what_the_map_had_found(client):
    load(client, small_map())
    run(client, MODEL)
    found = {name: table(client, name)[1, 3] for name in ("peak1_amp", "peak1_pos", "peak2_fwhm", "r_squared")}
    refit(client, 3, 1, **capped(200.0))
    refit(client, 3, 1, **capped(100.0))
    seen = point(client, 3, 1)
    assert seen["refitted"] and seen["original"]["refit_count"] == 2
    assert {name: seen["original"][name] for name in found} == found


@pytest.mark.parametrize("limits, free", [
    pytest.param({"position": [372.0, 380.0]}, {"max_shift": None}, id="position"),
    pytest.param({"width": [8.0, 12.0]}, {"max_shift": None}, id="FWHM"),
    pytest.param({"amplitude": [None, 200.0]}, {"max_shift": None}, id="height"),
])
def test_pixel_that_leaves_the_limits_by_a_refit_is_not_counted_or_marked_any_more(client, limits, free):
    load(client, small_map())
    run(client, {**MODEL, "use_rigid_constraints": True, "rigid_constraints": {"0": limits}})
    name = {"width": "fwhm"}.get(*limits, *limits)

    def stopped():
        counted = [limit[name]["pixels_at_limit"] for limit in client.get("/api/map/results").json()["info"]["limits"]]
        return counted, [peak["at_limit"] for peak in point(client, 3, 1)["peaks"]]

    assert stopped() == ([12, 0], [[name], []])
    for _twice in range(2):
        assert refit(client, 3, 1, **free).status_code == 200
        assert stopped() == ([11, 0], [[], []])
    client.post("/api/map/revert-point?x=3&y=1")
    assert stopped() == ([12, 0], [[name], []])


def test_a_refit_that_stops_at_a_limit_of_its_own_is_marked_as_long_as_it_is_there(client):
    """Its limits are not those of the map, and the sheet of the pixel can be opened again later."""
    load(client, small_map())
    run(client, MODEL)
    limits = client.get("/api/map/results").json()["info"]["limits"]
    marks = lambda: ([peak["at_limit"] for peak in point(client, 3, 1)["peaks"]], point(client, 3, 1)["warnings"])
    assert marks() == ([[], []], [])
    answer = refit(client, 3, 1, use_rigid_constraints=True, rigid_constraints={"0": {"position": [377.0, 381.5]}}).json()
    assert answer["warnings"] == ["Peak 1 stopped at its position limit (381.5 cm⁻¹)."]
    assert marks() == ([["position"], []], answer["warnings"])
    assert client.get("/api/map/results").json()["info"]["limits"] == limits        # 381.5 is no limit of the map
    client.post("/api/map/revert-point?x=3&y=1")
    assert marks() == ([[], []], [])


@pytest.mark.parametrize("limits", [
    pytest.param({"use_rigid_constraints": True, "rigid_constraints": {"0": {"amplitude": [None, 200.0]}}}, id="rigid"),
    pytest.param({"max_shift": 2.0}, id="largest shift"),
])
def test_a_pixel_tells_that_it_was_refitted_without_the_limits_of_the_map(client, limits):
    """Its sheet opens as it was left. The values cannot tell: they may lie inside the limits all the same."""
    load(client, small_map())
    run(client, {**MODEL, **limits})
    free = lambda: point(client, 3, 1)["without_limits"]
    assert free() is False
    assert refit(client, 3, 1).status_code == 200 and free() is True
    assert refit(client, 3, 1, **limits).status_code == 200 and free() is False
    assert refit(client, 3, 1).status_code == 200 and free() is True
    client.post("/api/map/revert-point?x=3&y=1")
    assert free() is False


def test_the_marks_are_those_that_were_counted_also_where_the_spectra_have_other_axes(client):
    """The crop ends on the flank of the band: the peak stops at the last point, which is not the same in every spectrum."""
    fine = np.round(np.linspace(300.0, 500.0, 259), 3)
    axes, rng = [SHIFT] * 6 + [fine] * 6, np.random.default_rng(3)
    flank = [np.round(100.0 + 700.0 / (1.0 + ((x - 407.0) / 3.0) ** 2) + rng.normal(0.0, 2.0, len(x)), 2) for x in axes]
    load(client, map_file(range(4), range(3), flank, axes))
    run(client, {"num_peaks": 1, "peaks": [{"position": 400.0, "width": 7.0}], "crop_min": 350.0, "crop_max": 403.5})
    assert set(table(client, "peak1_pos").ravel()) == {402.326, 403.101}

    def stopped():
        counted = client.get("/api/map/results").json()["info"]["limits"][0]["position"]["pixels_at_limit"]
        return counted, ["position" in point(client, x, y)["peaks"][0]["at_limit"] for y in range(3) for x in range(4)]

    assert stopped() == (12, [True] * 12)
    limits = {"0": {"position": [380.0, 400.0], "width": [2.0, 30.0]}}
    assert refit(client, 3, 2, **ONE_PEAK, use_rigid_constraints=True, rigid_constraints=limits).status_code == 200
    assert stopped()[0] == 11
    client.post("/api/map/revert-point?x=3&y=2")
    assert stopped() == (12, [True] * 12)


def test_a_pixel_without_a_result_in_the_map_can_get_one_of_its_own(client):
    load(client, small_map({5: holes("nan")}))              # nothing was measured where the map looks for the first peak
    run(client, MODEL)
    before = client.get("/api/map/results").json()["info"]
    assert (before["pixels_failed"], point(client, 1, 1)["fitted"]) == (1, False)
    reply = refit(client, 1, 1, peaks=[{"position": 407.0, "width": 6.0}, {"position": 440.0, "width": 6.0}])
    assert reply.status_code == 200, reply.text
    after = client.get("/api/map/results").json()["info"]
    assert (after["pixels_failed"], point(client, 1, 1)["fitted"], after["limits"]) == (0, True, before["limits"])


def test_a_peak_at_the_edge_of_the_crop_can_be_fitted_again_from_what_the_page_shows(client):
    """The sheet of a pixel starts from its values with two decimals: 403.876, the last point of the crop, is 403.88 there."""
    load(client, small_map())
    run(client, {"num_peaks": 2, "peaks": [{"position": 384.0, "width": 5.0}, {"position": 402.0, "width": 7.0}],
                 "crop_min": 350.0, "crop_max": 404.0})
    found = point(client, 3, 1)["peaks"]
    shown = [{"position": round(peak["position"], 2), "width": round(peak["fwhm"], 2)} for peak in found]
    assert (found[1]["position"], shown[1]["position"]) == (403.876, 403.88)
    reply = refit(client, 3, 1, peaks=shown)
    assert reply.status_code == 200, reply.text
    assert reply.json()["peaks"][1]["position"] == pytest.approx(403.876)


@pytest.mark.parametrize("heights", [None, [0.0, 3000.0]], ids=["automatic limits", "limits of the user"])
def test_a_height_of_0_is_no_limit_to_widen_there_is_no_such_peak(client, heights):
    without = lambda values: values - 2 * (values - 100.0) * (abs(SHIFT - 407.0) < 12)       # a dip in the place of the second one
    load(client, small_map({4: without, 7: without}))
    limits = {"1": {"position": [402.0, 412.0], **({"amplitude": heights} if heights else {})}}
    run(client, {**MODEL, "use_rigid_constraints": True, "rigid_constraints": limits})

    def counted():
        limits = client.get("/api/map/results").json()["info"]["limits"][1]
        return limits["amplitude"]["pixels_at_zero"], sum(limit["pixels_at_limit"] for limit in limits.values())

    pixel = 0, 1                                            # the fourth one
    assert counted() == (2, 0)
    seen = point(client, *pixel)                            # its sheet says the same
    assert (seen["peaks"][1]["amplitude"], [peak["at_limit"] for peak in seen["peaks"]]) == (0.0, [[], []])
    assert seen["warnings"] == [f"Peak 2 ({seen['peaks'][1]['position']:.1f} cm⁻¹) is not above the noise."]
    book = openpyxl.load_workbook(io.BytesIO(client.post("/api/viz/export-data", json={"format": "excel", "scope": "all"}).content))
    assert any("amplitude 0 (no such peak): 2" in str(cell.value) for row in book["Fit conditions"] for cell in row)
    free = {"peaks": [{"position": 384.0, "width": 5.0}, {"position": 440.0, "width": 7.0, "limits": {"amplitude": [1.0, None]}}]}
    assert refit(client, *pixel, **free).status_code == 200
    assert counted() == (1, 0)
    client.post("/api/map/revert-point?x=0&y=1")
    assert counted() == (2, 0)


def test_a_refit_with_other_limits_can_find_that_there_is_no_such_peak(client):
    """The smallest height that the map allows is not 0. In the pixel it is then, nothing of the peak has stopped at a limit."""
    without = lambda values: values - 2 * (values - 100.0) * (abs(SHIFT - 407.0) < 12)
    load(client, small_map({4: without, 7: without}))
    limits = {"1": {"position": [402.0, 412.0], "amplitude": [20.0, 3000.0]}}
    run(client, {**MODEL, "use_rigid_constraints": True, "rigid_constraints": limits})

    def counted():
        info = client.get("/api/map/results").json()["info"]["limits"][1]
        return info["amplitude"]["pixels_at_zero"], sum(limit["pixels_at_limit"] for limit in info.values())

    marks = [len(point(client, x, 1)["peaks"][1]["at_limit"]) for x in (0, 3)]
    assert min(marks) > 0 and counted() == (0, sum(marks))
    for _twice in range(2):
        found = refit(client, 0, 1, use_rigid_constraints=True, rigid_constraints={"1": {"position": [402.0, 412.0]}}).json()
        assert found["peaks"][1]["amplitude"] == 0
        assert counted() == (1, marks[1])
    client.post("/api/map/revert-point?x=0&y=1")
    assert counted() == (0, sum(marks))


def test_the_sheet_of_a_pixel_tells_which_peaks_are_lost_in_its_noise(client):
    """As the Fit page does, and as the map leaves them out when it is asked to."""
    faint = lambda values: values - 0.99 * (values - 100.0) * (abs(SHIFT - 407.0) < 12)
    load(client, small_map({6: faint}))
    run(client, {**MODEL, "max_shift": 3.0})
    shown = map_service.above_noise(session_manager.get_session(client.session_id), "peak2_pos").to_numpy()
    assert np.argwhere(np.isnan(shown)).tolist() == [[1, 2]]
    for x in range(4):
        seen = point(client, x, 1)
        assert seen["warnings"] == ([f"Peak 2 ({seen['peaks'][1]['position']:.1f} cm⁻¹) is not above the noise."] if x == 2 else [])


def test_a_refitted_pixel_is_judged_by_the_same_noise_as_the_map(client):
    """The steps of a spectrometer change along its axis: the ones that count are those of the part that was fitted."""
    axis = np.round(1200.0 + np.r_[0.0, np.cumsum(np.linspace(2.6, 1.0, 420))], 2)
    rng, faint = np.random.default_rng(1), lambda height: height / (1.0 + ((axis - 1880.0) / 12.0) ** 2)
    spectra = [np.round(200.0 + 900.0 / (1.0 + ((axis - 1400.0) / 7.0) ** 2) + faint(14.0 + n) + rng.normal(0.0, 12.0, len(axis)), 2)
               for n in range(24)]
    load(client, map_file(range(6), range(4), spectra, [axis] * 24))
    peak = {"num_peaks": 1, "peaks": [{"position": 1880.0, "width": 24.0}]}
    run(client, {**peak, "method": "curve_fit", "crop_min": 1760.0, "crop_max": 1950.0})
    told = lambda: [bool(point(client, x, y)["warnings"]) for y in range(4) for x in range(6)]
    hidden = lambda: np.isnan(map_service.above_noise(session_manager.get_session(client.session_id), "peak1_pos").to_numpy()).ravel().tolist()
    before = told()
    assert before == hidden() and 3 < sum(before) < 21
    for y in range(4):
        for x in range(6):
            assert client.post("/api/map/refit-point", json={"x": x, "y": y, **peak, "method": "curve_fit"}).status_code == 200
            assert client.get("/api/map/point-params", params={"x": x, "y": y}).json()["refitted"]
    assert told() == before == hidden()


def test_a_spike_is_counted_apart_from_the_smallest_height_of_the_user(client):
    """Between two points of a cosmic ray a narrow peak grows up to the highest value that any fit allows."""
    def spike(values):
        at = int(np.argmin(abs(SHIFT - 384.0)))
        values[at:at + 2] += 2500.0
        return values

    without = lambda values: values - (values - 100.0) * (abs(SHIFT - 384.0) < 12)
    load(client, small_map({5: spike, 7: without}))
    client.post("/api/background/apply", json={"params": {"method": "None"}, "excluded_regions": [], "cosmic_ray_removal": False})
    limits = {"0": {"position": [374.0, 394.0], "width": [0.5, 12.0], "amplitude": [50.0, None]}}
    model = {**MODEL, "use_rigid_constraints": True, "rigid_constraints": limits}
    run(client, model)

    def counted():
        height = client.get("/api/map/results").json()["info"]["limits"][0]["amplitude"]
        return height["pixels_at_limit"], height["pixels_off_scale"], height["pixels_at_zero"]

    assert counted() == (2, 1, 0)
    assert ["amplitude" in point(client, x, 1)["peaks"][0]["at_limit"] for x in range(4)] == [False, True, False, True]
    capped = {"0": {**limits["0"], "amplitude": [50.0, 1000.0]}}
    assert refit(client, 1, 1, use_rigid_constraints=True, rigid_constraints=capped).status_code == 200
    assert counted() == (1, 0, 0)
    client.post("/api/map/revert-point?x=1&y=1")
    assert counted() == (2, 1, 0)
    # Up to a height of the user there is nothing special about it.
    run(client, {**model, "rigid_constraints": capped})
    assert counted() == (2, 0, 0)


def test_pixels_where_the_baseline_falls_to_its_limit_are_counted(client):
    def hump(values):
        return values + 2400.0 * np.cos(np.linspace(-0.5 * np.pi, 0.5 * np.pi, len(SHIFT)))

    def fallen():
        return client.get("/api/map/results").json()["info"]["baseline_at_limit"]

    def told():
        return [LOW_BASELINE in point(client, x, 1)["warnings"] for x in (0, 1, 2)]

    peaks = MODEL["peaks"] + [{"position": 420.0, "width": 100.0}]
    load(client, small_map({5: hump, 6: hump}))
    run(client, {"num_peaks": 3, "peaks": peaks})
    assert fallen() == 2
    assert told() == [False, True, True]
    narrow = {"use_rigid_constraints": True, "rigid_constraints": {"2": {"width": [10.0, 20.0]}}}
    for _twice in range(2):
        assert refit(client, 1, 1, num_peaks=3, peaks=peaks, **narrow).status_code == 200
        assert fallen() == 1
        assert told() == [False, False, True]
    client.post("/api/map/revert-point?x=1&y=1")
    assert fallen() == 2
    assert told() == [False, True, True]


def test_map_tells_when_the_spectra_are_prepared_in_another_way_now(client):
    load(client, small_map())
    run(client, MODEL)

    def stale():
        return client.get("/api/map/results").json()["stale"]

    assert stale() is False
    client.post("/api/fitting/crop?min_shift=350&max_shift=450")
    assert stale() is True
    client.delete("/api/fitting/crop")
    assert stale() is False
    background = {"params": {"method": "SNIP"}, "excluded_regions": [[370, 420]], "cosmic_ray_removal": True}
    client.post("/api/background/apply", json=background)
    assert stale() is True
    run(client, MODEL)
    assert stale() is False
    client.post("/api/background/apply", json={**background, "excluded_regions": []})
    assert stale() is True


@pytest.mark.parametrize("body", [
    pytest.param({"num_peaks": 1, "peaks": MODEL["peaks"][:1]}, id="one peak"),
    pytest.param({"num_peaks": 3, "peaks": MODEL["peaks"] + [{"position": 450.0, "width": 9.0}]}, id="three peaks"),
    pytest.param({"num_peaks": 3, "peaks": None}, id="three peaks, no table"),
])
def test_refit_with_another_number_of_peaks_is_refused(client, body):
    load(client, small_map())
    run(client, MODEL)
    before = everything(client)
    reply = refit(client, 3, 1, **body)
    assert reply.status_code == 400
    assert "2 peaks" in reply.json()["detail"]
    assert everything(client) == before


@pytest.mark.parametrize("name, expression", [
    ("ratio_p1_p2", None),                                 # comes with every map
    ("A1g/E2g area", "peak2_amp * peak2_fwhm / (peak1_amp * peak1_fwhm)"),
])
def test_custom_parameter_follows_a_refit_and_its_revert(client, name, expression):
    load(client, small_map())
    run(client, MODEL)
    if expression:
        reply = client.post("/api/map/custom-parameter", json={"name": name, "expression": expression})
        assert reply.status_code == 200, reply.text
    before = table(client, name)

    refit(client, 3, 1, **capped(200.0))
    amp1, amp2, fwhm1, fwhm2 = (table(client, f"peak{i}_{q}")[1, 3]
                                for q in ("amp", "fwhm") for i in (1, 2))
    expected = amp2 * fwhm2 / (amp1 * fwhm1) if expression else amp1 / amp2
    after = table(client, name)
    assert after[1, 3] == pytest.approx(expected, rel=1e-12)
    assert abs(after[1, 3] / before[1, 3] - 1.0) > 0.1

    client.post("/api/map/revert-point?x=3&y=1")
    assert np.array_equal(table(client, name), before)


def test_pixels_without_the_peak_can_be_left_out_of_a_figure(client):
    # A flake covers the two columns on the right; beside it only the first band is there.
    load(client, small_map({pixel: lambda y, height=700.0 - 5 * pixel: np.round(y - band(height, 407.0, 6.0), 2)
                            for pixel in range(12) if pixel % 4 < 2}))
    run(client, MODEL)
    assert np.median(table(client, "noise")) == pytest.approx(4.0, rel=0.25)       # what small_map adds
    for name, expression in {"distance": "peak2_pos - peak1_pos", "half": "distance / 2"}.items():
        assert client.post("/api/map/custom-parameter", json={"name": name, "expression": expression}).status_code == 200

    def shown(parameter, hide_noise):
        reply = client.post("/api/viz/heatmap-plot", json={"parameter": parameter, "hide_noise": hide_noise})
        return numbers(reply.json()["data"][0]["z"])

    flake = np.tile([False, False, True, True], (3, 1))
    for parameter in ("peak2_pos", "peak2_fwhm", "peak2_amp", "ratio_p1_p2", "distance", "half"):
        everything, seen = shown(parameter, False), shown(parameter, True)
        assert np.array_equal(everything, table(client, parameter), equal_nan=True), parameter
        assert np.array_equal(np.isfinite(seen), flake), parameter
        assert np.array_equal(seen[flake], everything[flake]), parameter
    for parameter in ("peak1_pos", "r_squared", "noise"):
        assert np.array_equal(shown(parameter, True), table(client, parameter)), parameter


def test_a_weak_band_between_strong_ones_stays_on_the_map_of_a_narrow_crop(client):
    load(client, small_map({pixel: lambda y: np.round(y + band(60.0, 395.0, 5.0), 2) for pixel in range(12)}))
    client.post("/api/fitting/crop?min_shift=370&max_shift=420")
    with_the_weak_one = {"num_peaks": 3, "peaks": [*MODEL["peaks"], {"position": 395.0, "width": 5.0, "assignment": "weak"}]}
    run(client, with_the_weak_one)
    noise = table(client, "noise")
    assert np.median(noise) == pytest.approx(4.0, rel=0.3) and noise.max() < 8.0             # what small_map adds
    shown = client.post("/api/viz/heatmap-plot", json={"parameter": "peak3_pos", "hide_noise": True}).json()
    assert np.array_equal(numbers(shown["data"][0]["z"]), table(client, "peak3_pos"))

    # A pixel fitted again gets the same measure.
    assert client.post("/api/map/refit-point", json={"x": 3, "y": 1, **with_the_weak_one}).status_code == 200
    assert table(client, "noise") == pytest.approx(noise, rel=0.02)


@pytest.mark.parametrize("name", ["A1g/E2g", "ratio_peaks"])
def test_custom_parameter_is_calculated_again_on_a_new_map(client, name):
    load(client, small_map())
    run(client, MODEL)
    client.post("/api/map/custom-parameter", json={"name": name, "expression": "peak2_amp / peak1_amp"})
    assert name in client.get("/api/map/results").json()["available_parameters"]
    run(client, {**MODEL, **capped(200.0)})
    assert name in client.get("/api/map/results").json()["available_parameters"]
    assert table(client, name) == pytest.approx(table(client, "peak2_amp") / table(client, "peak1_amp"), rel=1e-12)


@pytest.mark.parametrize("name, same", [("peak1 amp", "peak1_amp"), ("ratio-p1-p2", "ratio_p1_p2"), ("My/ratio", "My ratio")])
def test_two_parameters_that_a_formula_could_not_tell_apart_are_refused(client, name, same):
    load(client, small_map())
    run(client, MODEL)
    create = lambda name: client.post("/api/map/custom-parameter", json={"name": name, "expression": "peak2_amp * 2"})
    assert create("My ratio").status_code == 200
    ratio = table(client, "ratio_p1_p2")
    reply = create(name)
    assert (reply.status_code, reply.json()["detail"]) == (
        400, f"In a formula '{name}' would be written like '{same}'. Choose another name.")
    assert np.array_equal(table(client, "ratio_p1_p2"), ratio)
    assert create("My ratio").status_code == 200           # the same one is defined again


def make(client, **formulas):
    """Own parameters; "_" stands for a blank in their names."""
    for name, expression in formulas.items():
        reply = client.post("/api/map/custom-parameter", json={"name": name.replace("_", " "), "expression": expression})
        assert reply.status_code == 200, reply.text


def own(client):
    """``(the formulas, what the page tells about them)``"""
    reply = client.get("/api/map/results").json()
    assert set(reply["own_formulas"]) <= set(reply["available_parameters"])
    return reply["own_formulas"], reply["info"]["own_parameters"]


def test_a_custom_parameter_does_not_take_the_place_of_a_peak_of_the_next_map(client):
    load(client, small_map())
    run(client, MODEL)
    make(client, peak3_amp="peak2_amp * 2", sum="peak3_amp + peak1_amp", twice="2 * sum", rest="peak1_amp")
    run(client, {**MODEL, "num_peaks": 3, "peaks": [*MODEL["peaks"], {"position": 395, "width": 6}]})
    assert own(client) == ({"rest": "peak1_amp"}, [
        '"peak3 amp" was left out: this map has a result of that name. Its formula was peak2_amp * 2',
        '"sum" was left out: it is made of "peak3 amp". Its formula was peak3_amp + peak1_amp',
        '"twice" was left out: it is made of "sum". Its formula was 2 * sum'])


E2G, A1G = MODEL["peaks"]
SHOULDER = {"position": 395.0, "width": 6.0}


@pytest.mark.parametrize("peaks, first, second", [
    ([E2G, SHOULDER, A1G], 1, 3), ([A1G, E2G], 2, 1), ([SHOULDER, A1G, E2G], 3, 2),
    ([{**E2G, "position": 383.0}, {**A1G, "position": 409.5}], 1, 2),               # moved by hand, and the same peaks
])
def test_a_formula_follows_its_peaks_when_their_numbers_change(client, peaks, first, second):
    load(client, small_map())
    run(client, MODEL)
    make(client, distance="peak2_pos - peak1_pos", half="distance / 2", heights="ratio_p1_p2 + peak1_amp*0", best="r_squared")
    before = {name: np.median(table(client, name)) for name in ("distance", "half", "heights")}
    run(client, {"num_peaks": len(peaks), "peaks": peaks})
    formulas, told = own(client)
    assert formulas["distance"] == f"peak{second}_pos - peak{first}_pos" and formulas["best"] == "r_squared"
    np.testing.assert_allclose(table(client, "distance"), table(client, f"peak{second}_pos") - table(client, f"peak{first}_pos"), rtol=1e-12)
    assert {name: np.median(table(client, name)) for name in before} == pytest.approx(before, rel=0.1)
    changed = [name for name in ("distance", "heights") if (first, second) != (1, 2)]
    assert [line.split('"')[1] for line in told] == changed
    assert all("follows its peaks, which have other numbers in this map: " + formulas[name] in line for name, line in zip(changed, told))


@pytest.mark.parametrize("peaks, numbers", [
    ([E2G, SHOULDER, A1G], [1, None, 2]), ([A1G, E2G], [2, 1]), ([A1G], [2]),
    ([{**E2G, "position": 379.0}, {**A1G, "position": 411.0}], [1, 2]),             # moved by hand, and the same peaks
    ([{**E2G, "position": 350.0, "assignment": "J1"}, A1G], [None, 2]),              # its row was given to another peak
])
@pytest.mark.parametrize("named", [True, False])
def test_a_peak_keeps_its_id_from_one_map_to_the_next(client, named, peaks, numbers):
    """The page keeps the ranges and titles typed for a peak under it: the row of the peak table is new after every detection."""
    load(client, small_map())
    ids = lambda: client.get("/api/map/results").json()["info"]["peak_ids"]
    rows = lambda some: [{key: value for key, value in peak.items() if named or key != "assignment"} for peak in some]
    assert run(client, {**MODEL, "peaks": rows(MODEL["peaks"]), "rows": ["a", "b"]})["status"] == "completed"
    before = ids()
    assert len(set(before)) == 2
    # They stay where they start: a peak that finds its way back to 383 is the one that was there.
    assert run(client, {"num_peaks": len(peaks), "peaks": rows(peaks), "rows": ["a", "b", "c"][:len(peaks)], "max_shift": 5.0})["status"] == "completed"
    after = ids()
    assert [before.index(one) + 1 if one in before else None for one in after] == numbers and len(set(after)) == len(peaks)


def test_a_peak_that_was_left_out_of_a_map_is_the_same_one_when_it_is_back(client):
    """Its row is unticked to see what the map is like without it, and ticked again."""
    load(client, small_map())
    ids = lambda: client.get("/api/map/results").json()["info"]["peak_ids"]

    def ids_with(*peaks):
        assert run(client, {"num_peaks": len(peaks), "peaks": peaks, "max_shift": 3.0})["status"] == "completed"
        return ids()

    other = {"position": 340.0, "width": 6.0}
    first, second = ids_with(E2G, A1G)
    assert ids_with(A1G) == [second]
    [third] = ids_with(other)
    assert third not in (first, second)
    assert ids_with({**E2G, "position": 384.4, "assignment": ""}) == [first]                            # found on the same band
    assert ids_with(E2G, other, A1G) == [first, third, second]
    assert ids_with(A1G, other) == [second, third]


@pytest.mark.parametrize("before, now, numbers", [
    # 2LA and E2g of WS2 are close: one is taken out on one side, another one is added on the other side.
    ([350.0, 356.5], [343.5, 350.0], [None, 1]),
    ([350.0, 354.0], [346.0, 350.0], [None, 1]),
    ([350.0, 356.5], [343.6, 350.2], [None, 1]),                                    # after "Auto-detect" on another crop
    ([(350.0, 5.0, "2LA"), (356.5, 5.0, "E2g")], [(343.5, 5.0, "ZA"), (351.0, 5.0, "2LA")], [None, 1]),
    ([350.0, 354.0], [352.0, 356.0], [1, 2]),                                       # both moved by hand
    ([(440.0, 100.0, ""), 450.0], [450.0, (455.0, 90.0, "")], [2, 1]),              # a wide one moved past a narrow one
    ([(450.0, 90.0, ""), (450.0, 5.0, "")], [(450.0, 5.5, ""), (450.0, 80.0, "")], [2, 1]),     # one inside the other
    ([(383.0, 5.0, "A1g"), (407.0, 5.0, "E2g")], [(383.0, 5.0, "E2g"), (407.0, 5.0, "A1g")], [1, 2]),       # names corrected
    ([350.0, 354.0], [346.1, 350.1], [None, 1]),                                    # found again, and not quite where it was typed
    ([(350.0, 5.0, "2LA"), (354.0, 5.0, "E2g")], [(346.0, 5.0, "ZA"), (350.1, 5.0, "2LA")], [None, 1]),
    ([(350.6, 12.0, ""), (355.4, 11.0, "")], [(345.4, 11.0, ""), (350.7, 14.0, "")], [None, 1]),            # and as wide as their distance
    ([(520.7, 4.0, "Si")], [(511.0, 7.0, "SiGe")], [None]),                         # another one, as its name says
    ([(383.0, 5.0, "E2g")], [(384.5, 5.0, "E'")], [1]),                             # the same band under another name
    ([(450.0, 60.0, "2LA")], [(470.0, 60.0, "A2u")], [None]),                       # wide ones too
    ([(450.0, 60.0, "")], [(470.0, 60.0, "2LA")], [1]),
    ([400.0, 405.0], [408.0, 409.5], [1, 2]),                                       # both were moved to the same side
    ([(400.0, 60.0, ""), (410.0, 60.0, "")], [(412.0, 60.0, ""), (420.0, 60.0, "")], [1, 2]),
    ([(451.5, 80.0, ""), (453.0, 10.0, "")], [(452.0, 11.0, ""), (453.1, 75.0, "")], [2, 1]),               # a narrow one on a wide one
    ([(451.5, 80.0, ""), (453.0, 10.0, "")], [(452.0, 11.0, ""), (453.01, 75.0, "")], [2, 1]),
])
def test_a_peak_is_not_taken_for_its_neighbour(before, now, numbers):
    def peaks(some):
        rows = [one if isinstance(one, tuple) else (one, 5.0, "") for one in some]
        return [{"name": name, "start": place, "width": fwhm, "position": place, "fwhm": fwhm} for place, fwhm, name in rows]

    same = map_service.same_peaks(peaks(before), peaks(now), len(before))
    assert [next((i + 1 for i, j in same.items() if j == n), None) for n in range(len(now))] == numbers


@pytest.mark.parametrize("typed, found, then", [
    # Real maps: the last one stopped at its limit, and from there the fit went on to another band.
    ([(386.0, 6.0), (409.0, 6.0), (420.0, 6.0)], [(385.62, 3.46), (409.45, 3.25), (440.0, 40.0)],
     [(385.62, 3.46), (409.45, 3.25), (462.38, 18.6)]),
    ([(351.0, 8.0), (386.0, 6.0), (418.0, 6.0)], [(368.5, 1.8), (385.623, 3.457), (438.0, 40.0)],
     [(348.5, 40.0), (385.6, 3.5), (462.29, 21.1)]),
    # Each one starts nearer to where the other one was: 409 is found at 400, and that one at 391.
    ([(400.0, 6.0), (409.0, 6.0)], [(391.0, 7.0), (400.0, 9.0)], [(391.0, 7.0), (400.0, 9.0)]),
    # Two that stopped at the same limit
    ([(408.0, 6.0), (420.0, 6.0)], [(415.0, 15.0), (415.0, 20.0)], [(409.4, 3.2), (425.0, 20.0)]),
    ([(408.0, 6.0), (420.0, 6.0)], [(415.0, 20.0), (415.0, 20.0)], [(409.4, 3.2), (425.0, 20.0)]),
])
def test_a_peak_that_starts_where_it_was_found_is_the_same(typed, found, then):
    """"Use as start values", and that undone."""
    def peaks(starts, ends):
        return [{"name": "", "start": round(place, 2), "width": round(width, 2), "position": position, "fwhm": fwhm}
                for (place, width), (position, fwhm) in zip(starts, ends)]

    first, taken_over = peaks(typed, found), peaks(found, then)
    each = {i: i for i in range(len(typed))}
    assert map_service.same_peaks(first, taken_over, len(first)) == each
    assert map_service.same_peaks(taken_over, first, len(first)) == each


@pytest.mark.parametrize("last, now", [
    ((513.0, 13.8, 520.5, 3.86), (520.5, 3.86, 520.5, 3.86)),       # taken over: where the older one was found too
    ((520.5, 3.86, 520.52, 3.87), (520.5, 3.86, 520.52, 3.87)),     # the same table again
    ((519.0, 40.0, 519.4, 38.0), (519.0, 5.8, 520.5, 3.86)),        # another FWHM, the one of the older one
])
@pytest.mark.parametrize("name", ["", "Si"])
def test_a_peak_of_the_last_map_comes_before_an_older_one_of_that_place(last, now, name):
    row = lambda start, width, position, fwhm: {"name": name, "start": start, "width": width, "position": position, "fwhm": fwhm}
    older = row(519.0, 5.8, 520.5, 3.86)
    assert map_service.same_peaks([row(*last), older], [row(*now)], 1) == {0: 0}
    # Taken out of the last map, and back with the values that were found
    assert map_service.same_peaks([row(300.0, 10.0, 301.0, 9.0), older], [{**row(520.5, 3.86, 531.0, 9.0), "name": ""}], 1) == {1: 0}


@pytest.mark.parametrize("names, widths", [(("broad", "narrow"), (60.0, 4.0)), (("", ""), (60.0, 4.0)), (("broad", "narrow"), (10.0, 10.0))])
def test_of_two_peaks_that_start_in_the_same_place_the_right_one_is_left(names, widths):
    """Without the narrow one the wide one is fitted to the narrow band, as narrow as the other one was."""
    row = lambda one, fwhm: {"name": names[one], "start": 400.0, "width": widths[one], "position": 400.0, "fwhm": fwhm}
    known = [row(0, 60.0), row(1, 4.0)]
    assert map_service.same_peaks(known, [row(0, 4.7)], 2) == {0: 0}
    assert map_service.same_peaks(known, [row(1, 45.0)], 2) == {1: 0}


def test_a_peak_of_an_earlier_map_is_not_looked_for_far_away():
    peaks = lambda place: [{"name": "", "start": place, "width": 90.0, "position": place, "fwhm": 90.0}]
    assert map_service.same_peaks(peaks(450.0), peaks(475.0), 1) == {0: 0}          # a wide one, moved by hand
    assert map_service.same_peaks(peaks(450.0), peaks(475.0), 0) == {}
    assert map_service.same_peaks(peaks(450.0), peaks(457.0), 0) == {0: 0}


def test_a_formula_stays_while_its_peaks_are_typed_found_and_typed_again(client):
    """One is unticked, "Auto-detect" finds both a little beside, and "Undo" brings the typed ones back."""
    load(client, small_map())
    run(client, MODEL)
    run(client, {"num_peaks": 1, "peaks": [A1G]})
    found = [{"position": 383.12, "width": 4.9}, {"position": 407.08, "width": 6.1}]
    run(client, {"num_peaks": 2, "peaks": found})
    make(client, distance="peak2_pos - peak1_pos", strain="(peak1_pos - 384) / -2.1")
    run(client, MODEL)
    assert own(client) == ({"distance": "peak2_pos - peak1_pos", "strain": "(peak1_pos - 384) / -2.1"}, [])


def test_a_formula_whose_peak_is_gone_is_left_out_and_shown(client):
    load(client, small_map())
    run(client, {**MODEL, "peak_shape": "voigt"})
    make(client, distance="peak2_pos - peak1_pos", mixing="peak2_eta", height="peak2_amp")
    run(client, {"num_peaks": 1, "peaks": [A1G]})
    formulas, told = own(client)
    assert formulas == {"height": "peak1_amp"}
    assert [line.split(":")[0] for line in told] == ['"distance" was left out', '"mixing" was left out', '"height" follows its peaks, which have other numbers in this map']
    assert re.search(r"no peak near 38[34] cm⁻¹\. Its formula was peak2_pos - peak1_pos$", told[0])
    assert told[1] == '"mixing" was left out: this map has no peak1_eta. Its formula was peak2_eta'


def test_a_formula_that_gets_too_long_does_not_stop_the_map(client):
    load(client, small_map())
    run(client, MODEL)
    make(client, long="ratio_p1_p2" + " + 1" * 246, twice="2 * long", other="peak1_amp")        # 995 characters of 1000
    assert run(client, {"num_peaks": 2, "peaks": [A1G, E2G]})["status"] == "completed"
    formulas, told = own(client)
    assert formulas == {"other": "peak2_amp"}
    assert [line.split(".")[0] for line in told[:2]] == [
        '"long" was left out: it would be too long with the numbers its peaks have in this map', '"twice" was left out: it is made of "long"']


def test_an_area_is_told_when_the_shape_of_the_peaks_changes(client):
    load(client, small_map())
    run(client, MODEL)
    make(client, area="pi / 2 * peak2_amp * peak2_fwhm", distance="peak2_pos - peak1_pos")
    run(client, {**MODEL, "peak_shape": "gaussian"})
    assert own(client)[1] == ['"area" was made for Lorentzian peaks, and the ones of this map are Gaussian. '
                              "If it is an area, its formula must change: pi / 2 * peak2_amp * peak2_fwhm"]
    run(client, {**MODEL, "peak_shape": "gaussian"})
    assert own(client)[1] == []


def test_an_own_parameter_can_be_removed(client):
    load(client, small_map())
    run(client, MODEL)
    make(client, distance="peak2_pos - peak1_pos", half="distance / 2")
    client.post("/api/map/custom-parameter", json={"name": "ratio_p1_p2", "expression": "peak1_amp"})
    remove = lambda name: client.delete("/api/map/custom-parameter", params={"name": name})
    reply = remove("distance")
    assert (reply.status_code, reply.json()["detail"]) == (400, "'half' is made of 'distance'. Remove 'half' first.")
    assert [remove(name).status_code for name in ("half", "distance", "distance", "peak1_pos", "ratio_p1_p2", "ratio_p1_p2")] == [200, 200, 400, 400, 200, 400]
    left = client.get("/api/map/results").json()["available_parameters"]
    assert not {"half", "distance"} & set(left) and "peak1_pos" in left
    np.testing.assert_allclose(table(client, "ratio_p1_p2"), table(client, "peak1_amp") / table(client, "peak2_amp"), rtol=1e-12)


def test_a_parameter_without_a_name_gets_a_new_one_and_can_be_used_in_a_formula(client):
    load(client, small_map())
    run(client, MODEL)
    make = lambda **body: client.post("/api/map/custom-parameter", json=body).json()["parameter"]
    assert make(name="custom 1", expression="peak1_amp") == "custom 1"
    assert [make(expression="peak1_amp"), make(expression="peak2_amp")] == ["custom_2", "custom_3"]
    make(name="2D/G (µ)", expression="peak2_amp / peak1_amp")
    reply = client.get("/api/map/results").json()
    names = dict(zip(reply["available_parameters"], reply["formula_names"], strict=True))
    assert names["peak1_amp"] == "peak1_amp"
    make(name="twice", expression=f"2 * {names['2D/G (µ)']}")
    assert table(client, "twice") == pytest.approx(2 * table(client, "peak2_amp") / table(client, "peak1_amp"), rel=1e-12)


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------

@pytest.fixture()
def gate(monkeypatch):
    """A calculation waits until the gate is open: "while it runs" does not depend on
    the speed of the computer. The gate starts open."""
    opened = threading.Event()
    opened.set()
    fit_map = map_service.fit_map

    def held(*args, **kwargs):
        assert opened.wait(30)
        return fit_map(*args, **kwargs)

    monkeypatch.setattr(map_service, "fit_map", held)
    yield opened
    opened.set()


def test_status_describes_the_last_job(client):
    load(client, small_map())
    assert client.get("/api/map/status").json()["status"] == "idle"
    job = start(client, MODEL)
    wait(client)
    status = client.get("/api/map/status").json()
    assert (status["job_id"], status["status"], status["progress"]) == (job, "completed", 1.0)


def test_cancelled_map_keeps_the_previous_results(client, gate):
    load(client, small_map())
    run(client, MODEL)
    before = everything(client)
    gate.clear()
    start(client, {**MODEL, **capped(200.0)})
    assert client.get("/api/map/status").json()["status"] == "running"
    assert client.post("/api/map/cancel").json() == {"cancelled": True}
    gate.set()
    assert wait(client)["status"] == "cancelled"
    assert everything(client) == before


def test_a_pixel_is_answered_from_one_map_also_when_the_next_one_ends_meanwhile(client, monkeypatch):
    load(client, small_map())
    run(client, ONE_PEAK)
    session = session_manager.get_or_create_session(client.session_id)[1]
    prepare, jobs = map_service.processed_spectrum, []

    def and_the_next_map_ends(*args):
        """While the spectrum of the pixel is prepared, or as soon as the answer is ready."""
        if not jobs:
            jobs.append(map_service.start_map(session, MapAnalysisRequest(**MODEL)))
            until = time.monotonic() + 1.0
            while jobs[0].status == "running" and time.monotonic() < until:
                time.sleep(0.01)
        return prepare(*args)

    monkeypatch.setattr(map_service, "processed_spectrum", and_the_next_map_ends)
    assert len(point(client, 3, 1)["peaks"]) == 1
    assert wait(client)["status"] == "completed"
    assert len(point(client, 3, 1)["peaks"]) == 2


def test_the_last_steps_can_be_cancelled_too_and_need_no_table_of_all_the_models(monkeypatch):
    """They are at the end of the bar, where a map of 10,000 spectra ran out of memory."""
    monkeypatch.setattr(peak_engine, "worker_count", lambda tasks: 1)
    count = 25
    content, _centres = customer_map(count, 1.0)
    spectra = SpectraIndex(process_leuven_format(content.decode()))
    spec = FitSpec(3, "voigt", "curve_fit", tuple(Seed(place, 6.0) for place in (383.0, 405.0, 425.0)))
    seen = []

    def progress(fraction):
        seen.append(fraction)
        if fraction > 0.79 and not tracemalloc.is_tracing():
            tracemalloc.start()

    try:
        fit_map(spectra, spec, Preprocessing(), 0, progress=progress)
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert most < count ** 2 * 13 * len(SHIFT) * 8
    for moment in (0.80, 0.90, 0.969):
        seen.clear()
        with pytest.raises(Cancelled):
            fit_map(spectra, spec, Preprocessing(), 0, progress=seen.append,
                    cancelled=lambda: bool(seen) and seen[-1] >= moment)


def test_cancel_without_a_running_map_says_so(client):
    load(client, small_map())
    run(client, MODEL)
    assert client.post("/api/map/cancel").json() == {"cancelled": False}
    assert client.get("/api/map/status").json()["status"] == "completed"


def test_second_start_is_refused_while_a_map_runs(client, gate):
    load(client, small_map())
    gate.clear()
    first = start(client, MODEL)
    second = client.post("/api/map/analyze", json=MODEL)
    assert second.status_code == 409
    assert "already running" in second.json()["detail"]
    gate.set()
    status = wait(client)
    assert (status["job_id"], status["status"]) == (first, "completed")


def test_failed_map_is_an_error_although_older_results_exist(client):
    load(client, small_map())
    run(client, MODEL)
    before = everything(client)
    status = run(client, {"num_peaks": 1, "peaks": [{"position": 900.0, "width": 5.0}]})
    assert status["status"] == "error"
    assert status["message"].startswith("Peak 1 (900 cm⁻¹) is outside the part of the spectrum that is fitted, ")
    assert "Use another pixel" not in status["message"]
    assert everything(client) == before


NO_PEAKS = [
    pytest.param({}, id="no body"),
    pytest.param({"json": {}}, id="empty body"),
    pytest.param({"json": {"use_reference_point": True}}, id="only an option"),
    pytest.param({"json": {"num_peaks": 2}}, id="only the number of peaks"),
]


@pytest.mark.parametrize("request_", NO_PEAKS)
def test_map_without_peaks_repeats_the_last_fit(client, request_):
    load(client, small_map())
    fit = client.post("/api/fitting/fit", json={
        **MODEL, "peak_shape": "gaussian", "method": "curve_fit", "use_rigid_constraints": True,
        "rigid_constraints": {"0": {"position": [None, 382.5]}, "1": {"width": [6.5, 8.0]}}}).json()
    reply = client.post("/api/map/analyze", **request_)
    assert reply.status_code == 200, reply.text
    assert wait(client)["status"] == "completed"
    info = client.get("/api/map/results").json()["info"]
    assert info["spec"] == fit["spec"]
    assert info["spec"]["labels"] == ["E2g", "A1g"]
    assert info["reference"]["r_squared"] == fit["r_squared"]
    assert table(client, "peak1_pos").max() <= 382.5 + 1e-9


def test_a_map_knows_the_rows_of_the_peak_table_that_it_was_made_with(client):
    """The page calls the peaks of the map by the names that these rows have now."""
    load(client, small_map())
    assert run(client, {**MODEL, "rows": ["row-7", "row-2"]})["status"] == "completed"
    info = client.get("/api/map/results").json()["info"]
    assert info["rows"] == ["row-7", "row-2"] and "rows" not in info["spec"]
    assert run(client, MODEL)["status"] == "completed"
    assert client.get("/api/map/results").json()["info"]["rows"] == []


@pytest.mark.parametrize("request_", NO_PEAKS)
def test_map_without_a_fit_is_refused_with_what_to_do(client, request_):
    load(client, small_map())
    reply = client.post("/api/map/analyze", **request_)
    assert reply.status_code == 400
    assert "Fit one spectrum on the Fit page first" in reply.json()["detail"]


# ---------------------------------------------------------------------------
# The fit that a map begins with
# ---------------------------------------------------------------------------

def single_fit(client):
    """The fit of the Fit page, without what tells who made it and when."""
    reply = client.get("/api/fitting/results").json()
    if "has_fit" in reply:
        return None
    del reply["fit_context"]["fitted_at"], reply["fit_context"]["rows"], reply["fit_context"]["of_map"]
    return reply


def workbook(client):
    """The cells of its Excel file, without the times."""
    book = openpyxl.load_workbook(io.BytesIO(client.post("/api/fitting/export-results", json={}).content))
    return [[cell.value for cell in row] for sheet in book for row in sheet if "(UTC)" not in str(row[0].value)]


@pytest.mark.parametrize("picked", [None, {"x": 3, "y": 2}], ids=["the middle", "a chosen spectrum"])
def test_who_goes_straight_to_the_map_finds_its_first_fit_on_the_fit_page(client, picked):
    load(client, small_map())
    if picked:
        assert client.post("/api/data/set-sample", json=picked).status_code == 200
    assert run(client, {**MODEL, "rows": ["row-7", "row-2"]})["status"] == "completed"
    assert client.get("/api/data/info").json()["has_fit"]
    assert client.get("/api/fitting/results").json()["fit_context"]["rows"] == ["row-7", "row-2"]
    of_the_map, its_file = single_fit(client), workbook(client)
    assert client.post("/api/fitting/fit", json=MODEL).status_code == 200
    assert client.get("/api/fitting/results").json()["fit_context"]["rows"] == []
    assert single_fit(client) == of_the_map and workbook(client) == its_file


def test_the_next_map_replaces_the_fit_that_a_map_left(client):
    """As long as no spectrum was fitted alone. A map with an emptied peak table repeats the one before."""
    load(client, small_map())
    for body, peaks, sample in ((ONE_PEAK, 1, [1, 1]), ({}, 1, [1, 1]), (MODEL, 2, [3, 2]), ({}, 2, [0, 0])):
        assert client.post("/api/data/set-sample", json=dict(zip("xy", sample))).status_code == 200
        assert run(client, body)["status"] == "completed"
        info, fit = client.get("/api/map/results").json()["info"], client.get("/api/fitting/results").json()
        assert info["spec"]["num_peaks"] == peaks
        assert fit["spec"] == info["spec"] and fit["r_squared"] == info["reference"]["r_squared"]
        assert (fit["fit_context"]["sample_coords"], fit["stale"]) == (sample, False)


@pytest.mark.parametrize("before", [False, True], ids=["the first map", "after a map that left its fit"])
def test_a_map_leaves_the_fit_of_the_user_alone(client, gate, before):
    """Also one that was made while the map ran."""
    load(client, small_map())
    if before:
        assert run(client, ONE_PEAK)["status"] == "completed"
    gate.clear()
    start(client, MODEL)
    assert client.post("/api/fitting/fit", json={"num_peaks": 1, "peaks": [{"position": 406.0, "width": 7.0}]}).status_code == 200
    own = client.get("/api/fitting/results").json()
    gate.set()
    assert wait(client)["status"] == "completed"
    assert client.get("/api/fitting/results").json() == own
    assert run(client, MODEL)["status"] == "completed"
    assert client.get("/api/fitting/results").json() == own


def test_a_map_that_does_not_end_leaves_no_fit(client, gate):
    load(client, small_map())
    gate.clear()
    start(client, MODEL)
    client.post("/api/map/cancel")
    gate.set()
    assert wait(client)["status"] == "cancelled" and single_fit(client) is None
    outside = {"num_peaks": 1, "peaks": [{"position": 900.0, "width": 5.0}]}
    assert run(client, outside)["status"] == "error" and single_fit(client) is None
    assert run(client, MODEL)["status"] == "completed"
    left = client.get("/api/fitting/results").json()
    assert run(client, outside)["status"] == "error" and client.get("/api/fitting/results").json() == left


def test_the_fit_of_a_map_is_of_the_spectrum_it_began_with(client, gate):
    """Another one was chosen while the map ran."""
    load(client, small_map())
    client.post("/api/data/set-sample", json={"x": 3, "y": 2})
    gate.clear()
    start(client, MODEL)
    client.post("/api/data/set-sample", json={"x": 0, "y": 0})
    gate.set()
    assert wait(client)["status"] == "completed"
    fit = client.get("/api/fitting/results").json()
    assert (fit["fit_context"]["sample_coords"], fit["stale"]) == ([3.0, 2.0], True)
