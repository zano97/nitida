"""
What the interface relies on in the figures: it finds, renames and colours the curves
of a fit by their ``meta``, and it draws maps that have pixels without a result.
"""
import base64
import re
import time
from collections import Counter

import numpy as np
import pytest

SHIFT = np.round(np.linspace(1200.0, 1700.0, 126), 3)
OFFSET = 5000.0                       # far from zero: an axis that starts at 0 would be seen
GAP = (1, 2)                          # row y, column x of the pixel without a result

# Not in the order of the shift, as after "Add peak".
PEAKS = [{"position": 1622.0, "width": 18.0}, {"position": 1345.0, "width": 35.0, "assignment": "D"},
         {"position": 1578.0, "width": 30.0, "assignment": "G"}]
MODEL = {"num_peaks": 3, "peaks": PEAKS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ok(reply):
    assert reply.status_code == 200, reply.text
    return reply.json()


def load(client):
    """3 x 3 pixels with three bands; the one at ``GAP`` is constant."""
    rng = np.random.default_rng(2)
    lines = []
    for n in range(9):
        y = OFFSET + rng.normal(0.0, 4.0, len(SHIFT))
        for height, centre, fwhm in ((150.0, 1620.0, 20.0), (300.0 + 9 * n, 1350.0, 40.0), (800.0, 1580.0, 28.0)):
            y += height / (1.0 + ((SHIFT - centre) / (0.5 * fwhm)) ** 2)
        if divmod(n, 3) == GAP:
            y[:] = OFFSET
        lines.append(f"Frame {n + 1} (Position: {n % 3};{n // 3};0)")
        lines += [f"{a};{b:.3f}" for a, b in zip(SHIFT, y)]
    ok(client.post("/api/data/upload", files={"file": ("map.csv", "\r\n".join(lines).encode())},
                   data={"data_format": "Auto"}))


def subtract_background(client):
    ok(client.post("/api/background/apply", json={
        "params": {"method": "SNIP", "iterations": 60}, "excluded_regions": [], "cosmic_ray_removal": False}))


def fit(client):
    return ok(client.post("/api/fitting/fit", json=MODEL))


def fit_plot(client, **body):
    return ok(client.post("/api/viz/fit-plot", json=body))


def run_map(client):
    ok(client.post("/api/map/analyze", json=MODEL))
    deadline = time.monotonic() + 60
    while (status := ok(client.get("/api/map/status")))["status"] == "running":
        assert time.monotonic() < deadline, "the map analysis does not end"
        time.sleep(0.01)
    assert status["status"] == "completed"


def numbers(values):
    """An array as plotly sends it: a list, or packed in base64."""
    if not isinstance(values, dict):
        return np.array(values, dtype=float)
    shape = [int(n) for n in str(values.get("shape", -1)).split(",")]
    return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).reshape(shape)


def traces(figure, role):
    return [trace for trace in figure["data"] if trace["meta"]["role"] == role]


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("background", [True, False])
@pytest.mark.parametrize("components", [True, False])
@pytest.mark.parametrize("residuals", [True, False])
def test_every_curve_says_what_it_is(client, background, components, residuals):
    load(client)
    if background:
        subtract_background(client)
    fit(client)
    figure = fit_plot(client, show_components=components, show_residuals=residuals)
    expected = {"data": 1, "fit": 1}
    if background:
        expected["background"] = 1
    if components:
        expected.update(peak=3, floor=3)
    if residuals:
        expected["residual"] = 1
    assert Counter(trace["meta"]["role"] for trace in figure["data"]) == expected


def test_peaks_are_numbered_from_1_in_the_order_of_the_user(client):
    load(client)
    result = fit(client)
    peaks = traces(fit_plot(client), "peak")
    assert [peak["meta"]["peak"] for peak in peaks] == [1, 2, 3]
    tops = [peak["x"][int(np.argmax(peak["y"]))] for peak in peaks]
    assert tops == pytest.approx([row["position"] for row in PEAKS], abs=8.0)
    assert tops == pytest.approx([peak["position"] for peak in result["peaks"]], abs=4.0)


def test_the_legend_reads_from_the_data_to_the_background(client):
    """Left alone, plotly turns the legend upside down when curves are filled."""
    load(client)
    subtract_background(client)
    fit(client)
    figure = fit_plot(client)
    assert figure["layout"]["legend"]["traceorder"] == "normal"
    listed = sorted((t for t in figure["data"] if t.get("showlegend") is not False), key=lambda t: t["legendrank"])
    assert [t["name"] for t in listed] == [
        "Experimental Data", "Total Fit", "Peak 1", "Peak 2", "Peak 3", "SNIP Background"]


def test_every_peak_is_filled_down_to_its_own_floor(client):
    """plotly fills a curve down to the one before it: they must not be separated."""
    load(client)
    subtract_background(client)
    result = fit(client)
    data = fit_plot(client)["data"]
    for i, trace in enumerate(data):
        if trace["meta"]["role"] == "peak":
            number, floor = trace["meta"]["peak"], data[i - 1]
            assert trace["fill"] == "tonexty"
            assert floor["meta"] == {"role": "floor", "peak": number}
            height = np.max(np.array(trace["y"]) - np.array(floor["y"]))
            assert height == pytest.approx(result["peaks"][number - 1]["amplitude"], rel=0.05)


@pytest.mark.parametrize("background", [True, False])
def test_y_axis_covers_the_data_and_not_much_more(client, background):
    """The area under the background reaches down to zero; the axis must not."""
    load(client)
    if background:
        subtract_background(client)
    fit(client)
    figure = fit_plot(client)
    low, high = figure["layout"]["yaxis"]["range"]
    shown = np.concatenate([trace["y"] for role in ("data", "fit", "background") for trace in traces(figure, role)])
    assert low < shown.min() and shown.max() < high
    assert high - low < 1.3 * np.ptp(shown)


def test_the_y_axis_reaches_down_to_the_floor_of_the_peaks(client):
    """The wings of a broad band go beyond the range: its floor lies far below all the data."""
    y = OFFSET + 1000.0 / (1.0 + ((SHIFT - 1450.0) / 200.0) ** 2) + np.random.default_rng(3).normal(0.0, 1.0, len(SHIFT))
    ok(client.post("/api/data/upload", data={"data_format": "Auto"},
                   files={"file": ("broad.txt", "\n".join(f"{a}\t{b:.3f}" for a, b in zip(SHIFT, y)).encode())}))
    ok(client.post("/api/fitting/fit", json={"num_peaks": 1, "peaks": [{"position": 1450.0, "width": 300.0}]}))
    figure = fit_plot(client)
    floor = min(traces(figure, "floor")[0]["y"])
    assert figure["layout"]["yaxis"]["range"][0] < floor < y.min() - 200
    assert fit_plot(client, show_components=False)["layout"]["yaxis"]["range"][0] > floor


def test_residuals_have_their_own_axis(client):
    load(client)
    fit(client)
    figure = fit_plot(client, show_residuals=True)
    assert [trace["yaxis"] for trace in traces(figure, "residual")] == ["y2"]
    low, high = figure["layout"]["yaxis2"]["range"]
    residual = np.array(traces(figure, "residual")[0]["y"])
    assert low < residual.min() and residual.max() < high


def test_without_residuals_there_is_no_second_axis(client):
    load(client)
    fit(client)
    figure = fit_plot(client, show_residuals=False)
    assert not {"xaxis2", "yaxis2"} & set(figure["layout"])
    assert {trace.get("yaxis", "y") for trace in figure["data"]} == {"y"}


def test_plot_shows_the_spectrum_the_fit_was_run_on(client):
    """Also after the crop and the background were changed: no fit over other data."""
    load(client)
    fit(client)
    before = fit_plot(client)
    subtract_background(client)
    ok(client.post("/api/fitting/crop?min_shift=1300&max_shift=1500"))
    assert fit_plot(client) == before


# ---------------------------------------------------------------------------
# Maps with gaps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("route, body", [
    ("heatmap-plot", {}),
    ("heatmap-plot", {"interpolation": "Smooth (Gaussian)"}),
    ("surface-plot", {}),
    ("surface-plot", {"show_contours": True}),
])
def test_gap_stays_a_gap(client, route, body):
    load(client)
    run_map(client)
    z = numbers(ok(client.post(f"/api/viz/{route}", json={"parameter": "peak2_amp", **body}))["data"][0]["z"])
    assert z.shape == (3, 3)
    assert np.argwhere(~np.isfinite(z)).tolist() == [list(GAP)]


def test_gap_stays_a_gap_in_the_enlarged_picture(client):
    load(client)
    run_map(client)
    figure = ok(client.post("/api/viz/heatmap-plot", json={"parameter": "peak2_amp", "interpolation": "Smooth (Bicubic)"}))
    z = numbers(figure["data"][0]["z"])
    empty = ~np.isfinite(z)
    row, column = (int((place + 0.5) * size / 3) for place, size in zip(GAP, z.shape))
    assert empty[row, column]
    assert empty.mean() == pytest.approx(1 / 9, abs=0.05)


@pytest.mark.parametrize("route", ["heatmap-plot", "surface-plot"])
def test_map_is_drawn_with_the_values_of_the_table(client, route):
    load(client)
    run_map(client)
    table = ok(client.get("/api/map/table", params={"parameter": "peak2_amp"}))
    drawn = ok(client.post(f"/api/viz/{route}", json={"parameter": "peak2_amp"}))["data"][0]
    assert np.array_equal(numbers(drawn["z"]), np.array(table["z"], dtype=float), equal_nan=True)
    assert (numbers(drawn["x"]).tolist(), numbers(drawn["y"]).tolist()) == (table["x"], table["y"])


@pytest.mark.parametrize("free, anchor", [(False, "y"), (True, None)])
def test_axes_of_the_heatmap_end_where_the_map_ends(client, free, anchor):
    load(client)
    run_map(client)
    layout = ok(client.post("/api/viz/heatmap-plot", json={"parameter": "peak2_amp", "free_zoom": free}))["layout"]
    assert layout["xaxis"].get("scaleanchor") == anchor
    # "range", the default of Plotly, would keep the scales equal by adding empty bands around the map.
    assert (layout["xaxis"]["constrain"], layout["yaxis"]["constrain"]) == ("domain", "domain")


def test_colours_of_a_surface_ignore_the_gap(client):
    load(client)
    run_map(client)
    surface = ok(client.post("/api/viz/surface-plot", json={"parameter": "peak2_amp"}))["data"][0]
    values = numbers(surface["z"])
    assert (surface["cmin"], surface["cmax"]) == (np.nanmin(values), np.nanmax(values))


@pytest.mark.parametrize("route, body", [
    ("heatmap-plot", {}),
    ("heatmap-plot", {"interpolation": "Smooth (Bicubic)"}),
    ("heatmap-plot", {"interpolation": "Smooth (Gaussian)"}),
    ("surface-plot", {"show_contours": True}),
])
def test_parameter_without_any_value_can_be_drawn(client, route, body):
    load(client)
    run_map(client)
    ok(client.post("/api/map/custom-parameter", json={"name": "impossible", "expression": "log(-peak1_amp)"}))
    z = numbers(ok(client.post(f"/api/viz/{route}", json={"parameter": "impossible", **body}))["data"][0]["z"])
    assert not np.isfinite(z).any()


def test_the_whole_range_shows_what_the_crop_leaves_out(client):
    load(client)
    subtract_background(client)
    ok(client.post("/api/fitting/crop?min_shift=1300&max_shift=1450"))

    def spectrum(**body):
        [curve] = ok(client.post("/api/viz/spectrum-plot", json={"show_processed": True, **body}))["data"]
        return numbers(curve["x"]), numbers(curve["y"])

    (kept, height), (shift, whole) = spectrum(), spectrum(whole_range=True)
    assert (shift == SHIFT).all() and kept[0] >= 1300 and kept[-1] <= 1450
    assert (whole[(shift >= 1300) & (shift <= 1450)] == height).all()       # the same background


def test_a_figure_saved_as_a_page_needs_no_internet(client):
    load(client)
    figure = ok(client.post("/api/viz/spectrum-plot", json={}))
    reply = client.post("/api/viz/export-figure", json={"data": figure["data"], "layout": figure["layout"]})
    assert reply.status_code == 200 and "<script" in reply.text
    assert not re.findall(r'<(?:script|link)[^>]*(?:src|href)=', reply.text)
