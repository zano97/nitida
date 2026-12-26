"""
The numbers the multivariate page works on: which pixel a row belongs to, which
spectrum it was made from, and what a feature is.

Every synthetic spectrum has the place written in its file in it: the height of its first
band is ``height(x, y)``. What is expected comes from these places, never from the index
of the program, so a row that belongs to another pixel cannot go unnoticed.

The other ``test_multivariate_*`` files take the files and the requests from here.
"""
import time

import numpy as np
import pytest

from core import preprocess
from core.preprocess import Preprocessing, process
from services import mva_service
from services.session import session_manager

# ---------------------------------------------------------------------------
# Synthetic files
# ---------------------------------------------------------------------------

SHIFT = np.linspace(300.0, 500.0, 101)              # a point every 2 cm⁻¹
XS, YS = (-4.0, -2.0, 0.0, 2.0, 4.0), (10.0, 13.0, 16.0, 19.0)
PLACES = [(x, y) for y in YS for x in XS]

# The pixels in the order in which a file has them.
LAYOUTS = {
    "row by row": PLACES,
    "column by column": [(x, y) for x in XS for y in YS],
    "from the top": [(x, y) for y in reversed(YS) for x in XS],
    "there and back": [(x, y) for n, y in enumerate(YS) for x in (reversed(XS) if n % 2 else XS)],
    "interleaved": [(x, y) for x in XS for y in YS],
    "with holes": [place for place in PLACES if place not in {(-2.0, 13.0), (2.0, 16.0)}],
}


def height(x, y):
    """The height of the first band at this place: different for every pixel."""
    return 300.0 + 20.0 * x + 7.0 * y


def band(centre, fwhm, amplitude=1.0, shift=SHIFT):
    return amplitude / (1.0 + ((shift - centre) / (0.5 * fwhm)) ** 2)


def spectrum(x, y):
    return 50.0 + band(384.0, 10.0, height(x, y)) + band(440.0, 12.0, 250.0)


def map_file(places, spectra, shift=SHIFT, interleaved=False):
    """x, y, shift, intensity: one pixel after the other, or a point of every pixel in turn."""
    blocks = [[f"{x}\t{y}\t{s!r}\t{v!r}" for s, v in zip(map(float, shift), map(float, values))]
              for (x, y), values in zip(places, spectra)]
    return "\n".join(line for block in (zip(*blocks) if interleaved else blocks) for line in block).encode()


def collection_file(spectra, shift=SHIFT):
    """Spectra without a place: "Frame N" and its points."""
    return "\n".join(line for n, values in enumerate(spectra, 1)
                     for line in (f"Frame {n}", *(f"{s} {v:.6f}" for s, v in zip(shift, values)), "")).encode()


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

def load(client, content):
    reply = client.post("/api/data/upload", files={"file": ("sample.txt", content)}, data={"data_format": "Auto"})
    assert reply.status_code == 200, reply.text


def load_layout(client, name, replaced=None):
    """A map of 5 x 4 pixels. ``replaced``: place -> another spectrum. Returns the places by pixel number."""
    places = LAYOUTS[name]
    spectra = [(replaced or {}).get(place, spectrum(*place)) for place in places]
    load(client, map_file(places, spectra, interleaved=name == "interleaved"))
    return places


def fit_map(client):
    """Two peaks per pixel: ``peak1_amp`` is ``height(x, y)``."""
    reply = client.post("/api/map/analyze", json={
        "num_peaks": 2, "peaks": [{"position": 385.0, "width": 9.0}, {"position": 441.0, "width": 11.0}]})
    assert reply.status_code == 200, reply.text
    while client.get("/api/map/status").json()["status"] == "running":
        time.sleep(0.005)
    assert client.get("/api/map/status").json()["status"] == "completed"


def session_of(client):
    return session_manager.get_session(client.session_id)


def build(client, status=200, **body):
    reply = client.post("/api/mva/feature-matrix/build", json={"mode": "full_spectra", **body})
    assert reply.status_code == status, reply.text
    return reply.json()


def matrix_of(client, summary):
    return session_of(client).mva_feature_matrices[summary["feature_matrix_id"]]


def wait(client, job_id):
    while True:
        status = client.get(f"/api/mva/status/{job_id}").json()
        if status["status"] != "running":
            return status
        time.sleep(0.005)


def run(client, path, status="completed", **body):
    """Starts a method and waits for it. Returns the summary of its result, or why it failed."""
    reply = client.post(f"/api/mva/{path}/run", json=body)
    assert reply.status_code == 200, reply.text
    number = reply.json()["job_id"]
    job = wait(client, number)
    assert job["status"] == status, job["error"]
    if status == "error":
        return job["error"]
    return {"model_id": number, **client.get(f"/api/mva/model/{number}").json()}


def correlate(client, **body):
    """The correlations, with what is said about them."""
    result = run(client, "correlation", **body)
    return {**result, **client.get(f"/api/mva/correlation/{result['model_id']}").json()}


def figure(client, model_id, view):
    reply = client.get(f"/api/mva/figure/{model_id}", params={"view": view})
    assert reply.status_code == 200, reply.text
    return reply.json()


def on_map(chart):
    """{place: value} of a heatmap, with None for a cell without a value."""
    heatmap = chart["data"][0]
    return {(x, y): heatmap["z"][row][column]
            for row, y in enumerate(heatmap["y"]) for column, x in enumerate(heatmap["x"])}


def linear(a, b):
    """How well one is a straight line of the other (either direction)."""
    return abs(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
# A row is a pixel
# ---------------------------------------------------------------------------

@pytest.fixture(params=LAYOUTS)
def fitted(request, client):
    """A fitted map in every order a file can have. Returns the places by pixel number."""
    places = load_layout(client, request.param)
    fit_map(client)
    return places


def test_a_value_of_the_map_is_given_by_pixel_number(client, fitted):
    values = client.get("/api/mva/values", params={"parameter": "peak1_amp"}).json()["values"]
    assert values == pytest.approx([height(*place) for place in fitted], rel=1e-3)


def test_a_map_parameter_is_correlated_with_the_spectra_of_the_same_pixels(client, fitted):
    found = correlate(client, feature_matrix_id=build(client)["feature_matrix_id"],
                      targets=[{"name": "height", "value": "peak1_amp"}])
    assert found["correlation"][int(np.argmin(abs(SHIFT - 384.0)))][0] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("features", ["full_spectra", "bands", "peak_params"])
def test_clusters_are_drawn_where_their_pixels_are(client, fitted, features):
    matrix = build(client, mode=features, bands={"submode": "custom", "custom": [{"min": 380, "max": 390}]},
                   peak_params={"parameters": ["peak1_amp"]})
    assert matrix["n_rows"] == len(fitted) and matrix["has_xy"]
    result = run(client, "clustering", feature_matrix_id=matrix["feature_matrix_id"], algorithm="kmeans", k=2)
    labels = on_map(figure(client, result["model_id"], "spatial_map"))
    groups = [[height(*place) for place in fitted if labels[place] == label] for label in (1, 2)]
    low, high = sorted(groups, key=min)
    assert len(low) + len(high) == len(fitted) and max(low) < min(high)
    assert all(labels[place] is None for place in labels if place not in fitted)


def test_scores_are_drawn_where_their_pixels_are(client, fitted):
    result = run(client, "pca", feature_matrix_id=build(client)["feature_matrix_id"], n_components=2)
    drawn = on_map(figure(client, result["model_id"], "spatial_score_map"))
    assert linear([drawn[place] for place in fitted], [height(*place) for place in fitted]) > 0.999999


def test_the_inspector_shows_the_spectrum_of_the_pixel(client, fitted):
    result = run(client, "pca", feature_matrix_id=build(client)["feature_matrix_id"], n_components=1)
    points = figure(client, result["model_id"], "scores_scatter")["data"][0]
    positions = client.get("/api/mva/positions").json()
    for row, (pixel, *_place) in enumerate(points["customdata"]):
        answer = client.get(f"/api/mva/model/{result['model_id']}/pixel/{int(pixel)}").json()
        place = positions["x"][int(pixel)], positions["y"][int(pixel)]
        assert place == fitted[int(pixel)]
        assert answer["shifts"] == pytest.approx(list(SHIFT))
        assert answer["intensities"] == pytest.approx(list(spectrum(*place)))
        assert points["x"][row] == pixel                    # a single number is drawn along the spectra
        assert answer["values"] == [{"name": "PC1", "value": pytest.approx(points["y"][row], rel=1e-6)}]


def test_classes_made_of_pixel_numbers_get_the_spectra_of_these_pixels(client, fitted):
    values = client.get("/api/mva/values", params={"parameter": "peak1_amp"}).json()["values"]
    middle = float(np.median(values))
    result = run(client, "plsda", feature_matrix_id=build(client)["feature_matrix_id"], n_components=1, cv_folds=3,
                 classes=[{"name": "low", "row_ids": [p for p, v in enumerate(values) if v < middle]},
                          {"name": "high", "row_ids": [p for p, v in enumerate(values) if v >= middle]}])
    for trace in figure(client, result["model_id"], "scores")["data"]:
        heights = [height(*fitted[int(pixel)]) for pixel, *_place in trace["customdata"]]
        assert heights and all((h >= middle * 0.999) == (trace["name"] == "high") for h in heights)


def test_a_pixel_without_a_result_moves_nobody(client):
    """The flat spectrum is in the middle: with it gone, every later row has another number."""
    places = load_layout(client, "from the top", replaced={(-2.0, 16.0): np.full(len(SHIFT), 100.0)})
    gone = places.index((-2.0, 16.0))
    fit_map(client)
    summary = build(client)
    assert (summary["n_rows"], summary["n_left_out"]) == (19, 1)
    assert summary["left_out"] == [{"reason": "the spectrum is flat", "count": 1}]
    assert client.get("/api/mva/values", params={"parameter": "peak1_amp"}).json()["values"][gone] is None

    matrix = summary["feature_matrix_id"]
    r = correlate(client, feature_matrix_id=matrix, targets=[{"name": "height", "value": "peak1_amp"}])
    assert r["correlation"][int(np.argmin(abs(SHIFT - 384.0)))][0] == pytest.approx(1.0, abs=1e-6)

    result = run(client, "pca", feature_matrix_id=matrix, n_components=2)
    drawn = on_map(figure(client, result["model_id"], "spatial_score_map"))
    assert drawn.pop((-2.0, 16.0)) is None
    assert linear([drawn[place] for place in drawn], [height(*place) for place in drawn]) > 0.999999
    answer = client.get(f"/api/mva/model/{result['model_id']}/pixel/{gone}").json()
    assert answer["left_out"] == "the spectrum is flat" and answer["values"] == []


def test_a_collection_has_numbers_and_no_places(client):
    """Seven spectra in one file: no map of anything, and a number is the place in the file."""
    heights = [100.0, 700.0, 200.0, 650.0, 150.0, 720.0, 180.0]
    load(client, collection_file([50.0 + band(384.0, 10.0, h) for h in heights]))
    summary = build(client)
    assert (summary["n_rows"], summary["has_xy"]) == (7, False)
    assert client.get("/api/mva/positions").json() == {"x": None, "y": None}
    clusters = run(client, "clustering", feature_matrix_id=summary["feature_matrix_id"], algorithm="kmeans", k=2)
    assert "spatial_map" not in clusters["views"]
    points = figure(client, clusters["model_id"], "source_scatter")
    members = {trace["name"]: {int(pixel) for pixel, *_ in trace["customdata"]} for trace in points["data"]}
    assert sorted(members.values(), key=min) == [{0, 2, 4, 6}, {1, 3, 5}]
    assert "spectrum #" in points["data"][0]["hovertemplate"].lower()
    for pixel, h in enumerate(heights):
        answer = client.get(f"/api/mva/model/{clusters['model_id']}/pixel/{pixel}").json()
        assert max(answer["intensities"]) == pytest.approx(50.0 + h, rel=1e-3)


# ---------------------------------------------------------------------------
# The spectra are those of the Fit page
# ---------------------------------------------------------------------------

BACKGROUND = {"params": {"method": "polynomial", "degree": 2}, "excluded_regions": [[370, 400], [425, 455]],
              "cosmic_ray_removal": True}


def test_the_spectra_are_the_ones_that_are_fitted(client):
    """Cosmic rays, background and crop: the same numbers as ``core.preprocess.process``."""
    slope = 0.004 * (SHIFT - 250.0) ** 2
    spectra = {place: spectrum(*place) + slope for place in PLACES}
    spectra[PLACES[7]][33] += 5000.0                       # a cosmic ray
    load(client, map_file(PLACES, list(spectra.values())))
    client.post("/api/background/apply", json=BACKGROUND)
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})
    matrix = matrix_of(client, build(client))
    prep = Preprocessing(True, {"method": "polynomial", "degree": 2}, ((370.0, 400.0), (425.0, 455.0)), (330.0, 480.0))
    for row, place in enumerate(PLACES):
        shift, expected, _ = process(SHIFT, spectra[place], prep)
        np.testing.assert_allclose(matrix.feature_axis, shift)
        np.testing.assert_allclose(matrix.X[row], expected, rtol=1e-9, atol=1e-9)
    mean = client.get("/api/mva/reference-spectrum").json()
    assert mean["shifts"] == pytest.approx(list(matrix.feature_axis))
    assert mean["intensities"] == pytest.approx(list(matrix.X.mean(axis=0)))


def test_a_spectrum_whose_background_fails_is_left_out_with_the_reason(client, monkeypatch):
    load_layout(client, "column by column")
    client.post("/api/background/apply", json=BACKGROUND)
    broken = LAYOUTS["column by column"][5]
    subtract = preprocess.subtract_background

    def sometimes(shift, intensity, **options):
        if intensity.max() == pytest.approx(spectrum(*broken).max()):
            raise ValueError("no way")
        return subtract(shift, intensity, **options)

    monkeypatch.setattr(preprocess, "subtract_background", sometimes)
    summary = build(client)
    assert (summary["n_rows"], summary["n_left_out"]) == (19, 1)
    assert summary["left_out"] == [{"reason": "background subtraction failed: no way", "count": 1}]
    assert 5 not in matrix_of(client, summary).pixels


def test_spectra_with_other_points_are_brought_to_common_ones_and_the_user_is_told(client):
    """Half of the spectra were measured on another axis, which ends earlier."""
    other = np.linspace(290.0, 480.0, 143)
    curves = [(lambda shift, h=h: 50.0 + band(384.0, 10.0, h, shift)) for h in (100, 200, 300, 400, 500, 600)]
    parts = [collection_file([curve(SHIFT if n % 3 else other)], SHIFT if n % 3 else other)
             for n, curve in enumerate(curves)]
    load(client, b"\n".join(part.replace(b"Frame 1", f"Frame {n}".encode()) for n, part in enumerate(parts, 1)))
    summary = build(client)
    matrix = matrix_of(client, summary)
    assert summary["n_rows"] == 6 and summary["n_left_out"] == 0
    np.testing.assert_allclose(matrix.feature_axis, SHIFT[SHIFT <= 480.0])      # the axis most of them have
    for row, curve in enumerate(curves):
        np.testing.assert_allclose(matrix.X[row], curve(matrix.feature_axis), rtol=0.02)
    assert summary["notes"] == ["The spectra have 2 different Raman-shift axes. "
                                "They were interpolated on 91 common points from 300 to 480 cm⁻¹."]


def test_spectra_without_a_common_range_are_refused(client):
    low, high = np.linspace(100, 300, 60), np.linspace(900, 1200, 60)
    parts = [collection_file([50 + band(200 if n % 2 else 1000, 10, 100 + n, axis)], axis)
             for n, axis in enumerate([low, high, low, high])]
    load(client, b"\n".join(part.replace(b"Frame 1", f"Frame {n}".encode()) for n, part in enumerate(parts, 1)))
    assert build(client, status=400)["detail"] == "The spectra have no range of Raman shift in common."


def test_the_spectra_are_prepared_once(client, monkeypatch):
    """Preparing them takes seconds on a large map: it survives another choice of features and a new fit."""
    load_layout(client, "row by row")
    prepared = []
    monkeypatch.setattr(mva_service, "process_many",
                        lambda *args, original=mva_service.process_many: prepared.append(1) or original(*args))
    build(client)
    build(client, mode="bands", bands={"submode": "uniform", "uniform_start": 310, "uniform_stop": 400, "uniform_size": 10})
    client.get("/api/mva/reference-spectrum")
    fit_map(client)
    build(client)
    assert len(prepared) == 1
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})
    assert build(client)["n_cols"] == 76
    assert len(prepared) == 2


# ---------------------------------------------------------------------------
# Bands
# ---------------------------------------------------------------------------

def bands(client, status=200, **options):
    summary = build(client, status, mode="bands", bands=options)
    return summary if status != 200 else matrix_of(client, summary)


@pytest.mark.parametrize("aggregator, expected", [
    ("mean", lambda values: values.mean(axis=1)), ("median", lambda values: np.median(values, axis=1)),
    ("sum", lambda values: values.sum(axis=1)), ("max", lambda values: values.max(axis=1)),
])
def test_a_band_is_made_of_the_points_inside_it(client, aggregator, expected):
    load_layout(client, "there and back")
    matrix = bands(client, submode="custom", aggregator=aggregator,
                   custom=[{"min": 435, "max": 445, "name": "second"}, {"min": 390, "max": 378}])
    spectra = np.array([spectrum(*place) for place in LAYOUTS["there and back"]])
    # In the order of the axis, whatever the order in which they were drawn.
    assert matrix.names == ["378–390", "second"] and list(matrix.feature_axis) == [384.0, 440.0]
    for column, (low, high) in enumerate([(378, 390), (435, 445)]):
        inside = (SHIFT >= low) & (SHIFT <= high)
        np.testing.assert_allclose(matrix.X[:, column], expected(spectra[:, inside]))


def test_equal_bands_share_no_point_and_do_not_pass_the_end(client):
    load_layout(client, "row by row")
    matrix = bands(client, submode="uniform", aggregator="sum", uniform_start=300, uniform_stop=345, uniform_size=10)
    assert matrix.names == ["300–310", "310–320", "320–330", "330–340"]         # 340 to 345 is not a whole band
    assert matrix.notes == ["340 to 345 cm⁻¹ is in no band: a last one would be narrower than the others."]

    inside = SHIFT < 340.0
    spectra = np.array([spectrum(*place) for place in PLACES])
    np.testing.assert_allclose(matrix.X.sum(axis=1), spectra[:, inside].sum(axis=1))
    to_the_end = bands(client, submode="uniform", aggregator="sum", uniform_start=480, uniform_stop=500, uniform_size=10)
    np.testing.assert_allclose(to_the_end.X.sum(axis=1), spectra[:, SHIFT >= 480.0].sum(axis=1))
    assert to_the_end.notes == []
    everywhere = bands(client, submode="uniform", aggregator="sum", uniform_size=50)
    assert everywhere.names == ["300–350", "350–400", "400–450", "450–500"] and everywhere.notes == []
    np.testing.assert_allclose(everywhere.X.sum(axis=1), spectra.sum(axis=1))


def test_the_part_that_is_in_no_band_does_not_begin_at_minus_zero(client):
    shift = np.linspace(-60.02, 139.98, 101)            # both sides of the laser
    load(client, collection_file([band(0.0, 10.0, 100.0 + n, shift) for n in range(3)], shift))
    matrix = bands(client, submode="uniform", aggregator="sum", uniform_size=30, uniform_stop=20)
    assert matrix.notes == ["0 to 20 cm⁻¹ is in no band: a last one would be narrower than the others."]


def test_the_area_of_a_band_is_the_area_between_its_limits(client):
    """Whatever points it has: two halves are as large as the whole."""
    load_layout(client, "row by row")
    whole, = bands(client, submode="custom", aggregator="integral", custom=[{"min": 361, "max": 407}]).X.T
    left, right = bands(client, submode="custom", aggregator="integral",
                        custom=[{"min": 361, "max": 383.7}, {"min": 383.7, "max": 407}]).X.T
    np.testing.assert_allclose(left + right, whole, rtol=1e-12)
    second = 250.0 * 6.0 * (np.arctan((407 - 440) / 6.0) - np.arctan((361 - 440) / 6.0))
    exact = [50.0 * 46 + second + height(*place) * 5.0 * 2 * np.arctan(23 / 5.0) for place in PLACES]
    np.testing.assert_allclose(whole, exact, rtol=1e-3)


def test_a_keypoint_is_the_band_around_it(client):
    load_layout(client, "row by row")
    matrix = bands(client, submode="keypoints", aggregator="max", keypoints=[{"shift": 384, "tolerance": 5}])
    assert list(matrix.feature_axis) == [384.0]
    np.testing.assert_allclose(matrix.X[:, 0], [spectrum(*place).max() for place in PLACES])


@pytest.mark.parametrize("options, sentence", [
    (dict(submode="custom", custom=[{"min": 900, "max": 910}]),
     "The band 900–910 cm⁻¹ has no data points: the spectra go from 300 to 500 cm⁻¹ with a point every 2 cm⁻¹."),
    (dict(submode="uniform", uniform_start=300, uniform_stop=310, uniform_size=1),
     "The band 301–302 cm⁻¹ has no data points: the spectra go from 300 to 500 cm⁻¹ with a point every 2 cm⁻¹."),
    (dict(submode="custom", custom=[]), "Add at least one band."),
    (dict(submode="keypoints", keypoints=[]), "Add at least one keypoint."),
    (dict(submode="uniform", uniform_start=300), "Enter the size of a band."),
    (dict(submode="uniform", uniform_start=400, uniform_stop=300, uniform_size=5),
     "The bands must stop after they start, and their size must fit in between."),
    (dict(submode="uniform", uniform_start=300, uniform_stop=310, uniform_size=20),
     "The bands must stop after they start, and their size must fit in between."),
])
def test_bands_that_cannot_be_made_are_explained(client, options, sentence):
    load_layout(client, "row by row")
    assert bands(client, status=400, **options)["detail"] == sentence


# ---------------------------------------------------------------------------
# Peak parameters
# ---------------------------------------------------------------------------

def test_derived_features_speak_the_language_of_the_map_page(client):
    places = load_layout(client, "from the top")
    fit_map(client)
    summary = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp"], "derived": [
        {"name": "relative", "expression": "peak1_amp / max(peak1_amp)"},
        {"name": "distance", "expression": "peak2_pos − peak1_pos"},        # a parameter that was not selected
        {"name": "tall", "expression": "where(peak1_amp > 400, peak1_amp ^ 2, nan)"},
    ]})
    tall = [place for place in places if height(*place) > 400]
    assert summary["n_rows"] == len(tall) and summary["n_left_out"] == 20 - len(tall)
    assert summary["left_out"] == [{"reason": "no value for tall", "count": 20 - len(tall)}]
    matrix = matrix_of(client, summary)
    assert [places[pixel] for pixel in matrix.pixels] == tall
    assert matrix.names == ["peak1_amp", "relative", "distance", "tall"]
    heights = np.array([height(*place) for place in tall])
    highest = max(height(*place) for place in places)
    np.testing.assert_allclose(matrix.X, np.column_stack(
        [heights, heights / highest, np.full(len(tall), 56.0), heights ** 2]), rtol=2e-3)


def test_the_peaks_are_called_as_on_the_other_pages(client):
    load_layout(client, "row by row")
    fit_map(client)
    summary = build(client, mode="peak_params", peak_params={
        "parameters": ["peak1_amp", "peak2_amp"], "labels": {"peak1_amp": "E2g · height"}})
    assert matrix_of(client, summary).names == ["E2g · height", "peak2_amp"]


def test_parameters_of_a_map_that_is_out_of_date_are_announced(client):
    """The map stays when the crop changes, and its heights are those of the spectra before."""
    note = ("The background, the crop or the cosmic ray removal changed after the map analysis: its parameters are "
            "those of the spectra before. Run it again to renew them.")
    load_layout(client, "row by row")
    fit_map(client)

    def notes():
        """Of peak parameters, of two bands, of their correlation with the map, and with each other."""
        peaks = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp"]})["notes"]
        two = build(client, mode="bands", bands={"submode": "custom", "custom": [{"min": 380, "max": 390},
                                                                                {"min": 400, "max": 450}]})
        compared = [correlate(client, feature_matrix_id=two["feature_matrix_id"], targets=targets)["notes"]
                    for targets in ([{"name": "", "value": "peak1_amp"}], [])]
        return [note in found for found in (peaks, two["notes"], *compared)]

    assert notes() == [False] * 4
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})
    assert notes() == [True, False, True, False]
    fit_map(client)
    assert notes() == [False] * 4


def test_a_pixel_whose_fit_failed_is_left_out_with_the_reason_of_the_map(client):
    load_layout(client, "row by row", replaced={(0.0, 13.0): np.full(len(SHIFT), 100.0)})
    fit_map(client)
    summary = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos"]})
    assert summary["left_out"] == [{"reason": "the spectrum is flat", "count": 1}]
    assert PLACES.index((0.0, 13.0)) not in matrix_of(client, summary).pixels


@pytest.mark.parametrize("options, sentence", [
    ({"parameters": []}, "Select at least one peak parameter."),
    ({"parameters": ["peak1_amp"], "derived": [{"name": "peak1_amp", "expression": "peak1_pos"}]},
     "Two features are called 'peak1_amp'. Give them different names."),
])
def test_peak_parameters_that_cannot_be_used_are_explained(client, options, sentence):
    load_layout(client, "row by row")
    fit_map(client)
    assert build(client, status=400, mode="peak_params", peak_params=options)["detail"] == sentence


def test_an_error_in_an_expression_is_the_one_of_the_map_page(client):
    load_layout(client, "row by row")
    fit_map(client)
    wrong = client.post("/api/map/custom-parameter", json={"name": "a", "expression": "peak9_amp * 2"})
    summary = build(client, status=400, mode="peak_params",
                    peak_params={"parameters": ["peak1_amp"], "derived": [{"name": "a", "expression": "peak9_amp * 2"}]})
    assert wrong.status_code == 400 and summary["detail"] == wrong.json()["detail"]


def test_peak_parameters_need_a_map(client):
    load_layout(client, "row by row")
    assert build(client, status=400, mode="peak_params", peak_params={"parameters": ["peak1_amp"]})["detail"] == \
        "There are no peak parameters yet. Run the map analysis first."


# ---------------------------------------------------------------------------
# Nothing stays of data that changed
# ---------------------------------------------------------------------------

def results_of(client):
    """Two of the methods with every kind of features: {what they were made of: the numbers of their results}."""
    peaks = {"mode": "peak_params", "peak_params": {"parameters": ["peak1_amp", "peak1_pos"]}}
    made = {}
    for name, features in (("spectra", {}), ("map", peaks)):
        matrix = build(client, **features)["feature_matrix_id"]
        pca = run(client, "pca", feature_matrix_id=matrix, n_components=2)["model_id"]
        made[name] = [pca, run(client, "clustering", source_model_id=pca, algorithm="kmeans", k=2)["model_id"]]
    bands = build(client, mode="bands", bands={"submode": "uniform", "uniform_size": 20})["feature_matrix_id"]
    made["spectra"].append(correlate(client, feature_matrix_id=bands)["model_id"])
    made["map"].append(correlate(client, feature_matrix_id=bands, targets=[{"name": "", "value": "peak1_amp"}])["model_id"])
    return made


def is_there(client, model_id):
    reply = client.get(f"/api/mva/model/{model_id}")
    if reply.status_code == 404:
        assert reply.json()["detail"] == "This result is no longer available. Run the method again."
    return reply.status_code == 200


@pytest.mark.parametrize("change", [
    lambda client: client.post("/api/background/apply", json=BACKGROUND),
    lambda client: client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480}),
    lambda client: load_layout(client, "from the top"),
], ids=["background", "crop", "another file"])
def test_other_spectra_remove_features_and_results(client, change):
    load_layout(client, "row by row")
    fit_map(client)
    made = results_of(client)
    change(client)
    session = session_of(client)
    assert session.mva_feature_matrices == {} and session.get_mva_registry().list() == []
    assert not any(is_there(client, number) for number in made["spectra"] + made["map"])
    assert client.get("/api/data/info").json()["mva_results"] == []


def remove_own_parameter(client):
    client.post("/api/map/custom-parameter", json={"name": "mine", "expression": "peak1_pos"})
    assert client.delete("/api/map/custom-parameter", params={"name": "mine"}).status_code == 200


@pytest.mark.parametrize("change", [
    fit_map,
    lambda client: client.post("/api/map/refit-point", json={
        "x": 0, "y": 13, "num_peaks": 2, "peaks": [{"position": 380.0, "width": 5.0}, {"position": 441.0, "width": 11.0}]}),
    remove_own_parameter,
], ids=["map", "one pixel", "a parameter"])
def test_another_map_leaves_what_was_made_of_the_spectra(client, change):
    """Nothing of it comes from the map. The page learns what is left from the info of the data."""
    load_layout(client, "row by row")
    fit_map(client)
    made = results_of(client)
    before = client.get("/api/data/info").json()
    assert set(before["mva_results"]) == {*made["spectra"], *made["map"]}
    change(client)
    after = client.get("/api/data/info").json()
    assert after["mva_version"] > before["mva_version"] and after["mva_results"] == made["spectra"]
    assert [is_there(client, number) for number in made["spectra"]] == [True] * 3
    assert not any(is_there(client, number) for number in made["map"])
    assert {matrix.feature_kind for matrix in session_of(client).mva_feature_matrices.values()} == {"shift", "band"}
    # With what is left the work goes on.
    assert run(client, "clustering", source_model_id=made["spectra"][0], algorithm="kmeans", k=3)["facts"]


def test_the_same_features_are_not_built_twice(client):
    """A second click on "Build" must not make the results look outdated."""
    load_layout(client, "row by row")
    first = build(client)
    assert build(client) == first
    other = build(client, mode="bands", bands={"submode": "custom", "custom": [{"min": 380, "max": 390}]})
    assert other["feature_matrix_id"] != first["feature_matrix_id"]


def test_only_features_that_are_still_used_stay_in_memory(client):
    load_layout(client, "row by row")
    used = build(client)["feature_matrix_id"]
    run(client, "pca", feature_matrix_id=used, n_components=2)
    limits = [(380, 390), (381, 391), (382, 392)]
    last = [build(client, mode="bands", bands={"submode": "custom", "custom": [{"min": a, "max": b}]})
            for a, b in limits][-1]["feature_matrix_id"]
    assert set(session_of(client).mva_feature_matrices) == {used, last}


def test_what_was_made_with_the_old_definition_of_a_parameter_is_dropped(client):
    load_layout(client, "row by row")
    fit_map(client)
    client.post("/api/map/custom-parameter", json={"name": "ratio", "expression": "peak1_amp / peak2_amp"})
    matrix = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "ratio"]})
    client.post("/api/map/custom-parameter", json={"name": "other", "expression": "peak1_pos"})
    client.post("/api/map/custom-parameter", json={"name": "ratio", "expression": "peak1_amp / peak2_amp"})
    run(client, "pca", feature_matrix_id=matrix["feature_matrix_id"], n_components=2)       # nothing changed here
    version = client.get("/api/data/info").json()["mva_version"]
    client.post("/api/map/custom-parameter", json={"name": "ratio", "expression": "peak2_amp / peak1_amp"})
    reply = client.post("/api/mva/pca/run", json={"feature_matrix_id": matrix["feature_matrix_id"], "n_components": 2})
    assert reply.status_code == 404 and reply.json()["detail"].endswith("Run the method again.")
    assert client.get("/api/data/info").json()["mva_version"] == version + 1      # the page drops its results
    assert session_of(client).get_mva_registry().list() == []
