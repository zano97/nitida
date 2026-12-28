"""
The methods run in the background: what the page learns of them, what becomes of a result
that belongs to other data, and what is drawn of the results.
"""
import ast
import asyncio
import importlib.abc
import importlib.machinery
import io
import json
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, get_args, get_origin

import httpx
import numpy as np
import openpyxl
import pytest
from scipy import stats

import core.multivariate
import main
from api import routes_mva
from core.multivariate import LIBRARIES, embedding, percent
from core.multivariate.feature_builder import FeatureMatrix
from core.multivariate.registry import ModelRegistry
from main import app
from models.schemas import (
    ClusteringRequest, CorrelationRequest, DecompositionRequest, EmbeddingRequest, FeatureMatrixRequest, KnnParams,
    LogisticRegressionParams, SvmParams,
)
from services import mva_report, mva_service, workspaces
from services.session import get_session_manager
from tests.test_multivariate_data import (
    SHIFT, band, build, collection_file, correlate, figure, fit_map, load, load_layout, run, session_of, wait,
)
from tests.test_workspaces import exact, result


class Held:
    """A function that waits in the middle of the work until the test lets it go."""

    def __init__(self, monkeypatch, module, name):
        self.reached, self.go = threading.Event(), threading.Event()
        original = getattr(module, name)

        def waiting(*args, **options):
            self.reached.set()
            assert self.go.wait(20)
            return original(*args, **options)

        monkeypatch.setattr(module, name, waiting)


def start(client, path="pca", **body):
    reply = client.post(f"/api/mva/{path}/run", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()["job_id"]


def finish():
    """Until no method is running any more, whatever its job says."""
    for thread in threading.enumerate():
        if thread.name.startswith("multivariate-"):
            thread.join(20)
            assert not thread.is_alive()


def models(client):
    return session_of(client).get_mva_registry().list()


@pytest.fixture
def matrix(client):
    load_layout(client, "row by row")
    return build(client)["feature_matrix_id"]


# ---------------------------------------------------------------------------
# A job ends, and says how
# ---------------------------------------------------------------------------

def test_a_method_that_cannot_work_says_why(client, matrix):
    job = wait(client, start(client, feature_matrix_id=matrix, n_components=100))
    assert job["status"] == "error" and models(client) == []
    assert job["error"] == "With these features the number of components can be from 1 to 19."


def test_a_failure_nobody_expected_ends_the_waiting_too(client, matrix, monkeypatch):
    def broken(*_args, **_options):
        raise ZeroDivisionError("no way")

    monkeypatch.setattr(routes_mva, "run_pca", broken)
    assert run(client, "pca", "error", feature_matrix_id=matrix) == \
        "The calculation failed (ZeroDivisionError: no way)."


def test_a_stopped_method_delivers_nothing(client, matrix, monkeypatch):
    held = Held(monkeypatch, routes_mva, "run_pca")
    job = start(client, feature_matrix_id=matrix, n_components=2)
    assert held.reached.wait(10)
    assert client.post(f"/api/mva/stop/{job}").json() == {"stopped": True}
    assert client.get(f"/api/mva/status/{job}").json()["status"] == "cancelled"
    held.go.set()
    finish()
    assert client.get(f"/api/mva/status/{job}").json()["status"] == "cancelled" and models(client) == []
    assert client.post(f"/api/mva/stop/{job}").json() == {"stopped": False}
    assert client.post("/api/mva/stop/of-yesterday").json() == {"stopped": False}


def test_a_stopped_method_gives_up_at_the_next_step(client, matrix):
    groups = [{"name": "a", "row_ids": list(range(10))}, {"name": "b", "row_ids": list(range(10, 20))}]
    job = start(client, "plsda", feature_matrix_id=matrix, classes=groups, n_components=1, permutation_test=10_000)
    while not client.get(f"/api/mva/status/{job}").json()["message"].startswith("Permutation "):
        pass
    client.post(f"/api/mva/stop/{job}")
    finish()                                                # ten thousand of them would take minutes
    assert models(client) == []


def test_a_stopped_correlation_gives_up_at_the_next_feature(client, monkeypatch):
    """A rank correlation of a large map takes milliseconds a pair, and there are thousands of them."""
    load_layout(client, "row by row")
    fit_map(client)
    seen, kendall = [], stats.kendalltau

    def slow(a, b):
        seen.append(1)
        if len(seen) == 3:
            client.post(f"/api/mva/stop/{job}")
        return kendall(a, b)

    held = Held(monkeypatch, routes_mva, "correlate_targets")
    monkeypatch.setattr(stats, "kendalltau", slow)
    job = start(client, "correlation", feature_matrix_id=build(client)["feature_matrix_id"], method="kendall",
                targets=[{"name": "height", "value": "peak1_amp"}])
    assert held.reached.wait(10)
    held.go.set()
    finish()
    assert len(seen) == 3 and models(client) == []
    assert client.get(f"/api/mva/status/{job}").json() == {
        "status": "cancelled", "message": "height: Feature 3 of 101", "error": None}


def test_a_method_ends_with_the_workspace_it_works_on(client, matrix):
    session, job = session_of(client), start(client, "plsda", feature_matrix_id=matrix, classes=HALVES, n_components=1,
                                             permutation_test=10_000)
    while not session.mva_jobs[job]["message"].startswith("Permutation "):
        pass
    get_session_manager().delete_session(session.id)
    finish()
    assert session.get_mva_registry().list() == []


def test_a_result_of_data_that_changed_is_not_delivered(client, matrix, monkeypatch):
    held = Held(monkeypatch, routes_mva, "run_pca")
    job = start(client, feature_matrix_id=matrix, n_components=2)
    assert held.reached.wait(10)
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})
    held.go.set()
    ended = wait(client, job)
    assert ended["status"] == "error" and models(client) == []
    assert ended["error"] == "The data changed while the method was running. Run it again."


@pytest.mark.parametrize("path, body, there", [
    ("pca", dict(n_components=2), True),
    ("correlation", dict(targets=[{"name": "height", "value": "peak1_amp"}]), False),
], ids=["of the spectra", "with the map"])
def test_a_map_that_ends_stops_only_the_methods_that_read_it(client, monkeypatch, path, body, there):
    """On a large map it runs for a while, and the spectra can be looked at meanwhile."""
    load_layout(client, "row by row")
    fit_map(client)
    held = Held(monkeypatch, routes_mva, "run_pca" if there else "correlate_targets")
    job = start(client, path, feature_matrix_id=build(client)["feature_matrix_id"], **body)
    assert held.reached.wait(10)
    fit_map(client)
    held.go.set()
    ended = wait(client, job)
    assert (ended["status"], ended["error"]) == (("completed", None) if there else (
        "error", "The data changed while the method was running. Run it again."))
    assert [model["model_id"] for model in models(client)] == [job] * there


def test_another_file_ends_the_waiting_for_the_results_of_the_old_one(client, matrix, monkeypatch):
    held = Held(monkeypatch, routes_mva, "run_pca")
    job = start(client, feature_matrix_id=matrix, n_components=2)
    assert held.reached.wait(10)
    load_layout(client, "from the top")
    held.go.set()
    finish()
    assert client.get(f"/api/mva/status/{job}").status_code == 404 and models(client) == []


def test_data_that_change_while_the_features_are_built(client, monkeypatch):
    load_layout(client, "row by row")
    prepare = mva_service.process_many

    def meanwhile(*args):
        session_of(client).invalidate_mva()                 # what every change of the data does
        return prepare(*args)

    with monkeypatch.context() as patch:
        patch.setattr(mva_service, "process_many", meanwhile)
        assert build(client, status=400)["detail"] == \
            "The data changed while the features were being built. Run the method again."
        assert session_of(client).mva_feature_matrices == {}

    # Another map changes only what is made of the map.
    fit_map(client)
    features = mva_service._features

    def another_map(session, body):
        session.invalidate_mva(of_map=True)
        return features(session, body)

    monkeypatch.setattr(mva_service, "_features", another_map)
    assert build(client)["n_rows"] == 20
    assert build(client, status=400, mode="peak_params", peak_params={"parameters": ["peak1_amp"]})["detail"] == \
        "The data changed while the features were being built. Run the method again."


@pytest.mark.parametrize("path, sentence", [
    ("status/unknown", "This calculation is not running any more. Run the method again."),
    ("model/unknown", "This result is no longer available. Run the method again."),
    ("model/unknown/pixel/0", "This result is no longer available. Run the method again."),
    ("figure/unknown?view=scree", "This result is no longer available. Run the method again."),
])
def test_what_is_gone_after_a_restart_is_told_in_a_sentence(client, path, sentence):
    reply = client.get(f"/api/mva/{path}")
    assert reply.status_code == 404 and reply.json()["detail"] == sentence


METHODS = {
    "pca/run": {}, "decomposition/run": {"method": "nmf"}, "embedding/run": {"method": "umap"},
    "clustering/run": {"algorithm": "kmeans"}, "plsda/run": {"classes": []}, "correlation/run": {},
}


@pytest.mark.parametrize("path", METHODS)
def test_a_method_needs_features_that_are_still_there(client, path):
    reply = client.post(f"/api/mva/{path}", json={"feature_matrix_id": "unknown", **METHODS[path]})
    assert reply.status_code == 404
    assert reply.json()["detail"] == "These features are no longer available. Run the method again."


@pytest.mark.parametrize("path", METHODS)
def test_an_option_that_a_method_does_not_have_is_refused(client, matrix, path):
    for options in ({"n_component": 4}, {"preprocessing": {"scale": "none"}}):
        reply = client.post(f"/api/mva/{path}", json={"feature_matrix_id": matrix, **METHODS[path], **options})
        assert reply.status_code == 422, reply.text


def test_what_does_not_exist_is_told_in_a_sentence(client, matrix):
    model = run(client, "pca", feature_matrix_id=matrix, n_components=2)["model_id"]
    for path, sentence in ((f"figure/{model}?view=vip", "This result has no such figure."),
                           (f"correlation/{model}", "This result has no correlations."),
                           (f"model/{model}/pixel/20", "There is no spectrum with this number."),
                           (f"model/{model}/pixel/-1", "There is no spectrum with this number.")):
        reply = client.get(f"/api/mva/{path}")
        assert reply.status_code == 404 and reply.json()["detail"] == sentence


def test_without_a_file_the_page_is_told_to_load_one(client):
    client.get("/api/mva/capabilities")
    for reply in (client.get("/api/mva/reference-spectrum"), client.post("/api/mva/feature-matrix/build", json={"mode": "bands"})):
        assert reply.status_code == 400 and reply.json()["detail"] == "Load a file first."


# ---------------------------------------------------------------------------
# The rest of the program goes on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("module, name, method, path, body", [
    (mva_service, "process_many", "POST", "feature-matrix/build", {"mode": "full_spectra"}),
    (mva_service, "process_many", "GET", "reference-spectrum", None),
    (routes_mva, "draw", "GET", "figure/{model}?view=scree", None),
], ids=["features", "mean spectrum", "figure"])
def test_a_long_calculation_does_not_stop_the_other_requests(client, monkeypatch, module, name, method, path, body):
    load_layout(client, "row by row")
    fit_map(client)
    if name != "process_many":
        matrix = build(client)["feature_matrix_id"]
        model = run(client, "pca", feature_matrix_id=matrix, n_components=2)["model_id"]
        path = path.format(model=model)
    held, headers = Held(monkeypatch, module, name), {"X-Session-ID": client.session_id}

    async def both():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost",
                                     headers=headers) as http:
            slow = asyncio.create_task(http.request(method, f"/api/mva/{path}", json=body))
            while not held.reached.is_set():
                await asyncio.sleep(0.005)
            quick = await http.get("/api/data/info")        # of the same session
            assert quick.status_code == 200 and not slow.done()
            held.go.set()
            return await slow

    assert asyncio.run(both()).status_code == 200


# ---------------------------------------------------------------------------
# What is drawn
# ---------------------------------------------------------------------------

HALVES = [{"name": "a", "row_ids": list(range(10))}, {"name": "b", "row_ids": list(range(10, 20))}]
RUNS = {
    "pca": ("pca", dict(n_components=3)),
    "nmf": ("decomposition", dict(method="nmf", n_components=2)),
    "vca": ("decomposition", dict(method="vca", n_components=2)),
    "mcr": ("decomposition", dict(method="mcr", n_components=2)),
    "tsne": ("embedding", dict(method="tsne", tsne_perplexity=5, tsne_init="random", n_components=3)),
    "cluster_kmeans": ("clustering", dict(algorithm="kmeans", k=3, k_sweep_enabled=True, k_max=4)),
    "cluster_spectral": ("clustering", dict(algorithm="spectral", k=2)),
    "cluster_hdbscan": ("clustering", dict(algorithm="hdbscan", hdbscan_min_cluster_size=3)),
    "plsda": ("plsda", dict(classes=HALVES, n_components=2, permutation_test=5)),
    "random_forest": ("plsda", dict(classes=HALVES, method="random_forest", random_forest={"n_estimators": 10})),
    "knn": ("plsda", dict(classes=HALVES, method="knn")),
}


def a_map(client):
    load_layout(client, "from the top", replaced={(0.0, 13.0): 50.0 + band(400.0, 30.0, 200.0)})
    fit_map(client)


def a_collection(client):
    rng = np.random.default_rng(0)
    load(client, collection_file([50.0 + band(384, 10, h) + band(440, 12, g) for h, g in rng.uniform(100, 900, (20, 2))]))


@pytest.mark.parametrize("data, options", [
    (a_map, dict(mode="full_spectra")),
    (a_map, dict(mode="bands", bands={"submode": "uniform", "uniform_start": 360, "uniform_stop": 460, "uniform_size": 10})),
    (a_map, dict(mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos", "peak2_fwhm"]})),
    (a_collection, dict(mode="full_spectra")),
], ids=["map, spectra", "map, bands", "map, peaks", "collection"])
def test_every_figure_can_be_drawn(client, data, options):
    data(client)
    summary = build(client, **options)
    on_a_map = data is a_map
    for method, (path, body) in RUNS.items():
        result = run(client, path, feature_matrix_id=summary["feature_matrix_id"], **body)
        assert result["facts"][0]["value"].startswith(f"{summary['n_rows']} spectra, {summary['n_cols']} ")
        assert models(client)[-1]["method"] == method
        assert any("map" in view for view in result["views"]) == (on_a_map and path != "plsda")
        for view in result["views"]:
            text = json.dumps(figure(client, result["model_id"], view), allow_nan=False)
            assert '"bdata"' not in text                    # the Plotly of the page would not read it
            for trace in json.loads(text)["data"]:
                if view in ("abundances", "embedding", "source_scatter") or "scores" in view and "map" not in view:
                    assert all(0 <= pixel < 20 and pixel == int(pixel) for pixel, *_place in trace["customdata"])


def sheets(client, model):
    """Of the workbook of a result: its name, and the rows of every sheet."""
    reply = client.post(f"/api/mva/model/{model}/export")
    assert reply.status_code == 200, reply.text
    book = openpyxl.load_workbook(io.BytesIO(reply.content))
    assert not any(item.data_type in "fe" for sheet in book for row in sheet.iter_rows() for item in row)
    return (reply.headers["content-disposition"].split('"')[1],
            {sheet.title: [list(row) for row in sheet.iter_rows(values_only=True)] for sheet in book})


@pytest.mark.parametrize("data, options", [
    (a_map, dict(mode="full_spectra")),
    (a_map, dict(mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos", "peak2_fwhm"]})),
    (a_collection, dict(mode="bands", bands={"submode": "uniform", "uniform_start": 360, "uniform_stop": 460, "uniform_size": 10})),
], ids=["map, spectra", "map, peaks", "collection, bands"])
def test_every_result_can_be_saved_with_its_numbers(client, data, options):
    data(client)
    summary = build(client, **options)
    curves = {"pca": "Loadings", "nmf": "Pure spectra", "vca": "Pure spectra", "mcr": "Pure spectra", "tsne": None,
              "cluster_kmeans": "Cluster means", "cluster_spectral": "Cluster means", "cluster_hdbscan": "Cluster means", "plsda": "Importance",
              "random_forest": "Importance", "knn": None}
    checks = {"cluster_kmeans": ["Numbers of clusters"], "random_forest": ["Cross-validation", "Training"],
              "knn": ["Cross-validation", "Training"], "plsda": ["Cross-validation", "Training", "RMSECV", "Permutations"]}
    for method, (path, body) in RUNS.items():
        model = run(client, path, feature_matrix_id=summary["feature_matrix_id"], **body)["model_id"]
        artifact = session_of(client).get_mva_registry().get(model)["artifact"]
        name, book = sheets(client, model)
        assert name == f"nitida_{artifact['title'].replace(' ', '_')}.xlsx"
        assert list(book) == ["Spectra", *filter(None, [curves[method]]), *checks.get(method, []), "About"], method
        header, *rows = book["Spectra"]
        place = ["Spectrum", "x (µm)", "y (µm)"] if data is a_map else ["Spectrum"]
        assert header[:len(place)] == place and [row[0] for row in rows] == artifact["pixels"].tolist()
        if data is a_map:
            assert rows[7][1:3] == list(session_of(client).spectra.coords(rows[7][0]))
        found = header[len(place):]
        if method.startswith("cluster"):
            assert found[0] == "Cluster" and [row[len(place)] or -1 for row in rows] == artifact["labels"].tolist()
        if "scores" in artifact:
            assert found[-len(artifact["score_names"]):] == list(artifact["score_names"])
            assert [row[-1] for row in rows] == pytest.approx(artifact["scores"][:, -1].tolist())
        if path == "plsda":
            assert header[len(place)] == "Class" and [row[len(place)] for row in rows] == ["a"] * 10 + ["b"] * 10
        if curves[method]:
            names, *lines = book[curves[method]]
            assert len(lines) == summary["n_cols"] and all(isinstance(value, (int, float)) for value in lines[0][1:])
            assert names[0] == ("Raman shift (cm⁻¹)" if options["mode"] == "full_spectra" else "Feature")
        about = dict(row[:2] for row in book["About"])
        assert about["Method"] == artifact["title"] and about["Data"] == artifact["facts"][0]["value"]


@pytest.mark.parametrize("data, options", [
    (a_map, dict(mode="full_spectra")),
    (a_map, dict(mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos", "peak2_fwhm"]})),
    (a_collection, dict(mode="full_spectra")),
], ids=["map, spectra", "map, peaks", "collection"])
def test_every_result_comes_back_from_its_file_as_it_was(client, tmp_path, data, options):
    """They are saved with the analysis. More about that in test_workspaces.py."""
    data(client)
    summary, session = build(client, **options), session_of(client)
    for method, (path, body) in RUNS.items():
        model = session.get_mva_registry().get(
            run(client, path, feature_matrix_id=summary["feature_matrix_id"], **body)["model_id"])
        workspaces._write_part(tmp_path / method, workspaces._result(model))
        found = workspaces._model(session, workspaces._read_part(tmp_path / method))
        assert found["artifact"]["index"] is model["artifact"]["index"]
        assert exact(result(found)) == exact(result(model)), method


# What the files of format 1 hold, by method, besides what is in every one of them.
EVERY_ONE = "facts feature_axis feature_kind kind left_out made_with names notes pixels title views"
_MIXTURE = "H lof_percent n_components score_names scores share"
_CLUSTERS = "criterion labels means metrics overall_deviation overall_mean score_names scores sizes sweep"
_CLASSES = ("classes colours confusion_cv confusion_train cv_accuracy largest_share permutation_null permutation_p_value "
            "sizes train_accuracy truth ")
FORMAT_1 = {
    "pca": "broken_stick_k cumulative_evr explained_variance_ratio kaiser_k loadings n_components score_names scores",
    "nmf": _MIXTURE, "vca": f"{_MIXTURE} purest_rows", "mcr": _MIXTURE, "tsne": "n_components score_names scores",
    **{method: _CLUSTERS for method in RUNS if method.startswith("cluster")},
    "plsda": _CLASSES + "rmsecv_per_k score_names scores vip_scores",
    "random_forest": _CLASSES + "feature_importance", "knn": _CLASSES + "feature_importance",
    "correlation": "axis features p q r targets used",
}


def test_what_a_result_holds_belongs_to_the_format_of_its_file(client):
    """Later versions read the results of this one. Something changed on purpose? Raise RESULT_FORMAT, and change the
    lists above: without it a figure of an old result ends in an error."""
    a_map(client)
    assert workspaces.RESULT_FORMAT == 1
    options = dict(mode="bands", bands={"submode": "uniform", "uniform_start": 360, "uniform_stop": 460, "uniform_size": 10})
    matrix = build(client, **options)["feature_matrix_id"]
    for method, (path, body) in {**RUNS, "correlation": ("correlation", {})}.items():
        saved = workspaces._result(session_of(client).get_mva_registry().get(
            run(client, path, feature_matrix_id=matrix, **body)["model_id"]))
        assert {*saved["artifact"]} == {*EVERY_ONE.split(), *FORMAT_1[method].split()}, method
        assert set(saved) == {"model_id", "method", "feature_matrix_id", "request", "of_map", "artifact", "format"}
        assert set(saved["request"]) == {"mode", "bands", "peak_params"}


def test_the_workbook_has_the_numbers_behind_the_tests_of_a_method(client, matrix):
    model = run(client, "plsda", feature_matrix_id=matrix, classes=HALVES, n_components=2, permutation_test=3)["model_id"]
    artifact, (_name, book) = session_of(client).get_mva_registry().get(model)["artifact"], sheets(client, model)
    assert book["Cross-validation"] == [["True class", "Taken for a", "Taken for b"],
                                        *([name, *row] for name, row in zip("ab", artifact["confusion_cv"]))]
    assert [row[1:] for row in book["Training"][1:]] == artifact["confusion_train"]
    assert book["RMSECV"][1:] == [[k, pytest.approx(error)] for k, error in enumerate(artifact["rmsecv_per_k"], 1)]
    assert [row[1] for row in book["Permutations"][1:]] == pytest.approx(artifact["permutation_null"])
    for algorithm, criterion in (("kmeans", ["Inertia"]), ("spectral", [])):
        model = run(client, "clustering", feature_matrix_id=matrix, algorithm=algorithm, k_sweep_enabled=True, k_max=4)["model_id"]
        tried = sheets(client, model)[1]["Numbers of clusters"]
        assert tried[0] == ["Clusters", "Silhouette", *criterion] and [row[0] for row in tried[1:]] == [2, 3, 4]


def made_with(client, model):
    """The sheet "About" as {title: {what: value}}."""
    found, rows = {}, None
    for what, value in (row[:2] for row in sheets(client, model)[1]["About"]):
        if what and value is None and what not in (rows or {}) and what[0].isupper() and rows is None:
            rows = found.setdefault(what, {})
        elif what is None:
            rows = None
        else:
            rows[what] = value
    return found


def test_the_workbook_says_how_the_result_was_made(client):
    """Enough to make it again: also what was done to the spectra on the other pages."""
    load_layout(client, "row by row")
    client.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 2}, "cosmic_ray_removal": False,
                                               "excluded_regions": [[375, 395]]})
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})
    summary = build(client, mode="bands", bands={"submode": "custom", "aggregator": "integral",
                                                 "custom": [{"min": 380, "max": 390, "name": "E2g"}, {"min": 430, "max": 450}]})
    pca = run(client, "pca", feature_matrix_id=summary["feature_matrix_id"], n_components=2,
              preprocessing={"row_norm": "vector", "scaling": "autoscale"})["model_id"]
    about = made_with(client, pca)
    assert list(about) == ["Result", "Spectrum preparation", "Settings of PCA", "Features"]
    prepared = about["Spectrum preparation"]
    assert prepared["Cosmic rays removed"] == "no" and prepared["Background subtracted"] == "polynomial"
    assert (prepared["Polynomial degree"], prepared["Regions left out of the background (cm⁻¹)"]) == (2, "375 to 395")
    assert (prepared["Crop min (cm⁻¹)"], prepared["Crop max (cm⁻¹)"]) == (330, 480)
    assert about["Settings of PCA"] == {"Normalisation of every spectrum": "vector norm",
                                        "Scaling of every feature": "autoscale", "Number of components": 2}
    assert about["Features"] == {"Value of a band": "area (integral)", "E2g": "380 to 390 cm⁻¹", "430–450": "430 to 450 cm⁻¹"}
    assert about["Result"]["Normalisation and scaling"] == "vector norm, then autoscale"

    # Clusters of the scores: what the scores were made with is a part of it.
    clusters = run(client, "clustering", source_model_id=pca, algorithm="kmeans", k=3, k_sweep_enabled=True, k_max=4)["model_id"]
    other = made_with(client, clusters)
    assert list(other) == ["Result", "Spectrum preparation", "Settings of PCA", "Settings of k-means", "Features"]
    assert {name: other[name] for name in list(about)[1:]} == {name: about[name] for name in list(about)[1:]}
    assert other["Settings of k-means"] == {"Made from": "the scores of PCA", "Number of clusters": 3,
                                            "Numbers of clusters tried": "2 to 4"}


def test_the_workbook_says_what_peak_parameters_and_classes_were_used(client):
    a_map(client)
    client.post("/api/map/custom-parameter", json={"name": "gap", "expression": "peak2_pos - peak1_pos"})
    client.post("/api/fitting/crop", params={"min_shift": 330, "max_shift": 480})       # after the map
    summary = build(client, mode="peak_params", peak_params={
        "parameters": ["peak1_amp", "gap"], "labels": {"peak1_amp": "Height of E2g"},
        "derived": [{"name": "sum", "expression": "peak1_amp + peak2_amp"}]})
    model = run(client, "plsda", feature_matrix_id=summary["feature_matrix_id"], classes=HALVES, method="random_forest",
                random_forest={"n_estimators": 10}, cv_repeats=2, preprocessing={"scaling": "pareto"})["model_id"]
    about = made_with(client, model)
    assert about["Settings of random forest"] == {
        "Normalisation of every spectrum": "none", "Scaling of every feature": "Pareto", "Trees": 10,
        "Depth of a tree": "no limit", "Spectra per leaf": 1, "Folds of the cross-validation": 5, "Repeats": 2, "Permutations": 0,
        "Before the classifier": "every feature centred, then all of them divided by one number, the standard deviation of the "
                                 "table (both from the spectra it learns from)"}
    assert "Before the classifier" not in made_with(client, run(client, "plsda", feature_matrix_id=summary["feature_matrix_id"],
                                                                classes=HALVES)["model_id"])["Settings of PLS-DA"]
    features = about["Features"]
    assert features.pop("Note").startswith("The background, the crop or the cosmic ray removal changed after the map analysis")
    assert features == {"Height of E2g": "peak1_amp", "gap": "peak2_pos - peak1_pos", "sum": "peak1_amp + peak2_amp"}
    assert about["Spectrum preparation"]["Crop min (cm⁻¹)"] == "full range"             # as the map was made


def test_the_workbook_says_what_was_left_out(client):
    load_layout(client, "row by row", replaced={(-2.0, 13.0): np.full(len(SHIFT), 100.0)})
    matrix = build(client, mode="bands", bands={"submode": "uniform", "uniform_start": 360, "uniform_stop": 405, "uniform_size": 20})
    model = run(client, "decomposition", feature_matrix_id=matrix["feature_matrix_id"], method="nmf", n_components=2,
                preprocessing={"scaling": "autoscale"})["model_id"]
    about = made_with(client, model)
    assert about["Features"] == {
        "Note": "400 to 405 cm⁻¹ is in no band: a last one would be narrower than the others.",
        "Spectra left out: the spectrum is flat": 1, "Value of a band": "mean",
        "360–380": "360 to 380 cm⁻¹", "380–400": "380 to 400 cm⁻¹"}
    assert about["Settings of NMF"] == {
        "Normalisation of every spectrum": "none", "Scaling of every feature": "none", "Number of components": 2,
        "Start": "From the data (NNDSVD)", "Beta loss": "Frobenius", "Most iterations": 500}


def test_the_workbook_says_which_start_nmf_really_had(client):
    load_layout(client, "row by row")
    matrix = build(client)["feature_matrix_id"]
    def start(**options):
        model = run(client, "decomposition", feature_matrix_id=matrix, method="nmf", n_components=2, **options)["model_id"]
        return made_with(client, model)["Settings of NMF"]["Start"]
    assert start() == "From the data (NNDSVD)"
    assert start(nmf_beta_loss="kullback-leibler") == "From the data (NNDSVDa: the mean instead of every zero)"
    assert start(nmf_beta_loss="kullback-leibler", nmf_init="random") == "Random"


def test_two_methods_never_load_their_libraries_at_the_same_time():
    """In two threads the first import of two parts of scikit-learn fails now and then, with an ImportError in both."""
    outside = []
    def look(node, function, locked, file):
        loads = isinstance(node, (ast.Import, ast.ImportFrom)) or getattr(getattr(node, "func", None), "attr", "") == "import_module"
        if loads and function and not locked and ast.unparse(node) != "import umap":
            outside.append(f"{file.name}:{node.lineno}")
        function = function or isinstance(node, (ast.FunctionDef, ast.Lambda))
        locked = locked or isinstance(node, ast.With) and any(getattr(item.context_expr, "id", "") == "LIBRARIES" for item in node.items)
        for child in ast.iter_child_nodes(node):
            look(child, function, locked, file)
    files = [file for file in Path(core.multivariate.__file__).parent.glob("*.py") if not file.name.startswith(".")]
    for file in [*files, Path(main.__file__)]:
        look(ast.parse(file.read_text("utf-8")), False, False, file)
    assert len(files) > 8 and outside == []


def test_umap_loads_nothing_that_another_method_could_be_loading():
    """Because its import holds no lock."""
    script = ("import sys, sklearn.manifold; before = set(sys.modules); import umap; "
              "print(sorted(name for name in set(sys.modules) - before if name.split('.')[0] in ('sklearn', 'scipy', 'joblib', 'lmfit')))")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert done.stdout.strip() == "[]", done.stderr


def test_the_first_import_of_umap_holds_no_other_method_back(monkeypatch):
    begun, compiled = threading.Event(), threading.Event()

    class Compiles(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, *_):
            return importlib.machinery.ModuleSpec(name, self) if name == "umap" else None

        def exec_module(self, module):
            begun.set()
            assert compiled.wait(20)
            module.UMAP = lambda **_: SimpleNamespace(fit_transform=lambda table: table[:, :2])

    monkeypatch.setitem(sys.modules, "umap", None)      # so that the real one is there again afterwards
    del sys.modules["umap"]
    monkeypatch.setattr(sys, "meta_path", [Compiles(), *sys.meta_path])
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(embedding.run_umap, np.random.default_rng(1).normal(size=(20, 5)))
        assert begun.wait(60)
        free = LIBRARIES.acquire(timeout=5)
        compiled.set()
        assert running.result(20)["scores"].shape == (20, 2)
    assert free
    LIBRARIES.release()


def test_the_workbook_calls_the_options_like_the_page():
    page = (Path(__file__).parents[2] / "frontend/src/components/mva/methods.ts").read_text("utf-8")
    choices = {}
    for model in (DecompositionRequest, EmbeddingRequest, ClusteringRequest, SvmParams, LogisticRegressionParams, KnnParams,
                  CorrelationRequest):
        for name, field in model.model_fields.items():
            if get_origin(field.annotation) is Literal:
                choices[name] = get_args(field.annotation)
    for options in (*mva_report.OPTIONS.values(), mva_report.VALIDATION):
        for name, label in options.items():
            assert f'"{label}"' in page, label
            for value in choices.get(name, ()):
                if isinstance(value, str):
                    assert re.search(f'"?{value}"?: "{re.escape(mva_report.said(value))}"', page), (name, value)
    assert all(f'"{text}"' in page for text in mva_report.EMPTY.values())


def test_a_class_is_no_formula_and_a_result_that_is_gone_is_told(client, matrix):
    halves = [dict(group, name=name) for group, name in zip(HALVES, ("=1+1", "+left"))]
    model = run(client, "plsda", feature_matrix_id=matrix, classes=halves, n_components=1)["model_id"]
    _name, book = sheets(client, model)
    assert {row[3] for row in book["Spectra"][1:]} == {"=1+1", "+left"}
    reply = client.post("/api/mva/model/no-such-result/export")
    assert (reply.status_code, reply.json()["detail"]) == (404, "This result is no longer available. Run the method again.")


def test_each_component_has_a_map_with_a_scale_of_its_own(client, matrix):
    model = run(client, "decomposition", feature_matrix_id=matrix, method="nmf", n_components=2)["model_id"]
    chart = figure(client, model, "abundance_map")
    first, second = chart["data"]
    assert "zmin" not in first and first["colorbar"]["x"] < second["colorbar"]["x"]
    assert [note["text"] for note in chart["layout"]["annotations"]] == ["C1", "C2"]
    # The places are the same: written once, they do not lie on the colour bar of the map before.
    assert [chart["layout"][axis]["showticklabels"] for axis in ("yaxis", "yaxis2")] == [True, False]


def test_positions_heights_and_fwhms_are_compared_without_their_units(client):
    a_map(client)
    matrix = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos"]})["feature_matrix_id"]
    result = run(client, "clustering", feature_matrix_id=matrix, algorithm="kmeans", k=2)
    assert result["notes"][0].startswith("The parameters have different units and were not scaled")
    chart = figure(client, result["model_id"], "centroid_spectra")
    assert chart["layout"]["yaxis"]["title"]["text"] == "Difference from the mean of all (standard deviations)"
    assert chart["data"][0]["x"] == ["peak1_amp", "peak1_pos"]
    features = session_of(client).mva_feature_matrices[matrix].X
    for trace, size in zip(chart["data"], (0, 1)):
        difference = (np.array(trace["customdata"]) - features.mean(axis=0)) / features.std(axis=0)
        assert trace["y"] == pytest.approx(list(difference), rel=1e-6)


@pytest.mark.parametrize("scaling", ["none", "autoscale"])
def test_what_can_be_done_about_the_units_is_something_the_method_can_do(client, scaling):
    """A mixture has no use for the scaling, and Autoscale is what the page starts with."""
    a_map(client)
    matrix = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos"]})["feature_matrix_id"]
    options = dict(feature_matrix_id=matrix, preprocessing={"scaling": scaling}, n_components=2)
    mixture = run(client, "decomposition", method="nmf", **options)["notes"]
    assert not any("Autoscale" in note for note in mixture)
    assert mixture[0].endswith("the one with the largest numbers decides. Use parameters with the same unit, for example "
                               "only heights.")
    pca = run(client, "pca", **options)["notes"]
    assert [note.endswith("Choose Autoscale to give all of them the same weight.") for note in pca] == \
        ([True] if scaling == "none" else [])


@pytest.mark.parametrize("chosen, told", [
    ({"parameters": ["peak1_amp", "peak2_amp"]}, False),
    ({"parameters": ["peak1_amp"]}, False),
    ({"parameters": ["peak1_amp", "ratio_p1_p2"]}, True),
    ({"parameters": ["peak1_amp"], "derived": [{"name": "half", "expression": "peak1_amp / 2"}]}, True),
], ids=["heights", "one", "a height and a ratio", "a formula"])
def test_parameters_with_the_same_unit_are_not_told_that_they_differ(client, chosen, told):
    """What a formula gives nobody knows."""
    a_map(client)
    matrix = build(client, mode="peak_params", peak_params=chosen)["feature_matrix_id"]
    notes = run(client, "pca", feature_matrix_id=matrix, preprocessing={"scaling": "none"}, n_components=1)["notes"]
    assert any("different units" in note for note in notes) == told


def test_two_ratios_have_the_same_unit():
    chosen = FeatureMatrixRequest(mode="peak_params", peak_params={"parameters": ["ratio_p1_p2", "ratio_p1_p3"]})
    matrix = FeatureMatrix(np.ones((4, 2)), np.arange(4), "param", ["1/2", "1/3"], np.arange(2), {}, request=chosen)
    assert not routes_mva._have_different_units(matrix)


def test_clusters_can_be_made_of_the_scores_of_another_method(client):
    """The pixels are those of that result, also when other features were built since."""
    a_map(client)
    pca = run(client, "pca", feature_matrix_id=build(client)["feature_matrix_id"], n_components=2)
    other = build(client, mode="bands", bands={"submode": "custom", "custom": [{"min": 380, "max": 390}]})
    assert other["n_cols"] == 1
    clusters = run(client, "clustering", source_model_id=pca["model_id"], algorithm="kmeans", k=2)
    facts = {fact["label"]: fact["value"] for fact in clusters["facts"]}
    assert facts["Made from"] == "the PCA result (PC1, PC2)" and facts["Data"] == "20 spectra, 101 Raman shifts"
    scores = {p: xy for trace in figure(client, pca["model_id"], "scores_scatter")["data"]
              for (p, *_), *xy in zip(trace["customdata"], trace["x"], trace["y"])}
    drawn = {p: xy for trace in figure(client, clusters["model_id"], "source_scatter")["data"]
             for (p, *_), *xy in zip(trace["customdata"], trace["x"], trace["y"])}
    assert drawn == scores


def test_a_mixture_that_uses_only_a_part_of_the_scores_says_so(client):
    rng = np.random.default_rng(0)
    load(client, collection_file(50.0 + rng.normal(0.0, 1.0, (20, 101))))
    pca = run(client, "pca", feature_matrix_id=build(client)["feature_matrix_id"], n_components=4)
    clusters = run(client, "clustering", source_model_id=pca["model_id"], algorithm="gmm", k=2)
    facts = {fact["label"]: fact["value"] for fact in clusters["facts"]}
    assert facts["Worked on"].startswith("the first 2 principal components, ")


def test_correlation_with_the_scores_of_another_method(client):
    load_layout(client, "there and back")
    fit_map(client)
    matrix = build(client)["feature_matrix_id"]
    pca = run(client, "pca", feature_matrix_id=matrix, n_components=1)["model_id"]
    answer = correlate(client, source_model_id=pca, fdr_correction="bh", targets=[
        {"name": "", "value": "peak1_amp"}, {"name": "twice", "value": "2 * peak1_amp"}])
    assert answer["feature_names"] == ["PC1"] and answer["target_names"] == ["peak1_amp", "twice"]
    assert answer["feature_axis"] is None and answer["n"] == [20, 20]
    assert answer["correlation"][0] == pytest.approx([1.0, 1.0], abs=1e-6)
    assert answer["q_values"] is not None and answer["notes"] and answer["views"] == []
    assert answer["facts"] == [{"label": "Data", "value": "20 spectra, 101 Raman shifts"},
                               {"label": "Made from", "value": "the PCA result (PC1)"},
                               {"label": "Method", "value": "Pearson (linear)"}]


def test_the_quantities_without_values_are_left_out_of_a_correlation_and_named(client):
    """A peak that is nowhere on the map: every ratio with it has no value, and "All" chooses them too."""
    a_map(client)
    matrix = build(client)["feature_matrix_id"]
    nowhere = [{"name": f"ratio {number}", "value": f"peak1_amp / (0 * peak2_amp) * {number}"} for number in range(1, 8)]
    found = correlate(client, feature_matrix_id=matrix, targets=[{"name": "height", "value": "peak1_amp"}, *nowhere[:2]])
    assert found["n"][0] > 3 and found["n"][1:] == [0, 0]
    assert {tuple(value is None for value in row) for row in found["correlation"]} == {(False, True, True)}
    said = "Not compared, because fewer than 3 of these pixels have a value: "
    assert said + "ratio 1, ratio 2." in found["notes"]
    for how_many, rest in ((6, ", ratio 6."), (7, " and 2 more.")):
        found = correlate(client, feature_matrix_id=matrix, targets=[{"name": "height", "value": "peak1_amp"}, *nowhere[:how_many]])
        assert said + "ratio 1, ratio 2, ratio 3, ratio 4, ratio 5" + rest in found["notes"]
    assert run(client, "correlation", "error", feature_matrix_id=matrix, targets=nowhere) == \
        "None of the chosen quantities has a value in at least 3 of these pixels."


def test_a_correlation_can_be_saved_with_its_numbers(client):
    a_map(client)                                           # one of its pixels has no result
    client.post("/api/map/custom-parameter", json={"name": "gap", "expression": "peak2_pos - peak1_pos"})
    matrix = build(client)["feature_matrix_id"]
    heights = [{"name": "=E2g height", "value": "peak1_amp"}, {"name": "", "value": "gap"}]
    found = correlate(client, feature_matrix_id=matrix, targets=heights, method="spearman", fdr_correction="bh",
                      preprocessing={"row_norm": "vector", "scaling": "autoscale"})
    name, book = sheets(client, found["model_id"])
    assert name == "nitida_correlation.xlsx" and list(book) == ["Correlation (r)", "p values", "q values", "About"]
    for title, table in (("Correlation (r)", "correlation"), ("p values", "p_values"), ("q values", "q_values")):
        assert book[title][0] == ["Raman shift (cm⁻¹)", "=E2g height", "gap"]
        assert book[title][1:] == [[shift, *(value and pytest.approx(value) for value in row)]
                                   for shift, row in zip(found["feature_axis"], found[table])]
    assert made_with(client, found["model_id"])["Settings of correlation"] == {
        "Normalisation of every spectrum": "vector norm", "Scaling of every feature": "none", "Method": "Spearman (rank)",
        "Correction for many tests": "Benjamini–Hochberg (q values)", "Compared with =E2g height": "peak1_amp",
        "Compared with gap": "peak2_pos - peak1_pos"}

    bands = build(client, mode="bands", bands={"submode": "custom", "custom": [{"min": 380, "max": 390}, {"min": 400, "max": 450}]})
    alone = correlate(client, feature_matrix_id=bands["feature_matrix_id"])
    book = sheets(client, alone["model_id"])[1]
    assert list(book) == ["Correlation (r)", "p values", "About"]
    assert book["Correlation (r)"][1] == ["380–390", pytest.approx(1.0), pytest.approx(alone["correlation"][0][1])]
    assert made_with(client, alone["model_id"])["Settings of correlation"]["Compared with"] == "each other"
    # Of a click on a point there is nothing to say about it, and it has no figure of its own.
    assert client.get(f"/api/mva/model/{alone['model_id']}/pixel/0").json()["values"] == []
    assert client.get(f"/api/mva/figure/{alone['model_id']}?view=scree").status_code == 404


def test_many_results_leave_the_last_one_of_every_method():
    """The page shows the last one of each, however often another method was run since."""
    registry = ModelRegistry(max_entries=4)

    def put(number, method):
        registry.put(number, method=method, feature_matrix_id="f", request={}, of_map=False, artifact={})
        return [model["model_id"] for model in registry.list()]

    assert put("1", "pca") == ["1"] and put("2", "nmf") == ["1", "2"]
    assert put("3", "nmf") == ["1", "2", "3"] and put("4", "nmf") == ["1", "2", "3", "4"]
    assert registry.get("2")["method"] == "nmf"             # a look at it does not change the order
    assert put("5", "nmf") == ["1", "3", "4", "5"] and put("6", "vca") == ["1", "4", "5", "6"]
    assert put("7", "mcr") == ["1", "5", "6", "7"] and put("8", "umap") == ["1", "5", "6", "7", "8"]
    registry.drop(lambda model: model["method"] == "pca")
    assert [model["model_id"] for model in registry.all()] == ["5", "6", "7", "8"]


@pytest.mark.parametrize("path, body, sentence", [
    ("pca/run", dict(preprocessing={"row_norm": "snv"}),
     "Peak parameters have different units, so they cannot be normalised together. Choose no normalisation, "
     "and Autoscale to compare them."),
    ("correlation/run", dict(preprocessing={"row_norm": "max"}),
     "Peak parameters have different units, so they cannot be normalised together. Choose no normalisation, "
     "and Autoscale to compare them."),
    ("decomposition/run", dict(method="mcr", preprocessing={"row_norm": "snv"}),
     "SNV makes a part of every spectrum negative, and MCR-ALS looks for amounts and spectra that are not. "
     "Choose another normalisation."),
])
def test_a_preprocessing_that_does_not_fit_the_method_is_explained(client, path, body, sentence):
    a_map(client)
    matrix = build(client, mode="peak_params", peak_params={"parameters": ["peak1_amp", "peak1_pos"]})["feature_matrix_id"]
    reply = client.post(f"/api/mva/{path}", json={"feature_matrix_id": matrix, **body})
    assert reply.status_code == 400 and reply.json()["detail"] == sentence


def test_a_mixture_says_that_it_did_not_use_the_scaling(client, matrix):
    plain, scaled = (run(client, "decomposition", feature_matrix_id=matrix, method="nmf", n_components=2,
                         preprocessing={"scaling": scaling}) for scaling in ("none", "autoscale"))
    assert scaled["notes"][-1].startswith("The scaling of the features was not used") and scaled["facts"] == plain["facts"]


def test_the_result_says_what_was_done(client, matrix):
    result = run(client, "pca", feature_matrix_id=matrix, n_components=2,
                 preprocessing={"row_norm": "vector", "scaling": "autoscale"})
    facts = {fact["label"]: fact["value"] for fact in result["facts"]}
    assert facts["Data"] == "20 spectra, 101 Raman shifts"
    assert facts["Normalisation and scaling"] == "vector norm, then autoscale"
    assert facts["Explained variance"].endswith("% with 2 components")
    assert facts["Components that explain more than chance"].endswith("(broken-stick rule)")
    assert facts["Components that explain more than one feature"].endswith("(Kaiser rule)")


@pytest.mark.parametrize("share, digits, text", [
    (0.12345, 3, "12.3 %"), (0.9996, 3, "99.9 %"), (0.99996, 4, "99.99 %"), (1.0, 3, "100 %"), (0.0, 3, "0 %"),
    (1 - 2e-16, 4, "100 %"), (-0.0, 3, "0 %"),
])
def test_a_hundred_percent_is_all_of_it(share, digits, text):
    assert percent(share, digits) == text
