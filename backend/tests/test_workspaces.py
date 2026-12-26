"""
Workspaces: an analysis comes back from the disk exactly as it was, whatever happened to the
program, and several analyses go on at the same time.

A "restart" is a new SessionManager on the same folder: whatever comes back after it can only
come from the disk.
"""
import asyncio
import builtins
import errno
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from ai import literature, peak_lookup
from api import routes_mva, routes_workspaces
from core.multivariate.decomposition import run_pca
from main import app
from services import map_service, workspaces
from services import session as sessions
from services.session import SessionData

SHIFT = np.round(np.linspace(300.0, 500.0, 130), 3)
UNKNOWN = "6c0f4a52-0d5c-4e0b-9d3e-0f4d1c2b3a49"


# ---------------------------------------------------------------------------
# Synthetic files
# ---------------------------------------------------------------------------

def band(amplitude, centre, fwhm):
    return amplitude / (1.0 + ((SHIFT - centre) / (0.5 * fwhm)) ** 2)


def spectrum(n):
    """Two bands on a curved background, with a cosmic ray."""
    noise = np.random.default_rng(n).normal(0.0, 4.0, len(SHIFT))
    values = 200.0 + 0.002 * (SHIFT - 420.0) ** 2 + band(400.0 + 5 * n, 383.0, 5.0) + band(700.0 - 5 * n, 407.0, 6.0)
    values = np.round(values + noise, 2)
    values[90 + n] += 5000.0
    return values


def frames(headers, spectra):
    """The export of the instrument: Windows line ends, a header before every spectrum."""
    lines = []
    for header, values in zip(headers, spectra):
        lines += [header, *(f"{shift};{value}" for shift, value in zip(SHIFT, values)), ""]
    return "\r\n".join(lines).encode()


STEPS = ["-5", "-2.5", "-2.6E-15", "2.5", "5"]      # the instrument prints the middle like this


def map_file(replaced=None):
    """5 x 3 pixels, 2.5 µm apart. ``replaced``: pixel number -> other values."""
    spectra = [spectrum(n) for n in range(15)]
    for pixel, values in (replaced or {}).items():
        spectra[pixel] = values(spectra[pixel])
    return frames([f"Frame {n + 1} (Position: {STEPS[n % 5]};{STEPS[1 + n // 5]};0)" for n in range(15)], spectra)


SINGLE = frames(["Frame 1 (Position: 0;0;0)"], [spectrum(0)])
COLLECTION = frames(["Frame 1", "Frame 2", "Frame 3"], [spectrum(n) for n in range(3)])
WITH_NAMES = "\n".join("\t".join(map(str, row)) for row in [
    ["Raman shift", "1L", "2L", "bulk"], *np.column_stack([SHIFT, *map(spectrum, range(3))]).tolist()]).encode()


# ---------------------------------------------------------------------------
# The program and its window
# ---------------------------------------------------------------------------

@pytest.fixture()
def root(tmp_path, monkeypatch):
    """The folder of the workspaces, for a program that was just started."""
    monkeypatch.setenv("NITIDA_DATA_DIR", str(tmp_path / "nitida"))
    monkeypatch.delattr(builtins, sessions._SINGLETON_KEY)
    return tmp_path / "nitida" / "workspaces"


def manager():
    return sessions.get_session_manager()


def settle():
    """Until everything that was done is on the disk."""
    while any(session._users for session in manager().with_dataset()):
        time.sleep(0.002)
    assert manager().store.flush(30)


def end():
    """The program is gone, with everything that was only in its memory."""
    vars(builtins).pop(sessions._SINGLETON_KEY, None)


def restart():
    settle()
    end()
    manager()


class Window:
    """The interface: every request says which workspace is on screen."""

    def __init__(self, workspace_id=None):
        self.http = TestClient(app)
        self.id = workspace_id
        if workspace_id is None:
            self.id = self.post("/api/workspaces").json()["id"]

    def request(self, method, url, status=200, **options):
        headers = {"X-Session-ID": self.id} if self.id else {}
        reply = self.http.request(method, url, headers=headers, **options)
        assert status is None or reply.status_code == status, reply.text
        return reply

    def get(self, url, **options):
        return self.request("GET", url, **options)

    def post(self, url, body=None, **options):
        return self.request("POST", url, json=body, **options)

    def load(self, content, name="sample 1.csv"):
        self.request("POST", "/api/data/upload", files={"file": (name, content)}, data={"data_format": "Auto"})
        return self

    @property
    def session(self):
        return manager().get_session(self.id)

    def entry(self, workspace_id=None):
        """The line of a workspace in the list, None if it is not there."""
        listed = self.get("/api/workspaces").json()["workspaces"]
        return next((line for line in listed if line["id"] == (workspace_id or self.id)), None)

    def map(self, body):
        self.post("/api/map/analyze", body)
        while self.get("/api/map/status").json()["status"] == "running":
            time.sleep(0.005)
        return self.get("/api/map/status").json()["status"]


BACKGROUND = {"params": {"method": "arPLS", "lambda_val": 2e5, "ratio": 0.002, "non_negative": False},
              "excluded_regions": [[395.0, 398.5], [440.0, 441.0]], "cosmic_ray_removal": True}
MODEL = {"num_peaks": 2, "peaks": [{"position": 384.0, "width": 5.0, "assignment": "E2g"},
                                   {"position": 406.0, "width": 7.0, "assignment": "A1g"}]}
ONE_SIDED = {"use_rigid_constraints": True,
             "rigid_constraints": {"0": {"position": [None, 383.5]}, "1": {"width": [4.0, None]}}}


def capped(height):
    """A limit on the height of the first band, so that a refit surely changes the pixel."""
    return {**MODEL, "use_rigid_constraints": True, "rigid_constraints": {"0": {"amplitude": [None, height]}}}


def process(window):
    """Everything a user does before the fit, and the fit."""
    window.post("/api/background/apply", BACKGROUND)
    window.post("/api/fitting/crop?min_shift=320.5&max_shift=480")
    window.post("/api/fitting/fit", {**MODEL, **ONE_SIDED})


def features(window, **asked):
    return window.post("/api/mva/feature-matrix/build", {"mode": "full_spectra", **asked}).json()["feature_matrix_id"]


def run(window, path, **body):
    """A method of the Multivariate page. Returns the number of its result."""
    job = window.post(f"/api/mva/{path}/run", body).json()["job_id"]
    while (found := window.get(f"/api/mva/status/{job}").json())["status"] == "running":
        time.sleep(0.002)
    assert found == DONE, found
    return job


DONE = {"status": "completed", "message": "", "error": None}
BANDS = {"mode": "bands", "bands": {"submode": "uniform", "uniform_size": 20}}
HEIGHTS = {"mode": "peak_params", "peak_params": {"parameters": ["peak1_amp", "peak2_amp"]}}
TWO_CLASSES = [{"name": "left", "row_ids": [0, 1, 5, 6, 10, 11]}, {"name": "right", "row_ids": [3, 4, 8, 9, 13, 14]}]


def results_of(window):
    """Results of every kind: those made of the spectra of a map, and those that read the map."""
    pca = run(window, "pca", feature_matrix_id=features(window), n_components=3)
    return [
        pca, run(window, "clustering", source_model_id=pca, algorithm="kmeans", k=2),
        run(window, "plsda", feature_matrix_id=features(window, **BANDS), classes=TWO_CLASSES, n_components=2, cv_folds=3),
        run(window, "correlation", feature_matrix_id=features(window, **BANDS)),
    ], [
        run(window, "clustering", feature_matrix_id=features(window, **HEIGHTS), algorithm="gmm", k=2),
        run(window, "correlation", source_model_id=pca, targets=[{"name": "E2g", "value": "peak1_amp"}]),
    ]


def small_analysis():
    """One spectrum with a fit, saved."""
    window = Window().load(SINGLE)
    window.post("/api/fitting/fit", MODEL)
    settle()
    return window


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

# About the program, not about the analysis.
ELSEWHERE = {"/api/workspaces", "/api/status", "/api/ai/status", "/api/mva/capabilities"}
DATE = re.compile(rb'"export_date": ?"[^"]*"')


def content_of(reply):
    if reply.content.startswith(b"PK"):         # a workbook: the file itself has the time of writing
        book = openpyxl.load_workbook(io.BytesIO(reply.content))
        return {sheet.title: [[cell.value for cell in row] for row in sheet] for sheet in book}
    return DATE.sub(b"", reply.content)


def everything(window):
    """Every answer the pages are made of, byte by byte."""
    answers = {}

    def ask(method, url, **options):
        reply = window.request(method, url, status=None, **options)
        answers[f"{method} {url} {options}"] = (
            reply.status_code, reply.headers.get("content-disposition"), content_of(reply))

    index = window.session.spectra
    places = [dict(zip("xy", index.coords(pixel))) for pixel in range(len(index))]
    for path, methods in app.openapi()["paths"].items():
        if "get" in methods and "{" not in path and path not in ELSEWHERE:
            needs = [p["name"] for p in methods["get"].get("parameters", []) if p.get("required")]
            for params in (places if needs else [{}]):
                ask("GET", path, params=params)

    ask("POST", "/api/settings/current", json={})
    ask("POST", "/api/fitting/export-results", json={})
    ask("POST", "/api/viz/fit-plot", json={})
    for processed in (False, True):
        ask("POST", "/api/viz/spectrum-plot", json={"show_processed": processed})
    for place in places:
        ask("POST", "/api/viz/fitted-spectrum-plot", json={**place, "num_peaks": 2})
    results = window.get("/api/map/results", status=None)
    for name in results.json().get("available_parameters", []) if results.status_code == 200 else []:
        for plot in ("heatmap", "surface"):
            ask("POST", f"/api/viz/{plot}-plot", json={"parameter": name})
        ask("POST", "/api/viz/profile-cut-plot", json={"parameter": name, "mode": "horizontal", "coord": 0.0})
        for format_ in ("csv", "json"):
            ask("POST", "/api/viz/export-data", json={"format": format_, "scope": "current", "parameter": name})
    for format_ in ("csv", "json", "excel"):
        ask("POST", "/api/viz/export-data", json={"format": format_, "scope": "all"})
    for result in window.get("/api/data/info").json()["mva_results"]:
        for part in ("", *(f"/pixel/{pixel}" for pixel in range(len(index)))):
            ask("GET", f"/api/mva/model/{result}{part}")
        ask("GET", f"/api/mva/correlation/{result}")
        for view in window.get(f"/api/mva/model/{result}").json()["views"]:
            ask("GET", f"/api/mva/figure/{result}", params={"view": view})
        ask("POST", f"/api/mva/model/{result}/export")
    return answers


def differences(before, after):
    return [question for question in {**before, **after} if before.get(question) != after.get(question)]


def exact(value):
    """A value as something ``==`` compares completely: types, order, and the bits of numbers."""
    if isinstance(value, pd.DataFrame):
        return ("table", [exact(value.iloc[:, i].to_numpy()) for i in range(value.shape[1])],
                [(type(axis).__name__, axis.name, exact(axis.to_numpy())) for axis in value.axes])
    if isinstance(value, np.ndarray) and value.dtype != object:
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.ndarray):
        return ("objects", value.shape, [exact(item) for item in value.ravel()])
    if isinstance(value, dict):
        return ("dict", [(exact(key), exact(item)) for key, item in value.items()])
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, [exact(item) for item in value])
    if isinstance(value, map_service.MapJob):
        return ("job", value.id, value.status, value.progress, value.message)
    if isinstance(value, (float, np.floating)):
        return (type(value).__name__, float(value).hex())
    return (type(value).__name__, value)


# Working memory. A new attribute of SessionData is either saved or named here.
NOT_SAVED = {
    "created_at", "last_accessed", "lock", "id", "store", "deleted", "saved", "save_error", "changes", "preview",
    "saved_changes", "removed_answers", "_users", "_users_lock", "_spectra", "mva_changes", "mva_feature_matrices", "mva_jobs",
}


def result(model):
    """The places and the names of its spectra are those of the dataset: they are not saved a second time."""
    return {**model, "artifact": {name: value for name, value in model["artifact"].items() if name not in ("index", "called")}}


def picture(session):
    """The whole analysis, to compare before and after."""
    with session.lock:
        assert all(model["artifact"]["index"] in (None, session.spectra) for model in session.get_mva_registry().all())
        return {**{name: exact(value) for name, value in vars(session).items() if name not in {*NOT_SAVED, "_mva_model_registry"}},
                "results": exact([result(model) for model in session.get_mva_registry().all()])}


def tree(folder):
    """Every file with its time and size."""
    return {str(path.relative_to(folder)): (path.stat().st_mtime_ns, path.stat().st_size)
            for path in folder.rglob("*") if path.is_file() and not path.name.startswith("._")}


# ---------------------------------------------------------------------------
# It comes back as it was
# ---------------------------------------------------------------------------

@pytest.fixture()
def one_moment(monkeypatch):
    """The reports print when they were made."""
    for report in ("fit_report", "mva_report"):
        monkeypatch.setattr(f"services.{report}.now_utc", lambda: "2026-01-01T00:00:00+00:00")


def tables(window):
    names = window.get("/api/map/results").json()["available_parameters"]
    return {name: window.get("/api/map/table", params={"parameter": name}).json()["z"] for name in names}


def test_a_map_comes_back_exactly_and_goes_on(root, one_moment):
    # Pixel 1 has no data for the second band, pixel 8 is flat: the map has no result there.
    window = Window().load(map_file({1: lambda values: values[:60], 8: lambda values: np.full_like(values, 100.0)}))
    window.post("/api/data/set-sample", {"x": 2.5, "y": 2.5})
    process(window)
    assert window.map({**MODEL, **ONE_SIDED}) == "completed"
    window.post("/api/map/custom-parameter",
                {"name": "area A1g/E2g", "expression": "peak2_amp * peak2_fwhm / (peak1_amp * peak1_fwhm)"})
    found = tables(window)

    def refits():
        for height in (200.0, 100.0):
            window.post("/api/map/refit-point", {"x": -5, "y": 0, **capped(height)})
        window.post("/api/map/refit-point", {"x": -2.5, "y": -2.5, "num_peaks": 2, "peaks": [
            {"position": 383.0, "width": 5.0}, {"position": 345.0, "width": 10.0}]})

    refits()
    refitted = tables(window)
    info = window.get("/api/map/results").json()["info"]
    assert (info["pixels_fitted"], info["pixels_failed"]) == (14, 1)
    of_spectra, of_map = results_of(window)
    settle()
    before, seen = picture(window.session), everything(window)
    assert before["custom_sample_coords"] != before["crop_min"] != ("NoneType", None)
    assert window.get("/api/data/info").json()["mva_results"] == [*of_spectra, *of_map]
    left_out, = window.session.get_mva_registry().get(of_spectra[0])["artifact"]["left_out"].items()
    assert left_out == (8, "the spectrum is flat")

    restart()
    assert window.id not in manager()._sessions
    assert differences(seen, everything(window)) == []
    assert differences(before, picture(window.session)) == []
    fit = window.get("/api/fitting/results").json()
    assert (fit["stale"], fit["spec"]["labels"]) == (False, ["E2g", "A1g"])
    assert fit["spec"]["rigid_constraints"] == ONE_SIDED["rigid_constraints"]
    assert window.get("/api/data/info").json()["mva_results"] == of_spectra + of_map        # the oldest first

    for x, y in ((-5, 0), (-2.5, -2.5)):
        window.post(f"/api/map/revert-point?x={x}&y={y}")
    assert tables(window) == found
    assert window.get("/api/data/info").json()["mva_results"] == of_spectra
    refits()
    assert tables(window) == refitted
    assert window.map({**MODEL, **ONE_SIDED}) == "completed"
    assert tables(window) == found
    window.post("/api/fitting/crop?min_shift=330&max_shift=480")
    assert window.get("/api/fitting/results").json()["stale"] is True


def test_the_fit_that_a_map_left_is_known_as_such_after_a_restart(root):
    """The next map replaces it, and not the fit of the user."""
    window = Window().load(map_file())
    one_peak = {"num_peaks": 1, "peaks": MODEL["peaks"][:1]}
    assert window.map(one_peak) == "completed"
    left = window.get("/api/fitting/results").json()
    restart()
    assert window.get("/api/fitting/results").json() == left
    assert window.map(MODEL) == "completed"
    assert window.get("/api/fitting/results").json()["num_peaks"] == 2
    own = window.post("/api/fitting/fit", one_peak).json()
    restart()
    assert window.map(MODEL) == "completed"
    assert window.get("/api/fitting/results").json() == own


@pytest.mark.parametrize("content, mode", [(SINGLE, "single"), (COLLECTION, "collection"), (WITH_NAMES, "collection")])
def test_spectra_without_a_map_come_back_exactly(root, one_moment, content, mode):
    window = Window().load(content)
    process(window)
    assert window.get("/api/data/info").json()["data_mode"] == mode
    if mode == "collection":                                # its results have no places
        run(window, "pca", feature_matrix_id=features(window), n_components=1)
        run(window, "correlation", feature_matrix_id=features(window, **BANDS), method="kendall", fdr_correction="bh")
    settle()
    before, seen = picture(window.session), everything(window)
    assert (content is WITH_NAMES) == any("%{customdata[1]}" in str(answer) for answer in seen.values())
    restart()
    assert differences(seen, everything(window)) == []
    assert differences(before, picture(window.session)) == []
    assert window.get("/api/fitting/results").json()["stale"] is False
    window.post("/api/fitting/fit", MODEL)


def test_every_kind_of_value_comes_back_exactly(root):
    """Also those that the other tests do not reach. Nothing may be left out in silence."""
    window = Window().load(SINGLE)
    settle()
    session = window.session
    assert set(vars(session)) - NOT_SAVED == {
        "data", "map_results", "ui", "name", "created", "modified", "map_job", "_mva_model_registry",
        *workspaces.STATE, *workspaces.FIT, *workspaces.MAP, *workspaces.CHAT, *workspaces.COUNTERS}
    index = pd.Index([-2.6e-15, 0.1 + 0.2, -0.0], name="y")
    columns = pd.Index([1e-300, 5e-324, 1.7976931348623157e308], name="x")
    odd = np.array([[np.nan, -0.0, np.inf], [0.1, -np.inf, 1 / 3], [np.nextafter(1.0, 2.0), 1e22, 5e-324]])
    session.data = pd.DataFrame({"y": np.zeros(4), "x": [-2.6e-15] * 4, "Raman_shift": np.arange(4.0) / 3,
                                 "Intensity": np.array([1, 2, 3, 2 ** 53 + 1]), 383.25: np.ones(4, "f4")},
                                index=[7, 3, 11, 0])
    session.map_results = {
        "peak1_pos": pd.DataFrame(odd, index=index, columns=columns),
        "popt_json": pd.DataFrame([["[1.5]", np.nan, None]] * 3, index=index, columns=columns, dtype=object),
        "no text at all": pd.DataFrame(np.full((3, 3), np.nan), index=index, columns=columns, dtype=object)}
    session.map_info = {"spec": {"limits": {0: (None, 1.5)}, "#array": 3}, "score": np.float64(0.1), "n": np.int64(3),
                        "good": np.bool_(True), "step": np.float32(0.1), "shift": odd[0]}
    session.map_failed = {8: "The spectrum is flat.", 2: ""}
    session.refitted_points = {4: {"values": {"peak1_pos": np.nan, "popt_json": np.nan}, "failure": None, "count": 2}}
    session.custom_parameter_expressions = {"b µ": "a + 1", "a": "peak1_amp"}
    session.data_metadata = {"laser (nm)": 532.0, "stage": [None, "\ud83d broken text"], "ok": True}
    session.chat_history = [{"id": "1", "function": "find_papers", "question": "What is it?", "stamp": {"map": ["today", 3]},
                             "sources": [{"title": "On layers", "doi": None, "authors": ["Lee, Ann"]}]}]
    session.ui = {"app": {"peaks": [{"position": 384.0}]}, "page": "/fit"}
    before = picture(session)
    session.request_save()
    restart()
    assert differences(before, picture(window.session)) == ["created", "modified"]       # another dataset: a new analysis


@pytest.mark.parametrize("value", [object(), b"532 nm", np.datetime64("2026-01-01T10:00", "ns")],
                         ids=["object", "bytes", "date"])
def test_a_value_that_cannot_be_saved_is_reported(root, value):
    """Instead of a file that nobody can read any more."""
    window = small_analysis()
    window.session.data_metadata = {"what": value}
    window.session.request_save()
    settle()
    assert "could not be saved" in window.entry()["error"]


def test_a_method_goes_on_with_a_result_from_before_the_restart(root):
    """The features are not saved: they are built again, and are the same."""
    window = Window().load(map_file())
    window.map(MODEL)
    sources = [run(window, "pca", feature_matrix_id=features(window, **asked), n_components=2) for asked in ({}, HEIGHTS)]

    def more():
        numbers = [run(window, "clustering", source_model_id=pca, algorithm="kmeans", k=2) for pca in sources]
        numbers += [run(window, "correlation", source_model_id=pca, targets=[{"name": "", "value": "peak1_pos"}]) for pca in sources]
        return [exact(result(window.session.get_mva_registry().get(number))["artifact"]) for number in numbers]

    before = more()
    restart()
    assert not window.session.mva_feature_matrices
    assert more() == before
    assert [window.get(f"/api/mva/status/{pca}").json() for pca in sources] == [DONE] * 2      # it ended before the restart
    assert len(window.session.mva_feature_matrices) == 2


def test_what_was_running_when_the_program_ended_is_not_there(root, monkeypatch):
    """What there was before is."""
    window, reached, opened = Window().load(map_file()), threading.Event(), threading.Event()
    before = run(window, "pca", feature_matrix_id=features(window), n_components=2)
    compute = routes_mva.run_pca

    def held(*args, **options):
        reached.set()
        assert opened.wait(30)
        return compute(*args, **options)

    monkeypatch.setattr(routes_mva, "run_pca", held)
    job = window.post("/api/mva/pca/run", {"feature_matrix_id": features(window), "n_components": 3}).json()["job_id"]
    assert reached.wait(30) and window.get("/api/data/info").json()["mva_results"] == [before, job]
    assert manager().store.flush(30)
    end()
    assert window.get("/api/data/info").json()["mva_results"] == [before]
    assert window.get(f"/api/mva/status/{job}", status=404).json()["detail"] == \
        "This calculation is not running any more. Run the method again."
    opened.set()


# ---------------------------------------------------------------------------
# Killed at any moment
# ---------------------------------------------------------------------------

class Killed(BaseException):
    """The process is gone: nothing after this is executed."""


class Disk:
    """Every change of the disk, one step after the other. A file arrives in two halves."""

    def __init__(self, monkeypatch):
        self.owner = self.fail_at = None
        for name in ("replace", "rename", "unlink", "rmdir", "mkdir"):
            monkeypatch.setattr(os, name, self.step_before(getattr(os, name)))
        monkeypatch.setattr(workspaces, "_sync", self.step_before(workspaces._sync))
        monkeypatch.setattr(workspaces, "open", self.open, raising=False)

    @contextmanager
    def failing(self, step, error):
        """The change number ``step`` fails; after a ``Killed`` all the others do too."""
        self.owner, self.steps, self.fail_at, self.error = threading.get_ident(), 0, step, error
        try:
            yield self
        except Killed:
            pass
        finally:
            self.owner = None

    @property
    def failed(self):
        return self.steps > self.fail_at

    def step(self):
        if self.owner == threading.get_ident():
            self.steps += 1
            if self.steps == self.fail_at + 1 or (self.failed and isinstance(self.error, Killed)):
                raise self.error

    def step_before(self, change):
        def changed(*args, **options):
            self.step()
            return change(*args, **options)
        return changed

    def open(self, path, mode="r", **options):
        if mode != "wb":
            return open(path, mode, **options)
        self.step()
        return HalfAndHalf(self, open(path, mode))


class HalfAndHalf(io.BytesIO):
    def __init__(self, disk, file):
        super().__init__()
        self.disk, self.file = disk, file

    def flush(self):
        content = self.getvalue()
        if self.file.tell() < len(content):
            self.file.write(content[:len(content) // 2])
            self.file.flush()
            self.disk.step()
            self.file.write(content[len(content) // 2:])
            self.file.flush()

    def fileno(self):
        return self.file.fileno()

    def close(self):
        self.file.close()
        super().close()


@pytest.fixture()
def disk(monkeypatch):
    return Disk(monkeypatch)


@pytest.fixture()
def by_hand(monkeypatch):
    """Nothing is saved by itself any more: the test does it."""
    return lambda: monkeypatch.setattr(workspaces.WorkspaceStore, "request_save", lambda self, session: None)


def open_all(root):
    """What a program that is started now finds: id -> the analysis, or why it cannot be opened."""
    end()
    found = {}
    for workspace_id in os.listdir(root):
        try:
            found[workspace_id] = picture(manager().get_session(workspace_id))
        except workspaces.WorkspaceError as exc:
            found[workspace_id] = str(exc)
    return found


def every_step(root, disk, prepare, error):
    """Do the same thing again and again, each time with the next step going wrong, until it
    comes through. ``prepare`` returns what to do; the folder starts the same every time."""
    spare = root.with_name("spare")
    shutil.copytree(root, spare)
    for step in itertools.count():
        shutil.rmtree(root)
        shutil.copytree(spare, root)
        end()
        action = prepare()
        with disk.failing(step, error()) as run:
            action()
        yield run.failed
        if not run.failed:
            assert step > 5
            return


def more_work(window):
    """Changes every part of a map analysis but the dataset. Not one result is left."""
    window.post("/api/background/apply", BACKGROUND)
    window.post("/api/fitting/fit", {**MODEL, **ONE_SIDED})
    window.post("/api/map/refit-point", {"x": -5, "y": 0, **capped(100.0)})
    window.request("PUT", f"/api/workspaces/{window.id}/ui", json={"page": "/map"})


def another_map(window):
    """Only the results that were made of the spectra are left, and there is a new one."""
    window.post("/api/map/refit-point", {"x": -5, "y": 0, **capped(100.0)})
    run(window, "correlation", feature_matrix_id=features(window, **BANDS), targets=[{"name": "", "value": "peak2_amp"}])


@pytest.mark.parametrize("more_work", [more_work, another_map])
def test_killed_during_a_save(root, disk, by_hand, more_work):
    """The results are of the map that is there with them, never of the one before or after."""
    window = Window().load(map_file())
    window.map(MODEL)
    pca = run(window, "pca", feature_matrix_id=features(window, **BANDS), n_components=2)
    run(window, "correlation", source_model_id=pca, targets=[{"name": "", "value": "peak1_amp"}])
    settle()
    by_hand()
    old = picture(window.session)
    new = {}

    def prepare():
        more_work(window)
        session = window.session
        new.update(picture(session))
        return lambda: manager().store.save(session)

    versions = set()
    for killed in every_step(root, disk, prepare, Killed):
        (found,) = open_all(root).values()
        new["modified"] = found["modified"]                 # the time of the save itself
        assert found in (old, new)
        versions.add(found == new)
        if not killed:
            assert found == new
    assert versions == {False, True}


def test_killed_during_the_first_save(root, disk, by_hand):
    """Nothing, a folder that is listed as incomplete, or the whole analysis."""
    root.mkdir(parents=True)
    by_hand()
    new = {}

    def prepare():
        window = Window().load(SINGLE)
        session = window.session
        new.clear()
        new.update(picture(session))
        return lambda: manager().store.save(session)

    for killed in every_step(root, disk, prepare, Killed):
        for found in open_all(root).values():
            if isinstance(found, str):
                assert killed and found == workspaces.INCOMPLETE
            else:
                assert found == {**new, "modified": found["modified"]}


def test_killed_while_another_file_takes_the_place(root, disk, by_hand):
    """What was done on the old file is still there, under the same id or as its own workspace."""
    window = small_analysis()
    by_hand()
    old = picture(window.session)

    def prepare():
        session = window.load(COLLECTION).session
        return lambda: manager().store.save(session)

    for killed in every_step(root, disk, prepare, Killed):
        found = open_all(root)
        assert old in found.values()
        assert all(analysis == workspaces.INCOMPLETE for analysis in found.values() if isinstance(analysis, str))
        assert killed or len(found) == 2


def test_killed_while_a_copy_is_made(root, disk):
    window = small_analysis()
    old = picture(window.session)

    def prepare():
        session = window.session
        return lambda: manager().store.duplicate(window.id, session)

    for killed in every_step(root, disk, prepare, Killed):
        found = open_all(root)
        assert found.pop(window.id) == old
        for copy in found.values():
            assert (killed and copy == workspaces.INCOMPLETE) or copy["fit_params"] == old["fit_params"]
        assert killed or len(found) == 1


@pytest.mark.parametrize("first_time", [True, False])
def test_disk_full_at_any_moment(root, disk, by_hand, first_time):
    """The program goes on: the user is told, the old version stays, and the next save is complete."""
    root.mkdir(parents=True)
    if not first_time:
        window = small_analysis()
        old = picture(window.session)
    by_hand()
    current = {}

    def prepare():
        current["window"] = Window().load(SINGLE) if first_time else window
        current["window"].post("/api/background/apply", BACKGROUND)
        session = current["window"].session
        return lambda: manager().store.save(session)

    for failed in every_step(root, disk, prepare, lambda: OSError(errno.ENOSPC, "No space left on device")):
        window_, store = current["window"], manager().store
        session = window_.session
        if session.save_error:
            assert failed and session.save_error == "This analysis could not be saved: the disk is full."
            assert window_.entry()["error"] == session.save_error
            assert list(open_all(root).values()) == ([] if first_time else [old])
        session.crop_min, session.crop_max = 310.0, 480.0
        store.save(session)
        assert session.save_error is None
        names = {path.name for path in (root / session.id).iterdir() if not path.name.startswith("._")}
        assert names == {"workspace.json", *session.saved.header["parts"].values()}
        new = picture(session)
        assert list(open_all(root).values()) == [new]


def test_files_are_on_the_disk_before_a_header_names_them(root, monkeypatch):
    """A power cut empties the caches on the way: then only what was synced is there."""
    synced, sync, replace = set(), workspaces._sync, os.replace

    def recorded(descriptor):
        sync(descriptor)
        synced.add(os.fstat(descriptor).st_ino)

    def checked(source, target):
        named = json.loads(Path(source).read_text())["parts"].values()
        for path in (Path(source), *(Path(target).parent / name for name in named)):
            assert path.stat().st_ino in synced, path.name
        replace(source, target)

    monkeypatch.setattr(workspaces, "_sync", recorded)
    monkeypatch.setattr(os, "replace", checked)
    window = small_analysis()
    window.post("/api/background/apply", BACKGROUND)
    window.post(f"/api/workspaces/{window.id}/duplicate")
    settle()
    assert window.session.save_error is None and window.session.saved


def test_virus_scanner_holds_the_header_for_a_moment(root, monkeypatch):
    window = small_analysis()
    refused, replace = [], os.replace

    def held(source, target):
        if len(refused) < 3:
            refused.append(target)
            raise PermissionError(errno.EACCES, "Access is denied")
        replace(source, target)

    monkeypatch.setattr(os, "replace", held)
    window.post("/api/background/apply", BACKGROUND)
    settle()
    assert len(refused) == 3
    assert window.session.save_error is None
    restart()
    assert window.session.background_subtracted


def refuse(monkeypatch, name, error, times=3):
    """``os.<name>`` fails a few times, then it works again. Returns what was refused."""
    refused, action = [], getattr(os, name)

    def held(path, *args, **options):
        if len(refused) < times:
            refused.append(path)
            raise error
        return action(path, *args, **options)

    monkeypatch.setattr(os, name, held)
    return refused


def test_folder_that_is_not_empty_yet_is_deleted_a_moment_later(root, monkeypatch):
    """On Windows a deleted file stays in its folder as long as the virus scanner reads it."""
    window = small_analysis()
    refused = refuse(monkeypatch, "rmdir", OSError(errno.ENOTEMPTY, "The directory is not empty"))
    window.request("DELETE", f"/api/workspaces/{window.id}")
    assert len(refused) == 3 and os.listdir(root) == []


def test_first_save_that_failed_leaves_nothing_behind(root, monkeypatch):
    """Also when the virus scanner still reads what was written."""
    def full(path, _content):
        path.write_bytes(b"the first half")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(workspaces, "_write_part", full)
    window = Window().load(SINGLE)
    settle()
    refused = refuse(monkeypatch, "unlink", PermissionError(errno.EACCES, "Access is denied"))
    window.request("PUT", f"/api/workspaces/{window.id}/ui", json={"page": "/fit"})
    settle()
    assert window.session.save_error == "This analysis could not be saved: the disk is full."
    assert len(refused) == 3 and os.listdir(root) == []


# ---------------------------------------------------------------------------
# Folders and files that are not as they should be
# ---------------------------------------------------------------------------

def file_in_the_way(folder):
    folder.write_text("not a folder")


def read_only(folder):
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("every folder can be written")
    folder.mkdir()
    folder.chmod(0o500)


def read_only_with_nothing_to_see(folder):
    read_only(folder)
    folder.chmod(0)


@pytest.mark.parametrize("spoil", [file_in_the_way, read_only, read_only_with_nothing_to_see])
def test_folder_that_cannot_be_written(root, spoil):
    """The program works in memory, as it always did, and says that nothing is saved."""
    spoil(root.parent)
    try:
        window = Window(UNKNOWN)
        window.id = window.get("/api/data/info").headers["X-Session-ID"]
        window.load(map_file())
        process(window)
        assert window.map(MODEL) == "completed"
        settle()
        answer = window.get("/api/workspaces").json()
        assert answer["enabled"] is True and str(root) in answer["error"]
        (entry,) = answer["workspaces"]
        assert (entry["id"], entry["has_map"], entry["loaded"], entry["size"]) == (window.id, True, True, 0)
        assert "could not be saved" in entry["error"]
        Window().load(SINGLE)                               # this one is on screen now
        manager()._max_numbers = 0
        window.session.last_accessed -= 3600
        manager().cleanup()
        assert window.get("/api/data/info").json()["loaded"] is True
    finally:
        if root.parent.is_dir():
            root.parent.chmod(0o700)
    window.post("/api/viz/fit-plot", {})                    # the folder can be written again
    if root.parent.is_dir():
        settle()
        assert window.get("/api/workspaces").json()["error"] is None
        assert window.entry()["error"] is None


def test_folder_that_is_gone_while_the_program_runs(root):
    """An empty list without a reason would look as if all the work was lost."""
    window = small_analysis()
    restart()
    other, away = Window(), root.with_name("away")
    assert other.entry(window.id)
    root.rename(away)
    file_in_the_way(root)
    assert str(root) in other.get("/api/workspaces").json()["error"]
    root.unlink()
    away.rename(root)
    assert other.get("/api/workspaces").json()["error"] is None
    assert other.entry(window.id)["error"] is None


class WindowsOs:
    """``os`` as ``tempfile`` sees it on Windows, where every folder claims to be writable."""
    name = "nt"
    tries = 0

    def __getattr__(self, name):
        return getattr(os, name)

    def access(self, *_args, **_options):
        return True

    def open(self, *args, **options):
        self.tries += 1
        assert self.tries < 100, "it would try for ever"
        return os.open(*args, **options)


def test_the_list_answers_where_windows_lets_nobody_write(root, monkeypatch):
    """There ``tempfile`` takes a refusal for a name that is in use, and tries the next one."""
    root.parent.mkdir()
    read_only(root)
    monkeypatch.setattr(tempfile, "_os", WindowsOs())
    assert Window().get("/api/workspaces").json()["error"] == (
        f"Your work cannot be saved: Nitida is not allowed to write in {root}.")
    root.chmod(0o700)
    assert Window().get("/api/workspaces").json()["error"] is None
    assert os.listdir(root) == []


@pytest.mark.parametrize("broken", ["scandir", "stat"])
def test_folder_that_the_disk_cannot_read_does_not_take_the_list_away(root, monkeypatch, broken):
    """Windows: "The file or directory is corrupted and unreadable"."""
    window, on_screen = small_analysis(), small_analysis()
    (root / window.id / "workspace.json").write_bytes(b"\0" * 300)
    corrupted, action = {str(root / window.id), str(root / on_screen.id)}, getattr(os, broken)

    def unreadable(path, **options):
        if str(path) in corrupted:
            raise OSError(errno.EINVAL, "The file or directory is corrupted and unreadable")
        return action(path, **options)

    manager()._sessions.pop(window.id)
    monkeypatch.setattr(os, broken, unreadable)
    assert on_screen.entry(window.id)["error"] == workspaces.DAMAGED
    assert on_screen.entry()["error"] is None
    renamed = on_screen.request("PATCH", f"/api/workspaces/{on_screen.id}", json={"name": "Mine"})
    assert renamed.json()["name"] == "Mine"


def edit_header(folder, change):
    header = json.loads((folder / "workspace.json").read_text())
    change(header)
    (folder / "workspace.json").write_text(json.dumps(header))


def cut_part(folder):
    path = next(folder.glob("data-*.npz"))
    path.write_bytes(path.read_bytes()[:-40])


def flip_a_bit(folder):
    path = next(folder.glob("data-*.npz"))
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.write_bytes(content)


@pytest.mark.parametrize("spoil, reason", [
    (cut_part, workspaces.FILE_MISSING),
    (flip_a_bit, workspaces.FILE_MISSING),
    (lambda folder: next(folder.glob("fit-*.npz")).unlink(), workspaces.FILE_MISSING),
    (lambda folder: (folder / "workspace.json").write_bytes(b"\0" * 300), workspaces.DAMAGED),
    (lambda folder: (folder / "workspace.json").write_text("[1, 2]"), workspaces.DAMAGED),
    (lambda folder: (folder / "workspace.json").write_text(""), workspaces.DAMAGED),
    (lambda folder: (folder / "workspace.json").write_text("[" * 100_000), workspaces.DAMAGED),
    (lambda folder: (folder / "workspace.json").unlink(), workspaces.INCOMPLETE),
    (lambda folder: edit_header(folder, lambda h: h.pop("parts")), workspaces.DAMAGED),
    (lambda folder: edit_header(folder, lambda h: h["parts"].update(ui="../../secret-1.npz")), workspaces.DAMAGED),
    (lambda folder: edit_header(folder, lambda h: h.update(format=2)), workspaces.NEWER),
    (lambda folder: (folder / "workspace.json").write_text('{"format": 7, "all": "different"}'), workspaces.NEWER),
], ids=["part cut", "bit flipped", "part missing", "zeros", "a list", "empty", "too deep", "no header", "no parts",
        "other folder", "newer", "much newer"])
def test_workspace_that_cannot_be_opened(root, spoil, reason):
    """It is listed with the reason and never touched; the program works as usual."""
    window = small_analysis()
    restart()
    folder = root / window.id
    spoil(folder)
    before = tree(root)

    other = Window()
    assert other.request("GET", f"/api/workspaces/{window.id}/ui", status=409).json()["detail"] == reason
    entry = other.entry(window.id)
    assert entry["error"] == reason
    other.request("PUT", f"/api/workspaces/{window.id}/ui", json={"page": "/"}, status=409)
    other.request("PATCH", f"/api/workspaces/{window.id}", json={"name": "Mine"}, status=409)
    other.request("POST", f"/api/workspaces/{window.id}/duplicate", status=409)
    reply = window.get("/api/data/info")
    assert (reply.headers["X-Session-Lost"], reply.json()["loaded"]) == ("1", False)
    settle()
    assert tree(root) == before

    other.load(SINGLE)
    settle()
    assert {name: seen for name, seen in tree(root).items() if name.startswith(window.id)} == before
    other.request("DELETE", f"/api/workspaces/{window.id}")            # only the user can do that
    assert not folder.exists()


def spoiled(change):
    """The file of the first result, changed."""
    def spoil(folder):
        path = min(folder.glob("result-*.npz"), key=lambda path: int(path.stem.split("-")[1]))
        change(path)
    return spoil


def of_another_version(path):
    workspaces._write_part(path, {**workspaces._read_part(path), "format": workspaces.RESULT_FORMAT + 1})


@pytest.mark.parametrize("spoil", [
    spoiled(lambda path: path.unlink()),
    spoiled(lambda path: path.write_bytes(path.read_bytes()[:-40])),
    spoiled(lambda path: path.write_bytes(b"")),
    spoiled(lambda path: workspaces._write_part(path, [1, 2])),
    spoiled(of_another_version),
], ids=["missing", "cut", "empty", "something else", "of another version"])
def test_a_result_that_cannot_be_read_is_all_that_is_lost(root, spoil):
    """A method can be run again, an analysis cannot."""
    window = Window().load(map_file())
    window.map(MODEL)
    (lost, *others), of_map = results_of(window)
    restart()
    before = picture(window.session)
    restart()
    spoil(root / window.id)
    copy = Window().post(f"/api/workspaces/{window.id}/duplicate").json()["id"]
    assert [window.entry(id_)["error"] for id_ in (window.id, copy)] == [None, None]

    for opened in (window, Window(copy)):
        assert opened.get("/api/data/info").json()["mva_results"] == [*others, *of_map]
        opened.get(f"/api/mva/model/{lost}", status=404)
    assert differences(before, picture(window.session)) == ["results"]
    # Another one takes its place, and nothing is left of its file.
    again = run(window, "pca", feature_matrix_id=features(window), n_components=3)
    restart()
    assert window.get("/api/data/info").json()["mva_results"] == [*others, *of_map, again]
    named = json.loads((root / window.id / "workspace.json").read_text())["parts"].values()
    assert set(tree(root / window.id)) == {"workspace.json", *named} and len(named) == 4 + 6     # data, fit, map, state


def test_a_result_that_no_file_can_hold_is_left_out(root, monkeypatch):
    """The rest of the work is saved."""
    window = Window().load(COLLECTION)
    with monkeypatch.context() as patch:
        patch.setattr(routes_mva, "run_pca", lambda *args, **options: {
            **run_pca(*args, **options), "extra": np.array([object()])})
        pca = run(window, "pca", feature_matrix_id=features(window), n_components=1)
    window.post("/api/fitting/fit", MODEL)
    assert window.entry()["error"] is None and window.get("/api/data/info").json()["mva_results"] == [pca]
    settle()
    window.request("PATCH", f"/api/workspaces/{window.id}", json={"name": "Mine"})
    restart()
    assert window.get("/api/data/info").json()["mva_results"] == [] and window.session.fit_params is not None


def test_no_flipped_bit_goes_unnoticed(tmp_path):
    """The file is refused, or what comes back is right (some bits of it are only a date)."""
    path = tmp_path / "data-1.npz"
    noise = np.frombuffer(np.random.default_rng(1).bytes(4000))         # stored as it is, not packed
    saved = {"values": noise, "name": "a", "crop": (300.5, None)}
    workspaces._write_part(path, saved)
    content = path.read_bytes()
    size, refused = len(content), 0
    places = [*range(500), *range(500, size - 300, 41), *range(size - 300, size)]
    for place, bit in itertools.product(places, range(8)):
        path.write_bytes(content[:place] + bytes([content[place] ^ 1 << bit]) + content[place + 1:])
        try:
            read = workspaces._read_part(path)
        except Exception as exc:  # noqa: BLE001 - as when a workspace is opened
            assert not getattr(exc, "errno", None), "damage would be taken for trouble with the disk"
            refused += 1
        else:
            assert exact(read) == exact(saved), (place, bit)
    assert refused > 0.7 * 8 * len(places)


def test_what_another_version_wrote_is_read(root):
    """Unknown things are ignored, missing ones get their default."""
    window = small_analysis()
    restart()
    folder = root / window.id
    state = next(folder.glob("state-*.npz"))
    content = workspaces._read_part(state)
    del content["peak_shape"], content["chat_history"]
    size = workspaces._write_part(state, {**content, "invented": 1})

    def change(header):
        header.update(invented=1, sizes={**header["sizes"], state.name: size})
        header["parts"]["invented"] = "invented.bin"
        del header["summary"]["has_map"]

    edit_header(folder, change)
    assert window.entry()["error"] is None
    assert (window.session.peak_shape, window.session.chat_history) == ("lorentzian", [])
    window.post("/api/background/apply", BACKGROUND)
    restart()
    assert window.session.background_subtracted


def test_files_deleted_while_the_analysis_is_open_are_written_again(root):
    window = small_analysis()
    shutil.rmtree(root / window.id)
    window.post("/api/background/apply", BACKGROUND)
    restart()
    assert window.session.fit_params is not None and window.session.background_subtracted


@pytest.mark.parametrize("file, trouble, reason", [
    ("data-", MemoryError(), workspaces.NO_MEMORY),
    ("data-", OSError(errno.EIO, "Input/output error"), workspaces.NOT_READ),
    ("result-", MemoryError(), workspaces.NO_MEMORY),
    ("result-", OSError(errno.EIO, "Input/output error"), workspaces.NOT_READ),
    ("workspace.json", OSError(errno.EMFILE, "Too many open files"), workspaces.NOT_READ),
])
def test_passing_trouble_is_not_shown_as_damage(root, monkeypatch, file, trouble, reason):
    """The interface offers only "Delete" for a damaged workspace, and a result would be gone for good."""
    window = Window().load(COLLECTION)
    window.post("/api/fitting/fit", MODEL)
    pca = run(window, "pca", feature_matrix_id=features(window), n_components=1)
    restart()
    opened = io.open

    def troubled(path, *args, **options):
        if file in str(path):
            raise trouble
        return opened(path, *args, **options)

    monkeypatch.setattr(io, "open", troubled)
    other = Window()
    assert other.request("GET", f"/api/workspaces/{window.id}/ui", status=409).json()["detail"] == reason
    monkeypatch.setattr(io, "open", opened)
    assert other.entry(window.id)["error"] is None
    assert window.session.fit_params is not None
    assert window.get("/api/data/info").json()["mva_results"] == [pca]


# ---------------------------------------------------------------------------
# Several analyses at the same time
# ---------------------------------------------------------------------------

@pytest.fixture()
def gate(monkeypatch):
    """A map analysis waits until the gate is open: "while it runs" does not depend on the
    speed of the computer. The gate starts open."""
    opened = threading.Event()
    opened.set()
    fit_map = map_service.fit_map

    def held(*args, **kwargs):
        assert opened.wait(30)
        return fit_map(*args, **kwargs)

    monkeypatch.setattr(map_service, "fit_map", held)
    yield opened
    opened.set()


def test_working_in_one_while_a_map_runs_in_another(root, gate):
    first, second = Window().load(map_file()), Window()
    gate.clear()
    first.post("/api/map/analyze", MODEL)
    second.load(SINGLE, "sample 2.csv").post("/api/fitting/fit", MODEL)
    assert manager().store.flush(30)
    assert second.entry(first.id)["job"] == {"status": "running", "progress": 0.0}
    assert second.entry()["job"] is None
    assert second.id in open_all(root)                      # saved, although the other one works

    end()
    first, second = Window().load(map_file()), Window(second.id)
    first.post("/api/map/analyze", MODEL)
    assert manager().store.flush(30)
    gate.set()
    while second.entry(first.id)["job"]:
        time.sleep(0.005)
    assert second.entry(first.id)["has_map"]
    restart()                                               # nobody asked for the result yet
    assert first.get("/api/map/results").json()["info"]["pixels_fitted"] == 15
    assert first.get("/api/map/status").json()["status"] == "completed"
    assert second.get("/api/fitting/results").json()["stale"] is False


def test_map_that_was_running_when_the_program_ended(root, gate):
    window = Window().load(map_file())
    gate.clear()
    window.post("/api/map/analyze", MODEL)
    assert manager().store.flush(30)
    end()
    assert window.get("/api/map/status").json()["status"] == "idle"
    gate.set()
    assert window.map(MODEL) == "completed"


def test_deleting_a_workspace_stops_its_map_for_good(root, gate):
    window, other = Window().load(map_file()), Window().load(SINGLE)
    settle()
    gate.clear()
    window.post("/api/map/analyze", MODEL)
    session, job = window.session, window.session.map_job
    assert other.request("DELETE", f"/api/workspaces/{window.id}").json() == {"deleted": True}
    assert job.stop
    gate.set()
    while session._users:
        time.sleep(0.002)
    settle()
    assert job.status == "cancelled"
    assert os.listdir(root) == [other.id]
    assert other.entry(window.id) is None
    other.request("GET", f"/api/workspaces/{window.id}/ui", status=404)


def test_deleting_a_workspace_when_its_first_save_has_just_begun(root, monkeypatch):
    began, opened, look = threading.Event(), threading.Event(), workspaces._snapshot

    def held(session):
        snapshot = look(session)
        if snapshot is not None:
            began.set()
            assert opened.wait(30)
        return snapshot

    monkeypatch.setattr(workspaces, "_snapshot", held)
    window = Window().load(SINGLE)
    assert began.wait(30)
    with ThreadPoolExecutor(1) as thread:
        deleted = thread.submit(window.request, "DELETE", f"/api/workspaces/{window.id}")
        time.sleep(0.05)
        opened.set()
        assert deleted.result().json() == {"deleted": True}
    settle()
    assert os.listdir(root) == []


def test_parallel_requests_load_a_workspace_once(root, monkeypatch):
    window = small_analysis()
    restart()
    loads, load = [], workspaces.WorkspaceStore.load

    def slow(store, session):
        loads.append(session)
        time.sleep(0.05)
        return load(store, session)

    monkeypatch.setattr(workspaces.WorkspaceStore, "load", slow)
    with ThreadPoolExecutor(6) as threads:
        found = list(threads.map(lambda _: manager().get_session(window.id), range(6)))
        assert all(threads.map(lambda _: Window(window.id).get("/api/data/info").json()["loaded"], range(6)))
    assert len(loads) == 1 and all(session is loads[0] for session in found)


def test_reading_a_workspace_does_not_stop_the_other_requests(root, monkeypatch):
    window = small_analysis()
    restart()
    opened, load = threading.Event(), workspaces.WorkspaceStore.load

    def held(store, session):
        assert opened.wait(10)
        return load(store, session)

    monkeypatch.setattr(workspaces.WorkspaceStore, "load", held)

    async def both():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://nitida") as http:
            slow = asyncio.create_task(http.get("/api/data/info", headers={"X-Session-ID": window.id}))
            await asyncio.sleep(0.05)
            quick = await http.get("/api/health")
            assert quick.status_code == 200 and not slow.done()
            opened.set()
            return (await slow).json()

    assert asyncio.run(both())["loaded"] is True


def test_request_for_a_workspace_that_is_just_being_deleted_does_not_wait(root, monkeypatch):
    """It would wait on the event loop, and every other request with it."""
    window, look = small_analysis(), manager().in_memory

    def deleted_right_after(session_id):
        session = look(session_id)
        manager()._sessions.pop(session_id, None)
        return session

    monkeypatch.setattr(manager(), "in_memory", deleted_right_after)
    with ThreadPoolExecutor(1) as thread, manager()._loading:       # held until the files are deleted
        assert thread.submit(window.get, "/api/health").result(timeout=3).status_code == 200


def test_requests_during_a_save_lead_to_one_more_save(root, monkeypatch):
    window = Window().load(SINGLE)
    settle()
    store, saves, running, opened = manager().store, [], threading.Event(), threading.Event()
    write = store._write

    def held(session):
        saves.append(session)
        running.set()
        assert opened.wait(30)
        write(session)

    monkeypatch.setattr(store, "_write", held)
    window.post("/api/fitting/crop?min_shift=310&max_shift=480")
    assert running.wait(30)
    for low in range(311, 320):
        window.post(f"/api/fitting/crop?min_shift={low}&max_shift=480")
    opened.set()
    settle()
    assert len(saves) == 2
    restart()
    assert window.session.crop_min == 319.0


# ---------------------------------------------------------------------------
# The assistant: its search for papers may take long
# ---------------------------------------------------------------------------

def test_an_answer_is_saved_when_it_is_ready_and_holds_its_session(root, monkeypatch):
    window = Window().load(SINGLE)
    settle()
    started, opened = threading.Event(), threading.Event()

    async def search(_query):
        started.set()
        await asyncio.to_thread(opened.wait, 30)
        return literature.Found([], "OpenAlex")

    monkeypatch.setattr(literature, "search", search)
    Window().load(SINGLE)                                   # this one is on screen
    manager()._max_numbers = 0
    with ThreadPoolExecutor(1) as thread:
        answer = thread.submit(window.post, "/api/assistant/run", {"function": "find_papers", "screen": {"material": "MoS2", "papers": True}})
        assert started.wait(30)
        manager()._sessions[window.id].last_accessed -= 3600
        manager().cleanup()
        assert window.id in manager()._sessions
        opened.set()
        assert answer.result().json()["function"] == "find_papers"
    restart()
    message, = window.get("/api/assistant").json()["messages"]
    assert message == {**answer.result().json(), "current": True}


def test_what_was_read_in_papers_stays_with_the_analysis(root, web):
    """After a restart the peaks still have their names, also without a network, and nothing is asked twice."""
    shift = np.arange(200, 900, 1.0)
    heights = 120 + 700 / (1 + ((shift - 272) / 6) ** 2) + 900 / (1 + ((shift - 807) / 10) ** 2)
    noisy = heights + np.random.default_rng(0).normal(0, 6, len(shift))
    window = Window().load("\n".join(f"{x}\t{y:.2f}" for x, y in zip(shift, noisy)).encode(), "wo3.txt")
    window.post("/api/fitting/fit", {"num_peaks": 2, "method": "lmfit", "peaks": [{"position": 272, "width": 12}, {"position": 807, "width": 20}]})
    index = lambda words: {word: [i for i, other in enumerate(words.split()) if other == word] for word in words.split()}
    web.replies = {"openalex": {"results": [
        {"id": f"https://openalex.org/W{n}", "display_name": f"Paper {n}", "publication_year": 2020, "abstract_inverted_index": index(text)}
        for n, text in enumerate(("The bending of WO3 is at 272 cm-1.", "WO3 has its bending mode at 270 cm-1."))]}}
    ask = lambda screen: window.post("/api/assistant/run", {"function": "identify_peaks", "screen": {"material": "WO3", "papers": screen}}).json()
    first = ask(True)
    assert "**bending** (2 papers)" in first["text"] and len(web.asked) == 1

    restart()
    peak_lookup._look_ups.clear()
    web.replies = {}
    shown, = window.get("/api/assistant").json()["messages"]
    assert shown["text"] == first["text"] and shown["current"]
    for allowed in (True, False):
        assert "**bending** (2 papers)" in ask(allowed)["text"] and len(web.asked) == 1
    # It goes away with the last answer about the material, once that cannot be brought back any more.
    window.request("DELETE", "/api/assistant/messages")
    assert [one["material"] for one in window.session.papers_read] == ["WO3"]
    window.post("/api/assistant/messages/restore")
    assert len(window.get("/api/assistant").json()["messages"]) == 3
    window.request("DELETE", "/api/assistant/messages")
    window.post("/api/assistant/run", {"function": "none"})
    window.request("DELETE", "/api/assistant/messages")
    assert window.session.papers_read == []


# ---------------------------------------------------------------------------
# Leaving the memory
# ---------------------------------------------------------------------------

def idle(*windows, seconds=61):
    for window in windows:
        manager()._sessions[window.id].last_accessed = time.time() - seconds


def in_memory(*windows):
    return [window.id in manager()._sessions for window in windows]


def test_work_in_the_background_does_not_bring_an_analysis_on_screen(root):
    """The one on screen stays in memory: it would only be read again."""
    behind, on_screen = (Window().load(SINGLE, f"sample {n}.csv") for n in range(2))
    settle()
    manager()._sessions[behind.id].last_accessed -= 200
    manager()._sessions[on_screen.id].last_accessed -= 100
    with manager()._sessions[behind.id].in_use():           # papers that are read for one of its answers
        pass
    manager()._max_numbers = 0
    manager().cleanup()
    assert in_memory(behind, on_screen) == [False, True]


def test_the_least_used_analyses_leave_the_memory_and_come_back(root):
    windows = [Window().load(SINGLE, f"sample {n}.csv") for n in range(4)]
    settle()
    size = windows[0].session.numbers
    assert size == 4 * len(SHIFT)
    before = [picture(window.session) for window in windows]
    for n, window in enumerate(windows):
        idle(window, seconds=400 - 100 * n)
    manager()._max_numbers = 4 * size
    manager().cleanup()
    assert in_memory(*windows) == [True] * 4
    manager()._max_numbers = 2 * size
    manager().cleanup()
    assert in_memory(*windows) == [False, False, True, True]
    assert [windows[3].entry(window.id)["loaded"] for window in windows] == [False, False, True, True]

    reply = windows[0].get("/api/data/info")
    assert reply.json()["loaded"] and "X-Session-Lost" not in reply.headers
    assert [picture(window.session) for window in windows] == before


def test_results_leave_the_memory_with_their_analysis_and_come_back(root):
    window = Window().load(map_file())
    size = window.session.numbers
    made = run(window, "pca", feature_matrix_id=features(window), n_components=2)
    settle()
    assert window.session.numbers == size + 15 * len(SHIFT)                 # the features take memory too
    before, seen = picture(window.session), window.get("/api/data/info").json()
    Window().load(SINGLE)                                   # this one is on screen
    settle()
    idle(window)
    manager()._max_numbers = 0
    manager().cleanup()
    assert in_memory(window) == [False]
    assert window.get("/api/data/info").json() == seen and seen["mva_results"] == [made]
    assert picture(window.session) == before and window.session.numbers == size


def test_an_analysis_that_took_a_minute_to_read_stays_in_memory(root, monkeypatch):
    """Else a large one on a slow disk would be read again for every request."""
    window, on_screen = Window().load(SINGLE), Window().load(SINGLE)
    restart()
    manager()._max_numbers = 1
    load = workspaces.WorkspaceStore.load

    def slow(store, session):
        session.last_accessed -= 61
        on_screen.get("/api/data/info")
        return load(store, session)

    on_screen.get("/api/data/info")
    monkeypatch.setattr(workspaces.WorkspaceStore, "load", slow)
    assert window.get("/api/data/info").json()["loaded"]
    assert in_memory(window) == [True]


def test_the_analysis_used_last_stays_in_memory_however_large(root):
    """It is the one on screen, or the one the user comes back to."""
    window, empty = Window().load(SINGLE), Window()
    settle()
    manager()._max_numbers = 0
    idle(window, seconds=12 * 3600)                         # a night with the laptop closed
    manager().cleanup()
    assert in_memory(window, empty) == [True, True]
    other = Window().load(SINGLE)
    settle()
    idle(other, seconds=61)
    manager().cleanup()
    assert in_memory(window, other) == [False, True]


def test_what_is_in_use_or_not_saved_stays_in_memory(root, gate, monkeypatch):
    window = Window().load(map_file())
    session = window.session
    Window().load(SINGLE)                                   # this one is on screen
    settle()
    manager()._max_numbers = 0

    def stays():
        manager().cleanup()
        return in_memory(window) == [True]

    idle(window, seconds=50)
    assert stays()                                          # used in the last minute
    with session.in_use():                                  # a request that takes long
        idle(window)
        assert stays()
    session.mva_jobs["a job"] = {"status": "running"}
    idle(window)
    assert stays()
    session.mva_jobs.clear()

    gate.clear()
    window.post("/api/map/analyze", MODEL)
    assert manager().store.flush(30)
    idle(window)
    assert stays()
    gate.set()
    settle()

    def full(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(workspaces, "_write_part", full)
        window.post("/api/background/apply", BACKGROUND)
        settle()
        idle(window)
        assert stays()
        assert "disk is full" in window.entry()["error"]
    window.post("/api/viz/spectrum-plot", {})               # any request tries again
    settle()
    assert window.entry()["error"] is None
    idle(window)
    assert not stays()
    assert window.session.background_subtracted and window.session.map_results


def test_empty_sessions_do_not_pile_up(root):
    """The start of the interface makes them. Those that wait for something are kept."""
    empty, waiting = Window(), Window()
    waiting.request("PUT", f"/api/workspaces/{waiting.id}/ui", json={"page": "/"})
    idle(empty, waiting, seconds=7201)
    manager().cleanup()
    assert in_memory(empty, waiting) == [False, True]


def test_the_list_notices_a_save_in_the_same_tick_of_the_clock(root, monkeypatch):
    """Windows counts the time of a file in steps of up to 16 ms, and tells no inode here."""
    files_in = workspaces._files_in
    monkeypatch.setattr(workspaces, "_files_in", lambda folder: {
        name: SimpleNamespace(st_size=info.st_size, st_mtime_ns=10**18, st_mtime=1e9, st_ino=0)
        for name, info in files_in(folder).items()})
    window, header = Window().load(SINGLE), None
    for low in (311, 312):
        window.post(f"/api/fitting/crop?min_shift={low}&max_shift=480")
        settle()
        before, header = header, (root / window.id / "workspace.json").read_bytes()
        assert manager().store.entries()[window.id]["error"] is None
    assert before != header and len(before) == len(header)


# ---------------------------------------------------------------------------
# Only changes are written
# ---------------------------------------------------------------------------

def test_looking_at_an_analysis_writes_nothing(root):
    window = Window().load(map_file())
    process(window)
    window.map(MODEL)
    results_of(window)
    settle()
    before, modified = tree(root), window.entry()["modified"]
    everything(window)
    restart()
    assert tree(root) == before
    everything(window)                                      # the first look after a restart
    window.request("PUT", f"/api/workspaces/{window.id}/ui", json={})
    restart()
    assert tree(root) == before
    assert window.entry()["modified"] == modified


def test_only_the_changed_parts_are_written_again(root):
    window = Window().load(map_file())
    process(window)
    window.map(MODEL)
    settle()

    def changed(action):
        before = tree(root / window.id)
        action()
        settle()
        return {name.split("-")[0] for name, seen in tree(root / window.id).items() if before.get(name) != seen}

    header = "workspace.json"
    assert changed(lambda: window.post("/api/map/refit-point", {"x": -5, "y": 0, **capped(100.0)})) == {"map", header}
    assert changed(lambda: window.post("/api/data/set-sample", {"x": 0, "y": 0})) == {"state", header}
    assert changed(lambda: window.post("/api/fitting/fit", MODEL)) == {"fit", header}
    assert changed(lambda: window.request("PUT", f"/api/workspaces/{window.id}/ui", json={"a": 1})) == {"ui", header}
    assert changed(lambda: window.request("PATCH", f"/api/workspaces/{window.id}", json={"name": "B"})) == {header}
    assert len(tree(root / window.id)) == 6                 # no old version is left

    def results():
        return sorted(name for name in tree(root / window.id) if name.startswith("result-"))

    # A file for every result, until the spectra or the map it was made of change.
    spectra = features(window)
    assert changed(lambda: run(window, "pca", feature_matrix_id=spectra, n_components=2)) == {"result", header}
    first, = results()
    assert changed(lambda: run(window, "correlation", feature_matrix_id=spectra, targets=[
        {"name": "", "value": "peak1_amp"}])) == {"result", header}
    assert changed(lambda: window.post("/api/map/revert-point?x=-5&y=0")) == {"map", header}
    assert results() == [first]
    assert changed(lambda: window.post("/api/background/apply", {"params": {"method": "None"}})) == {"state", header}
    assert results() == []


def test_the_list_reads_only_new_headers(root, monkeypatch):
    for n in range(3):
        Window().load(SINGLE, f"sample {n}.csv")
    restart()
    window, reads, read = Window(), [], workspaces._read_header
    monkeypatch.setattr(workspaces, "_read_header", lambda folder: reads.append(folder) or read(folder))
    assert len(window.get("/api/workspaces").json()["workspaces"]) == 3
    assert len(reads) == 3
    window.get("/api/workspaces")
    assert len(reads) == 3


def test_half_a_workspace_is_not_listed(root, monkeypatch):
    """Not while it is copied or deleted, and not when that ends while the list is made."""
    window = small_analysis()
    restart()
    other, store, looked_into = Window(), manager().store, []
    read, commit = workspaces._read_header, workspaces._commit

    def list_before(folder, header):
        assert set(store.entries()) == {window.id} and folder not in looked_into
        commit(folder, header)

    def delete_before(folder):
        store.delete(folder.name)
        return read(folder)

    monkeypatch.setattr(workspaces, "_read_header", lambda folder: looked_into.append(folder) or read(folder))
    monkeypatch.setattr(workspaces, "_commit", list_before)
    other.post(f"/api/workspaces/{window.id}/duplicate")
    monkeypatch.setattr(workspaces, "_read_header", delete_before)      # only the header of the copy is new
    assert set(store.entries()) == {window.id}


# ---------------------------------------------------------------------------
# The routes
# ---------------------------------------------------------------------------

FIELDS = {"id", "name", "named_by_user", "file", "data_mode", "num_spectra", "grid", "has_background", "has_crop",
          "has_fit", "has_map", "has_multivariate", "num_peaks", "preview", "created", "modified", "size", "loaded", "job", "error"}


def test_the_list(root):
    window = Window()
    assert window.get("/api/workspaces").json() == {
        "enabled": True, "folder": str(root), "error": None, "total_size": 0, "workspaces": []}     # it is empty
    first, second = window.load(map_file(), "layer.v2.csv"), Window().load(SINGLE, "sample 2.csv")
    settle()
    answer = first.get("/api/workspaces").json()
    assert [entry["id"] for entry in answer["workspaces"]] == [second.id, first.id]
    entry = answer["workspaces"][1]
    assert set(entry) == FIELDS
    assert {name: entry[name] for name in FIELDS - {"id", "created", "modified", "size", "preview"}} == {
        "name": "layer.v2", "named_by_user": False, "file": "layer.v2.csv", "data_mode": "map", "num_spectra": 15,
        "grid": [5, 3], "has_background": False, "has_crop": False, "has_fit": False, "has_map": False,
        "has_multivariate": False, "num_peaks": 0, "loaded": True, "job": None, "error": None}
    assert entry["preview"]["map"]["columns"] == 5 and answer["workspaces"][0]["preview"]["map"] is None
    assert entry["size"] == sum(size for _time, size in tree(root / first.id).values())
    assert answer["total_size"] == sum(entry["size"] for entry in answer["workspaces"])
    assert entry["created"] <= entry["modified"] and entry["modified"].endswith("+00:00")

    first.post("/api/fitting/fit", MODEL)
    settle()
    changed = first.get("/api/workspaces").json()["workspaces"]
    assert [entry["id"] for entry in changed] == [first.id, second.id]
    assert changed[0]["has_fit"] and changed[0]["num_peaks"] == 2
    run(first, "pca", feature_matrix_id=features(first), n_components=2)
    settle()
    changed = first.get("/api/workspaces").json()["workspaces"]
    assert changed[0]["has_multivariate"] and changed[0]["modified"] > entry["modified"]
    restart()
    after = first.get("/api/workspaces").json()["workspaces"]       # brings the first one back
    assert after == [changed[0], {**changed[1], "loaded": False}]


def test_the_list_counts_the_peaks_of_the_map(root):
    window = Window().load(map_file())
    window.map(MODEL)
    assert window.entry()["num_peaks"] == 2
    window.post("/api/fitting/fit", {"num_peaks": 1, "peaks": MODEL["peaks"][:1]})      # to try something out
    assert window.entry()["num_peaks"] == 2


def test_names(root):
    window, other = Window().load(SINGLE, "sample 1.csv"), Window()
    settle()
    created, modified = (window.entry()[name] for name in ("created", "modified"))
    url = f"/api/workspaces/{window.id}"
    answer = other.request("PATCH", url, json={"name": "  Before the annealing µ "}).json()
    settle()
    assert {**answer, "size": 0} == {**window.entry(), "size": 0}
    assert (answer["name"], answer["named_by_user"]) == ("Before the annealing µ", True)
    restart()
    assert (other.entry(window.id)["name"], other.entry(window.id)["loaded"]) == ("Before the annealing µ", False)
    answer = other.request("PATCH", url, json={"name": " "}).json()
    assert (answer["name"], answer["named_by_user"]) == ("sample 1", False)
    restart()
    entry = other.entry(window.id)
    assert (entry["name"], entry["created"], entry["modified"]) == ("sample 1", created, modified)


def test_half_an_emoji_does_not_take_the_list_away(root):
    """JavaScript can cut a text in the middle of a character, and UTF-8 cannot write the half."""
    window, half = Window().load(SINGLE), "MoS2 \ud83d"
    url = f"/api/workspaces/{window.id}"
    window.http.headers["Content-Type"] = "application/json"
    window.request("PUT", f"{url}/ui", content=json.dumps({"title": half}))
    window.request("PATCH", url, content=json.dumps({"name": half}))
    restart()
    assert window.get(f"{url}/ui").json() == {"title": half}
    assert window.entry()["name"] == half


def test_new_workspace_with_a_name(root):
    window = Window(Window().post("/api/workspaces", {"name": "Annealed"}).json()["id"])
    assert window.entry() is None
    window.load(SINGLE)
    restart()
    assert (window.entry()["name"], window.entry()["named_by_user"]) == ("Annealed", True)


def test_a_copy_is_independent(root):
    window = Window().load(map_file())
    process(window)
    window.map(MODEL)
    of_spectra, of_map = results_of(window)                 # not saved yet: the copy must have them
    copy = Window(window.post(f"/api/workspaces/{window.id}/duplicate").json()["id"])
    entry = window.entry(copy.id)
    assert (entry["name"], entry["named_by_user"], entry["loaded"]) == ("sample 1 (copy)", True, False)
    same = {name for name in picture(window.session) if name not in ("name", "created", "modified")}
    original, copied = picture(window.session), picture(copy.session)
    assert all(original[name] == copied[name] for name in same) and "results" in same

    copy.post("/api/map/refit-point", {"x": -5, "y": 0, **capped(100.0)})
    assert [each.get("/api/data/info").json()["mva_results"] for each in (window, copy)] == [of_spectra + of_map, of_spectra]
    window.request("DELETE", f"/api/workspaces/{window.id}")
    restart()
    assert list(copy.session.refitted_points) == [5]
    assert os.listdir(root) == [copy.id]

    again = Window(copy.post(f"/api/workspaces/{copy.id}/duplicate").json()["id"])
    restart()
    third = Window().post(f"/api/workspaces/{again.id}/duplicate").json()["id"]     # not in memory
    assert Window(third).session.map_results.keys() == copy.session.map_results.keys()
    Window().post(f"/api/workspaces/{Window().id}/duplicate", status=400)


def test_a_copy_of_what_is_being_deleted(root, monkeypatch):
    """The click on "Make a copy" and the one on "Delete" of another window, at the same moment."""
    window = Window().load(SINGLE)
    settle()
    duplicate = manager().store.duplicate
    def deleted_first(workspace_id, session):
        manager().delete_session(workspace_id)
        return duplicate(workspace_id, session)
    monkeypatch.setattr(manager().store, "duplicate", deleted_first)
    answer = Window().request("POST", f"/api/workspaces/{window.id}/duplicate", status=404)
    assert answer.json()["detail"] == routes_workspaces._unknown().detail
    assert os.listdir(root) == []


def test_every_copy_has_a_name_of_its_own(root):
    window = Window().load(SINGLE)
    def copy(workspace_id):
        made = window.post(f"/api/workspaces/{workspace_id}/duplicate").json()["id"]
        return made, window.entry(made)["name"]
    window.request("PATCH", f"/api/workspaces/{window.id}", json={"name": "Film (copy of Ann)"})
    first, name = copy(window.id)
    assert name == "Film (copy of Ann) (copy)"
    assert [copy(window.id)[1], copy(first)[1]] == ["Film (copy of Ann) (copy 2)", "Film (copy of Ann) (copy 3)"]
    window.request("DELETE", f"/api/workspaces/{first}")
    assert copy(window.id)[1] == "Film (copy of Ann) (copy)"


def test_state_of_the_interface(root):
    window, other = Window(), Window()
    url = f"/api/workspaces/{window.id}/ui"
    assert other.get(url).json() == {}
    peaks = {"peaks": [{"position": 384.0, "limits": None}], "µ": 1}
    assert other.request("PUT", url, json={"app": peaks, "page": "/"}).json() == {"success": True}
    window.load(SINGLE)
    settle()
    modified = window.entry()["modified"]
    other.request("PUT", url, json={"page": "/fit"})
    assert other.get(url).json() == {"app": peaks, "page": "/fit"}
    restart()
    assert other.get(url).json() == {"app": peaks, "page": "/fit"}
    assert window.entry()["modified"] == modified           # a look at another page
    before = tree(root)
    other.request("PUT", url, json={"app": peaks})
    settle()
    assert tree(root) == before
    other.request("PUT", url, json={"app": {"peaks": []}})  # typing them is work
    settle()
    assert window.entry()["modified"] > modified


@pytest.mark.parametrize("workspace_id", [UNKNOWN, UNKNOWN.upper(), UNKNOWN.replace("-", ""), "..", "%2e%2e",
                                          "..%2f..%2fsecret", "workspace.json", "{" + UNKNOWN + "}"])
def test_unknown_ids(root, workspace_id):
    window = small_analysis()
    secret = root.parent / "secret"
    secret.mkdir()
    before = tree(root.parent)
    for method, url, body in (("GET", "/ui", None), ("PUT", "/ui", {}), ("PATCH", "", {"name": "x"}),
                              ("POST", "/duplicate", None), ("DELETE", "", None)):
        reply = window.request(method, f"/api/workspaces/{workspace_id}{url}", json=body, status=None)
        assert reply.status_code in (404, 405) and reply.json()["detail"]
    settle()
    assert tree(root.parent) == before and secret.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="links need special rights")
def test_a_link_is_not_followed(root, tmp_path):
    window = small_analysis()
    restart()
    outside = tmp_path / "outside"
    shutil.move(root / window.id, outside)
    (root / window.id).symlink_to(outside, target_is_directory=True)
    assert window.entry() is None
    Window().request("DELETE", f"/api/workspaces/{window.id}", status=404)
    assert len(list(outside.iterdir())) == 4


def test_deleting_the_workspace_on_screen(root):
    window = small_analysis()
    window.request("DELETE", f"/api/workspaces/{window.id}")
    settle()
    assert os.listdir(root) == []
    assert window.get("/api/data/info").headers["X-Session-Lost"] == "1"
    empty = Window()
    empty.request("DELETE", f"/api/workspaces/{empty.id}")
    empty.request("DELETE", f"/api/workspaces/{empty.id}", status=404)


# ---------------------------------------------------------------------------
# Another file in the same workspace
# ---------------------------------------------------------------------------

def load_nothing(window):
    window.request("POST", "/api/data/upload", files={"file": ("notes.txt", b"nothing")}, status=400)


replaced = pytest.mark.parametrize("replace", [
    lambda window: window.load(COLLECTION, "other.csv"), load_nothing,
], ids=["another file", "a file that cannot be read"])


@replaced
def test_work_on_the_old_file_is_kept_as_a_workspace_of_its_own(root, replace):
    window = Window().load(COLLECTION)
    process(window)
    run(window, "pca", feature_matrix_id=features(window), n_components=1)
    window.request("PATCH", f"/api/workspaces/{window.id}", json={"name": "Annealed"})
    settle()
    old = picture(window.session)
    replace(window)
    restart()
    (kept,) = [name for name in os.listdir(root) if name != window.id]
    assert picture(manager().get_session(kept)) == old
    entry = window.entry()
    if entry is not None:
        assert (entry["name"], entry["named_by_user"], entry["has_fit"]) == ("other", False, False)
        assert entry["created"] > old["created"][1]


@replaced
def test_work_that_is_not_on_the_disk_yet_is_kept_too(root, by_hand, replace):
    window = Window().load(COLLECTION)
    settle()
    by_hand()                                               # the disk is still busy with something else
    process(window)
    run(window, "pca", feature_matrix_id=features(window), n_components=1)
    old = picture(window.session)
    replace(window)
    manager().store.save(window.session)
    (kept,) = [name for name in os.listdir(root) if name != window.id]
    end()
    assert differences(old, picture(manager().get_session(kept))) == ["modified"]


def test_a_file_that_was_only_loaded_is_kept_as_well(root):
    window = Window().load(SINGLE, "first.csv")
    window.load(COLLECTION, "second.csv")                   # at once: the first one is not on the disk yet
    load_nothing(window)
    restart()
    kept = Window().get("/api/workspaces").json()["workspaces"]
    assert sorted((entry["file"], entry["num_spectra"]) for entry in kept) == [("first.csv", 1), ("second.csv", 3)]


# ---------------------------------------------------------------------------
# With and without a place to save
# ---------------------------------------------------------------------------

def test_shared_server_saves_nothing_and_shows_nobody_the_others(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NITIDA_DATA_DIR", raising=False)
    monkeypatch.delattr(builtins, sessions._SINGLETON_KEY)
    window = Window().load(SINGLE)
    window.post("/api/fitting/fit", MODEL)
    assert manager().store is None
    assert window.get("/api/workspaces").json() == {
        "enabled": False, "folder": None, "error": None, "total_size": 0, "workspaces": []}
    for method, url, body in (("GET", "/ui", None), ("PUT", "/ui", {}), ("PATCH", "", {"name": "x"}),
                              ("POST", "/duplicate", None), ("DELETE", "", None)):
        assert window.request(method, f"/api/workspaces/{window.id}{url}", json=body, status=404).json()["detail"]
    assert window.get("/api/fitting/results").json()["stale"] is False
    manager().flush()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("platform, variables, expected", [
    ("darwin", {}, "Library/Application Support/one.nitida"),
    ("win32", {"LOCALAPPDATA": "/home/u/Local"}, "Local/one.nitida"),
    ("linux", {"XDG_DATA_HOME": "/home/u/data"}, "data/one.nitida"),
    ("linux", {}, ".local/share/one.nitida"),
])
def test_folder_of_the_desktop_program(monkeypatch, platform, variables, expected):
    for name in ("NITIDA_DATA_DIR", "LOCALAPPDATA", "XDG_DATA_HOME"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {"SPECTRA_BUNDLED": "1", **variables}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(Path, "home", lambda: Path("/home/u"))
    monkeypatch.setattr(sys, "platform", platform)
    assert workspaces.data_folder() == Path("/home/u") / expected
    monkeypatch.setenv("SPECTRA_BUNDLED", "0")
    assert workspaces.data_folder() is None


def test_ending_the_program_saves_everything(root, monkeypatch):
    """Also what could not be saved before, and when the terminal it was started from is closed."""
    window = small_analysis()
    write = workspaces._write_part

    def closed(*_args):
        raise BrokenPipeError

    monkeypatch.setattr(workspaces, "_write_part", lambda *_args: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    window.post("/api/background/apply", BACKGROUND)
    settle()
    assert window.session.save_error
    monkeypatch.setattr(workspaces, "_write_part", write)
    with pytest.raises(BrokenPipeError), TestClient(app):
        monkeypatch.setattr(main, "print", closed, raising=False)
    end()
    assert window.session.background_subtracted


def test_ending_the_program_stops_its_maps(root, gate):
    """Their threads would go on to the last pixel, and the window cannot close before that."""
    window = Window().load(map_file())
    gate.clear()
    window.post("/api/map/analyze", MODEL)
    with TestClient(app):
        pass
    assert window.session.map_job.stop


def test_desktop_program_answers_only_to_its_own_name(tmp_path):
    """A web page can point its own name to this computer; it must not get the list."""
    script = """
import main
from fastapi.testclient import TestClient
http = TestClient(main.app)
for host in ("127.0.0.1:8000", "localhost:8000", "evil.example", "127.0.0.1.evil.example:8000"):
    reply = http.get("/api/workspaces", headers={"Host": host})
    print(host, reply.status_code, "x-session-id" in reply.headers)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                          cwd=Path(main.__file__).parent,
                          env={**os.environ, "SPECTRA_BUNDLED": "1", "NITIDA_DATA_DIR": str(tmp_path)})
    assert done.stdout.splitlines()[-4:] == [
        "127.0.0.1:8000 200 True", "localhost:8000 200 True",
        "evil.example 400 False", "127.0.0.1.evil.example:8000 400 False"], done.stderr


def test_page_of_a_web_site_leaves_no_workspace_behind(root, monkeypatch):
    """A browser lets any page send a file to this computer: it only keeps the answer from it."""
    monkeypatch.setattr(main, "BUNDLED", True)
    http = TestClient(app, base_url="http://127.0.0.1:8000")
    own = ["tauri://localhost", "http://tauri.localhost", "http://127.0.0.1:8000", None]
    for origin in ["https://evil.example", "null", *own]:
        reply = http.post("/api/data/upload", files={"file": ("a.csv", SINGLE)}, data={"data_format": "Auto"},
                          headers={"Origin": origin} if origin else {})
        assert reply.status_code == (200 if origin in own else 403), origin
    settle()
    assert len(os.listdir(root)) == len(own)


def test_a_question_about_cors_makes_no_session(root):
    http = TestClient(app)
    manager()
    http.options("/api/data/info", headers={"Origin": "tauri://localhost", "Access-Control-Request-Method": "GET"})
    assert manager()._sessions == {}
