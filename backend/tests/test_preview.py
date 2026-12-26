"""The small picture of an analysis on the start page: right, small, and never in the way of a save."""
import json

import numpy as np
import pandas as pd
import pytest

from services import preview
from services.session import SessionData
from services.workspaces import WorkspaceStore

SHIFT = np.linspace(100.0, 1100.0, 1001)


def session_of(intensity, columns, mode="map", pixels=None):
    """``intensity``: one spectrum per pixel, the first row is the one with the lowest y."""
    session, intensity = SessionData("0d7c1a52-0d5c-4e0b-9d3e-0f4d1c2b3a49"), np.asarray(intensity, dtype=float)
    numbers = np.arange(len(intensity)) if pixels is None else np.asarray(pixels)
    session.data = pd.DataFrame({
        "x": np.repeat(numbers % columns, len(SHIFT)) * 2.0, "y": np.repeat(numbers // columns, len(SHIFT)) * 2.0,
        "Raman_shift": np.tile(SHIFT, len(numbers)), "Intensity": intensity.ravel()})
    session.data_mode = mode
    return session


def band(position, height, width=6.0):
    return height / (1.0 + ((SHIFT - position) / (0.5 * width)) ** 2)


def levels(text):
    return np.frombuffer(bytes.fromhex(text), dtype=np.uint8).astype(int)


def test_the_map_is_seen_from_above():
    """Six pixels, the brightest at the top right, one never measured."""
    session = session_of([np.full(len(SHIFT), height) for height in (1, 2, 3, 4, 6)], 3, pixels=[0, 1, 2, 3, 5])
    picture = preview.preview_of(session)["map"]
    cells = levels(picture["cells"]).reshape(-1, picture["columns"])
    assert cells.shape == (2, 3)
    assert cells[0, 1] == 0 and cells[0, 2] == 255 and cells[1, 0] == 1
    assert list(np.argsort(cells[1])) == [0, 1, 2]


@pytest.mark.parametrize("columns, rows, cells", [(100, 60, (25, 15)), (33, 2, (17, 1)), (7, 40, (4, 20)), (32, 32, (32, 32))])
def test_a_large_map_becomes_a_small_picture(columns, rows, cells):
    """The mean of the pixels under every cell: the bright right half stays the right half."""
    height = np.where(np.arange(columns * rows) % columns < columns / 2, 100.0, 900.0)
    session = session_of(np.repeat(height[:, None], len(SHIFT), axis=1), columns)
    picture = preview.preview_of(session)
    table = levels(picture["map"]["cells"]).reshape(-1, picture["map"]["columns"])
    assert table.shape == cells[::-1]
    assert (table[:, 0] == 1).all() and (table[:, -1] == 255).all()
    assert len(json.dumps(picture)) < 2500


def test_one_pixel_hit_by_a_cosmic_ray_does_not_hide_the_others():
    heights = np.linspace(100.0, 200.0, 100)
    heights[50] = 1e6
    cells = levels(preview.preview_of(session_of(np.repeat(heights[:, None], len(SHIFT), axis=1), 10))["map"]["cells"])
    assert len(set(cells)) > 80


def test_after_the_analysis_the_map_shows_the_strongest_peak():
    session = session_of([np.full(len(SHIFT), height) for height in (1, 2, 3, 4)], 2)
    before = preview.preview_of(session)
    table = lambda *rows: pd.DataFrame(rows, index=[0.0, 2.0], columns=[0.0, 2.0])  # noqa: E731
    session.map_results = {"peak1_amp": table([1.0, 2.0], [3.0, 4.0]), "peak2_amp": table([90.0, 80.0], [np.nan, 10.0]),
                           "peak2_pos": table([400.0, 400.0], [400.0, 400.0])}
    session.map_results_version += 1
    after = preview.preview_of(session)
    assert before["map"] != after["map"]
    assert list(levels(after["map"]["cells"])[:2]) == [0, 1] and list(np.argsort(levels(after["map"]["cells"])[2:])) == [1, 0]


def test_the_spectrum_is_the_one_on_the_pages():
    """With everything that was done to it: a narrow peak stays, a cosmic ray does not."""
    spectrum = band(300.0, 50.0) + band(800.0, 100.0, width=2.0) + 1e-3 * (SHIFT - 100.0) ** 2
    spectrum[500] += 1e5
    session = session_of([spectrum], 1, mode="single")
    raw = levels(preview.preview_of(session)["spectrum"])
    assert len(raw) == preview.POINTS and preview.preview_of(session)["map"] is None
    assert raw.argmax() == len(raw) - 1                                     # the background is the highest

    session.background_params = {**session.background_params, "method": "SNIP", "iterations": 30, "window_size": 40}
    session.background_subtracted = True
    subtracted = levels(preview.preview_of(session)["spectrum"])
    assert subtracted.argmax() == int((800.0 - 100.0) / 1000.0 * preview.POINTS)

    session.crop_min, session.crop_max = 250.0, 350.0
    cropped = levels(preview.preview_of(session)["spectrum"])
    assert abs(cropped.argmax() - len(cropped) / 2) <= 1

    session.background_params = {"method": "no such background"}             # the pages say what is wrong with it
    assert preview.preview_of(session)["spectrum"]


def test_it_is_made_again_only_when_it_would_look_different(monkeypatch):
    session, made = session_of(np.random.default_rng(1).random((4, len(SHIFT))), 2), []
    draw = preview._map
    monkeypatch.setattr(preview, "_map", lambda s: made.append(1) or draw(s))
    changes = [lambda: None, lambda: setattr(session, "custom_sample_coords", (0.0, 2.0)),
               lambda: setattr(session, "cosmic_ray_removal", False), lambda: setattr(session, "crop_min", 200.0),
               lambda: setattr(session, "crop_max", 900.0), lambda: setattr(session, "map_results_version", 1),
               lambda: setattr(session, "data", session.data.copy())]
    counts = []
    for change in changes:
        change()
        first, second = preview.preview_of(session), preview.preview_of(session)
        assert first == second
        counts.append(len(made))
    assert counts == [1, 2, 3, 3, 4, 5, 6]                                  # half a crop is none


@pytest.mark.parametrize("values", [np.zeros((4, 1001)), np.full((4, 1001), np.nan), np.full((4, 1001), np.inf)],
                         ids=["zeros", "nan", "infinite"])
def test_an_analysis_is_saved_with_or_without_a_picture(tmp_path, values):
    store, session = WorkspaceStore(tmp_path), session_of(values, 2)
    session.store = store
    store.save(session)
    assert session.save_error is None
    entry = store.entries()[session.id]
    assert entry["error"] is None and entry["num_spectra"] == 4


def test_a_failing_picture_does_not_stop_the_save(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, "_spectrum", lambda *_: 1 / 0)
    store, session = WorkspaceStore(tmp_path), session_of(np.ones((4, len(SHIFT))), 2)
    session.store = store
    store.save(session)
    assert session.save_error is None and store.entries()[session.id]["preview"] is None
    other = SessionData(session.id, store)
    assert store.load(other) and other.preview == (None, None)
