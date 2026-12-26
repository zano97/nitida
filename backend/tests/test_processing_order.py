"""Cosmic-ray removal sees the RAW spectrum on every processing path.

Rays are judged on the raw data, then the background is subtracted on the full range, then
the crop. The single-spectrum fit, the refit of a pixel and the fit figure once did
background -> crop -> cosmic rays instead: judged against a background-distorted (possibly
zero-clipped) and cropped spectrum, a real ray survived and was fitted as a Raman band, and
the same pixel gave a different answer in the map than on the Fit page. All of them now go
through ``core.preprocess``.

These tests pin the order independently of the removal algorithm: they record what
`remove_cosmic_rays` receives.
"""
import time

import numpy as np
import pytest

import core.preprocess as preprocess
from core.background import subtract_background
from services.session import session_manager

PEAKS = [{"position": 1350, "width": 30}, {"position": 1580, "width": 30}]


def _upload(client, fixtures_dir):
    with (fixtures_dir / "small_map_standard.txt").open("rb") as f:
        r = client.post("/api/data/upload", files={"file": ("small.txt", f, "text/plain")},
                        data={"data_format": "Standard"})
    assert r.status_code == 200, r.text


@pytest.fixture()
def recorder(monkeypatch):
    """Replace remove_cosmic_rays with a recorder that returns what it received + 1."""
    calls = []

    def record(raman_shift, intensity, *a, **k):
        calls.append((np.array(raman_shift, dtype=float), np.array(intensity, dtype=float)))
        return raman_shift, intensity + 1.0

    monkeypatch.setattr(preprocess, "remove_cosmic_rays", record)
    return calls


@pytest.fixture()
def processed_client(client, fixtures_dir):
    """A map with a background subtraction and a crop applied."""
    _upload(client, fixtures_dir)
    r = client.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 3}})
    assert r.status_code == 200, r.text
    r = client.post("/api/fitting/crop", params={"min_shift": 1250, "max_shift": 1690})
    assert r.status_code == 200, r.text
    return client, session_manager.get_session(client.session_id), (1250.0, 1690.0)


def _raw_at(session, x, y):
    pt = session.data[(session.data.x == x) & (session.data.y == y)].sort_values("Raman_shift")
    return pt.Raman_shift.to_numpy(float), pt.Intensity.to_numpy(float)


def _expected(session, x, y, crop):
    """Raw -> (recorded) rays -> background on the full axis -> crop."""
    axis, raw = _raw_at(session, x, y)
    background, corrected = subtract_background(axis, raw + 1.0, method="polynomial", degree=3)
    mask = (axis >= crop[0]) & (axis <= crop[1])
    assert 0 < mask.sum() < len(axis)
    return axis[mask], corrected[mask], background[mask]


def test_the_fit_removes_rays_before_background_and_crop(processed_client, recorder):
    client, session, crop = processed_client
    r = client.post("/api/fitting/fit", json={"num_peaks": 2, "peaks": PEAKS})
    assert r.status_code == 200, r.text
    x, y = r.json()["fit_context"]["sample_coords"]
    raw_axis, raw = _raw_at(session, x, y)
    assert len(recorder) == 1
    assert np.array_equal(recorder[0][0], raw_axis), "the full, uncropped axis"
    assert np.array_equal(recorder[0][1], raw), "the raw intensities"
    axis, corrected, background = _expected(session, x, y, crop)
    np.testing.assert_array_equal(r.json()["raman_shift"], axis)
    np.testing.assert_allclose(r.json()["intensity"], corrected, rtol=0, atol=1e-9)

    # The figure draws that very spectrum and that very background, nothing recomputed.
    figure = client.post("/api/viz/fit-plot", json={}).json()
    traces = {t["meta"]["role"]: t for t in figure["data"] if t.get("meta")}
    np.testing.assert_allclose(traces["background"]["y"], background, atol=1e-9)
    np.testing.assert_allclose(traces["data"]["y"], background + corrected, atol=1e-9)
    assert len(recorder) == 1


def test_refit_point_removes_rays_before_background_and_crop(processed_client, recorder):
    client, session, crop = processed_client
    x, y = float(session.data.x.iloc[0]), float(session.data.y.iloc[0])
    r = client.post("/api/map/refit-point",
                    json={"x": x, "y": y, "num_peaks": 2, "method": "curve_fit", "peaks": PEAKS})
    assert r.status_code == 200, r.text
    assert np.array_equal(recorder[0][1], _raw_at(session, x, y)[1])
    axis, corrected, _background = _expected(session, x, y, crop)
    np.testing.assert_array_equal(r.json()["raman_shift"], axis)
    np.testing.assert_allclose(r.json()["intensity"], corrected, atol=1e-9)


def test_the_map_removes_rays_before_background_and_crop(processed_client, recorder):
    client, session, _crop = processed_client
    job = client.post("/api/map/analyze", json={"num_peaks": 2, "peaks": PEAKS}).json()["job_id"]
    while client.get("/api/map/status").json()["status"] == "running":
        time.sleep(0.02)
    assert client.get("/api/map/status").json()["status"] == "completed"
    raw = {tuple(_raw_at(session, x, y)[1]) for x, y in session.data[["x", "y"]].drop_duplicates().to_numpy()}
    assert {tuple(seen) for _axis, seen in recorder} == raw


def test_cosmic_ray_removal_can_still_be_switched_off(processed_client, recorder):
    client, session, _ = processed_client
    session.cosmic_ray_removal = False
    assert client.post("/api/fitting/fit", json={"num_peaks": 2, "peaks": PEAKS}).status_code == 200
    assert recorder == []


def test_a_crop_without_data_points_is_refused_at_once(processed_client):
    """It used to be stored, and only the next plot said that something was wrong."""
    client, session, crop = processed_client
    for low, high in ((3000, 3100), (1250.01, 1250.02)):
        r = client.post("/api/fitting/crop", params={"min_shift": low, "max_shift": high})
        assert r.status_code == 400 and "No data points" in r.json()["detail"], r.text
    assert (session.crop_min, session.crop_max) == crop


def test_the_preview_compares_with_the_spectrum_of_the_file(processed_client, recorder):
    """Not with one without cosmic rays: a removed ray must be seen in the picture of what is done."""
    client, session, _ = processed_client
    shift, intensity = session.spectra.spectrum(session.working_pixel())
    for cosmic_rays in (True, False):
        reply = client.post("/api/background/preview", json={
            "params": {"method": "None"}, "excluded_regions": [], "cosmic_ray_removal": cosmic_rays}).json()
        assert reply["raman_shift"] == shift.tolist()
        assert reply["original"] == intensity.tolist()
        assert reply["subtracted"] == (intensity + cosmic_rays).tolist()
