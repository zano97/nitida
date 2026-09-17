"""Cosmic-ray removal sees the RAW spectrum on every processing path.

The map workers, the spectrum plots and MVA remove cosmic rays first, then subtract the
background, then crop. The single-spectrum fit, the map "refit point" dialog and the fit
figure used to do background -> crop -> cosmic rays instead. Judged against a
background-distorted (possibly zero-clipped) and cropped spectrum, a real ray survived and
was fitted as a Raman band, and a clipped band top could be taken for a ray; the same pixel
also gave a different answer in the map than in the Fit page.

These tests pin the order independently of the removal algorithm: they record what
`remove_cosmic_rays` receives.
"""
import numpy as np
import pytest

import api.routes_fitting as routes_fitting
import api.routes_map as routes_map
from services.session import session_manager


def _upload(client, fixtures_dir):
    with (fixtures_dir / "small_map_standard.txt").open("rb") as f:
        r = client.post("/api/data/upload", files={"file": ("small.txt", f, "text/plain")},
                        data={"data_format": "Standard"})
    assert r.status_code == 200, r.text


@pytest.fixture()
def recorder(monkeypatch):
    """Replace remove_cosmic_rays in every route module with a pass-through recorder."""
    calls = []

    def record(raman_shift, intensity, *a, **k):
        calls.append((np.array(raman_shift, dtype=float), np.array(intensity, dtype=float)))
        return raman_shift, intensity

    monkeypatch.setattr(routes_fitting, "remove_cosmic_rays", record)
    monkeypatch.setattr(routes_map, "remove_cosmic_rays", record)
    return calls


@pytest.fixture()
def processed_client(client, fixtures_dir):
    """A map with a background subtraction and a narrow crop applied."""
    _upload(client, fixtures_dir)
    r = client.post("/api/background/apply", json={"params": {"method": "polynomial", "degree": 3}})
    assert r.status_code == 200, r.text
    session = session_manager.get_session(client.session_id)
    rs = np.sort(session.data["Raman_shift"].unique())
    lo, hi = float(rs[len(rs) // 4]), float(rs[3 * len(rs) // 4])
    r = client.post("/api/fitting/crop", params={"min_shift": lo, "max_shift": hi})
    assert r.status_code == 200, r.text
    return client, session, (lo, hi)


def _raw_at(session, x, y):
    pt = session.data[(session.data.x == x) & (session.data.y == y)].sort_values("Raman_shift")
    return pt.Raman_shift.to_numpy(float), pt.Intensity.to_numpy(float)


def test_working_spectrum_removes_rays_before_background_and_crop(processed_client, recorder):
    client, session, (lo, hi) = processed_client
    point, (cx, cy) = routes_fitting._select_working_point(session)
    raw_rs, raw_int = _raw_at(session, cx, cy)

    rs, intensity = routes_fitting._get_working_spectrum(session)

    assert len(recorder) == 1
    seen_rs, seen_int = recorder[0]
    assert np.array_equal(seen_rs, raw_rs), "cosmic-ray removal must see the full, uncropped axis"
    assert np.array_equal(seen_int, raw_int), "cosmic-ray removal must see raw intensities"
    # …and the result is still background-subtracted and cropped.
    assert rs.min() >= lo and rs.max() <= hi and len(rs) < len(raw_rs)
    assert not np.allclose(intensity, raw_int[(raw_rs >= lo) & (raw_rs <= hi)])


def test_refit_point_removes_rays_before_background_and_crop(processed_client, recorder):
    client, session, _ = processed_client
    x, y = float(session.data.x.iloc[0]), float(session.data.y.iloc[0])
    raw_rs, raw_int = _raw_at(session, x, y)
    r = client.post("/api/map/refit-point", json={"x": x, "y": y, "num_peaks": 1, "method": "curve_fit"})
    assert recorder, f"remove_cosmic_rays was not called (HTTP {r.status_code}: {r.text[:200]})"
    seen_rs, seen_int = recorder[0]
    assert np.array_equal(seen_rs, raw_rs)
    assert np.array_equal(seen_int, raw_int)


def test_fit_figure_background_comes_from_the_same_despiked_spectrum(processed_client, recorder):
    """The overlaid background must be the one the fit used: computed on the despiked raw
    spectrum, not on the raw one (a removed ray would otherwise reappear in the overlay)."""
    client, session, _ = processed_client
    point, (cx, cy) = routes_fitting._select_working_point(session)
    raw_rs, raw_int = _raw_at(session, cx, cy)
    from api.routes_visualization import _raw_fit_spectrum

    rs, intensity = _raw_fit_spectrum(session)
    assert recorder, "the fit figure must use the despiked spectrum"
    assert np.array_equal(recorder[-1][1], raw_int)
    assert np.array_equal(rs, raw_rs)


def test_cosmic_ray_removal_can_still_be_switched_off(processed_client, recorder):
    client, session, _ = processed_client
    session.cosmic_ray_removal = False
    routes_fitting._get_working_spectrum(session)
    assert recorder == []
