"""
Finding the peaks of a spectrum, and drawing where a fit would start, through the API.
A customer: "auto-detect stops working once a fit has been made".
"""
import numpy as np
import pytest

SHIFT = np.arange(1000.0, 1900.0)
BANDS = [(1200.0, 30.0, 300.0), (1350.0, 40.0, 500.0), (1580.0, 25.0, 800.0), (1700.0, 20.0, 150.0)]
CENTRES = [centre for centre, _fwhm, _height in BANDS]
BASELINE = 100.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def lorentzian(centre, fwhm, height=1.0):
    return height / (1.0 + ((SHIFT - centre) / (0.5 * fwhm)) ** 2)


def spectrum(bands=BANDS, extra=0.0):
    noise = np.random.default_rng(5).normal(0.0, 3.0, len(SHIFT))
    return np.round(BASELINE + extra + noise + sum(lorentzian(*band) for band in bands), 3)


def load(client, values):
    content = "\r\n".join(["Frame 1 (Position: 0;0;0)"] + [f"{a};{b}" for a, b in zip(SHIFT, values)]).encode()
    ok(client.post("/api/data/upload", files={"file": ("spectrum.csv", content)}, data={"data_format": "Auto"}))


def ok(reply):
    assert reply.status_code == 200, reply.text
    return reply.json()


def subtract(client, method, **params):
    ok(client.post("/api/background/apply", json={
        "params": {"method": method, "non_negative": False, **params},
        "excluded_regions": [], "cosmic_ray_removal": False}))


def detect(client, **body):
    return ok(client.post("/api/fitting/detect", json=body))["peaks"]


def positions(peaks):
    return [peak["position"] for peak in peaks]


def model(*peaks, **more):
    """A request with peaks given as (position, FWHM)."""
    return {"num_peaks": len(peaks), "peaks": [{"position": p, "width": w} for p, w in peaks], **more}


def preview(client, body):
    reply = ok(client.post("/api/fitting/preview", json=body))
    return {name: None if values is None else np.array(values) for name, values in reply.items()}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def test_detection_finds_the_bands_as_they_are(client):
    load(client, spectrum())
    found = detect(client)
    assert positions(found) == pytest.approx(CENTRES, abs=1.0)
    assert [peak["width"] for peak in found] == pytest.approx([band[1] for band in BANDS], rel=0.1)
    assert [peak["height"] for peak in found] == pytest.approx([band[2] for band in BANDS], rel=0.05)


def test_detection_gives_the_same_after_a_fit(client):
    load(client, spectrum())
    before = detect(client)
    ok(client.post("/api/fitting/fit", json=model((1350.0, 40.0))))
    assert detect(client) == before


@pytest.mark.parametrize("count, expected", [
    (1, [1580.0]), (2, [1350.0, 1580.0]), (3, [1200.0, 1350.0, 1580.0]), (4, CENTRES),
])
def test_detection_of_an_exact_number_takes_the_strongest(client, count, expected):
    load(client, spectrum())
    assert positions(detect(client, num_peaks=count)) == pytest.approx(expected, abs=1.0)


def test_detection_of_more_peaks_than_there_are_still_gives_that_number(client):
    load(client, spectrum())
    found = positions(detect(client, num_peaks=7))
    assert len(found) == 7
    assert all(min(abs(np.array(found) - centre)) < 1.0 for centre in CENTRES)


def test_detection_leaves_out_what_is_lower_than_asked(client):
    load(client, spectrum())
    assert positions(detect(client, prominence=0.5)) == pytest.approx([1350.0, 1580.0], abs=1.0)


NARROW_AND_WIDE = [(1200.0, 8.0, 500.0), (1600.0, 40.0, 500.0)]


@pytest.mark.parametrize("points", range(1, 13))
def test_detection_in_what_a_narrow_crop_leaves(client, points):
    """Of one or two points it finds nothing, and of a few more nothing that is not there."""
    load(client, spectrum())
    ok(client.post(f"/api/fitting/crop?min_shift=1300&max_shift={1299.5 + points}"))
    for body in ({}, {"num_peaks": 2}, {"width": 5.0}, {"peak_shape": "voigt"}):
        found = detect(client, **body)
        assert points > 2 or not found
        assert all(1300 - points <= position <= 1300 + 2 * points for position in positions(found))


def test_detection_with_a_small_minimum_fwhm_loses_nothing(client):
    load(client, spectrum(NARROW_AND_WIDE))
    assert positions(detect(client, width=6.0)) == pytest.approx([1200.0, 1600.0], abs=1.0)


def test_detection_leaves_out_bands_narrower_than_asked(client):
    load(client, spectrum(NARROW_AND_WIDE))
    assert positions(detect(client, width=20.0)) == pytest.approx([1600.0], abs=1.0)


@pytest.mark.parametrize("minimum, count", [(28.0, None), (35.0, 2)])
def test_detection_gives_no_peak_narrower_than_asked(client, minimum, count):
    load(client, spectrum())
    assert min(peak["width"] for peak in detect(client, width=minimum, num_peaks=count)) >= minimum


def test_detection_finds_nothing_when_every_band_is_narrower_than_asked(client):
    load(client, spectrum())
    assert detect(client, width=45.0) == []


CONSTANT = np.full(len(SHIFT), 65535.0)      # a saturated detector


@pytest.mark.parametrize("background", ["None", "arPLS"])
def test_detection_finds_nothing_in_a_constant_spectrum(client, background):
    load(client, CONSTANT)
    subtract(client, background)
    assert detect(client) == []


@pytest.mark.parametrize("route", ["fit", "preview"])
@pytest.mark.parametrize("background", ["None", "arPLS"])
def test_constant_spectrum_is_refused(client, background, route):
    load(client, CONSTANT)
    subtract(client, background)
    reply = client.post(f"/api/fitting/{route}", json=model((1580.0, 25.0)))
    assert reply.status_code == 400
    assert "flat" in reply.json()["detail"]


def test_detection_follows_the_crop(client):
    load(client, spectrum())
    ok(client.post("/api/fitting/crop?min_shift=1270&max_shift=1650"))
    assert positions(detect(client)) == pytest.approx([1350.0, 1580.0], abs=1.0)
    ok(client.delete("/api/fitting/crop"))
    assert positions(detect(client)) == pytest.approx(CENTRES, abs=1.0)


def test_detection_follows_the_background(client):
    """The marker of a peak is drawn at ``intensity``: it must lie on the curve on screen."""
    load(client, spectrum(extra=2000.0 + 3.0 * (SHIFT - 1000.0)))
    raw = [peak["intensity"] for peak in detect(client)]
    subtract(client, "SNIP", iterations=80, smoothing=False)
    found = detect(client)
    assert positions(found) == pytest.approx(CENTRES, abs=1.0)
    shown = ok(client.post("/api/fitting/fit", json=model((1580.0, 25.0))))
    on_curve = np.interp(positions(found), shown["raman_shift"], shown["intensity"])
    assert [peak["intensity"] for peak in found] == pytest.approx(on_curve)
    assert max(on_curve) < min(raw) - 1000.0


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------

def test_preview_before_a_fit_stores_nothing(client):
    load(client, spectrum())
    preview(client, model((1350.0, 40.0), (1580.0, 25.0)))
    assert ok(client.get("/api/fitting/results")) == {"has_fit": False}
    assert ok(client.get("/api/data/info"))["has_fit"] is False


@pytest.mark.parametrize("stale", [False, True])
def test_preview_leaves_the_last_fit_alone(client, stale):
    load(client, spectrum())
    ok(client.post("/api/fitting/fit", json=model((1350.0, 40.0), (1580.0, 25.0))))
    if stale:
        ok(client.post("/api/fitting/crop?min_shift=1270&max_shift=1650"))
    before = ok(client.get("/api/fitting/results"))
    assert before["stale"] is stale
    preview(client, model((1300.0, 20.0), peak_shape="gaussian", method="curve_fit"))
    assert ok(client.get("/api/fitting/results")) == before
    assert ok(client.get("/api/data/info"))["has_fit"] is True


def test_preview_is_the_peaks_on_one_baseline(client):
    seeds = [(1200.0, 25.0), (1350.0, 30.0), (1580.0, 30.0)]
    load(client, spectrum())
    curves = preview(client, model(*seeds))
    assert curves["total"] == pytest.approx(curves["components"].sum(axis=0) + curves["baseline"])
    assert curves["baseline"] == pytest.approx(BASELINE, abs=15.0)
    for part, (position, fwhm) in zip(curves["components"], seeds):
        assert part == pytest.approx(lorentzian(position, fwhm, part.max()), abs=1e-6)


def test_preview_starts_inside_the_limits(client):
    """The start (1200, FWHM 30) is outside of them: the fit moves it, so must the drawing."""
    limits = {"position": [1210.0, 1250.0], "width": [10.0, 20.0], "amplitude": [None, 50.0]}
    body = model((1200.0, 30.0), use_rigid_constraints=True, rigid_constraints={"0": limits})
    load(client, spectrum())
    curve = preview(client, body)["total"]
    baseline = curve.min()
    assert SHIFT[curve.argmax()] == 1210.0
    assert np.ptp(curve) <= 50.0
    # A Lorentzian: at half its height it is as wide as its FWHM.
    band = lorentzian(1210.0, 20.0)
    assert (curve - baseline) / np.ptp(curve) == pytest.approx((band - band.min()) / np.ptp(band))


@pytest.mark.parametrize("body", [
    pytest.param(model((1580.0, 25.0), use_rigid_constraints=True,
                       rigid_constraints={"0": {"position": [1600.0, 1500.0]}}), id="limits upside down"),
    pytest.param(model((1580.0, 25.0), use_rigid_constraints=True,
                       rigid_constraints={"0": {"position": [3000.0, 3100.0]}}), id="limits outside the spectrum"),
    pytest.param(model((5000.0, 25.0)), id="peak outside the spectrum"),
])
def test_preview_refuses_what_the_fit_refuses(client, body):
    load(client, spectrum())
    fit, drawn = (client.post(f"/api/fitting/{route}", json=body) for route in ("fit", "preview"))
    assert (fit.status_code, drawn.status_code) == (400, 400)
    assert "Peak 1" in fit.json()["detail"]
    assert drawn.json() == fit.json()


def test_preview_is_drawn_on_the_prepared_spectrum(client):
    raw = spectrum(extra=500.0)
    load(client, raw)
    subtract(client, "SNIP", iterations=80, smoothing=False)
    ok(client.post("/api/fitting/crop?min_shift=1270&max_shift=1650"))
    body = model((1350.0, 40.0), (1580.0, 25.0))
    curves, fit = preview(client, body), ok(client.post("/api/fitting/fit", json=body))
    inside = (SHIFT >= 1270.0) & (SHIFT <= 1650.0)
    assert curves["raman_shift"].tolist() == fit["raman_shift"] == SHIFT[inside].tolist()
    assert raw[inside] - curves["background"] == pytest.approx(np.array(fit["intensity"]))
