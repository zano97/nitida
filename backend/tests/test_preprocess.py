"""From the measured spectrum to the one that is fitted: rays, then background, then crop.

There is one copy of these steps. The Fit page and a refit of a pixel use ``process``, the map
uses ``process_many``: the same pixel must be the same numbers, to the last digit.
The order seen from the API is checked in ``test_processing_order.py``.
"""
import json

import numpy as np
import pytest

import core.preprocess as preprocess
from core.background import subtract_background
from core.peak_detection import remove_cosmic_rays
from core.preprocess import Preprocessing, background_settings, process, process_many
from services.session import SessionData

SHIFT = np.linspace(100.0, 700.0, 401)                # a point every 1.5 cm^-1
NOISE = 5.0
METHODS = ("polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP")
RAY = 250                                             # the point hit by a cosmic ray, far from the band
CROP = (250.0, 550.0)
REGIONS = ((280.0, 420.0),)


def measured_map(count=6, seed=0):
    """A sloping background, a band that moves from pixel to pixel, one ray in every spectrum."""
    rng = np.random.default_rng(seed)
    spectra = []
    for i in range(count):
        band = 800.0 / (1.0 + ((SHIFT - 340.0 - 4.0 * i) / 4.0) ** 2)
        y = 500.0 + 0.4 * SHIFT + band + rng.normal(0.0, NOISE, len(SHIFT))
        y[RAY] += 3000.0
        spectra.append(y)
    return np.array(spectra)


def prepared(method="arPLS", regions=REGIONS, crop=CROP, **background):
    return Preprocessing(background={"method": method, **background} if method else None,
                         excluded_regions=regions, crop=crop)


# ───────────────────────── one spectrum or a map ─────────────────────────

@pytest.mark.parametrize("crop", [None, CROP], ids=["full range", "cropped"])
@pytest.mark.parametrize("regions", [(), REGIONS], ids=["all points", "excluded region"])
@pytest.mark.parametrize("method", [None, *METHODS])
def test_a_pixel_of_the_map_is_the_spectrum_of_the_fit_page(method, regions, crop):
    spectra, prep = measured_map(), prepared(method, regions, crop)
    shift, processed, failed = process_many(SHIFT, spectra, prep)
    assert failed == {}
    for row, y in enumerate(spectra):
        one = process(SHIFT, y, prep)
        np.testing.assert_array_equal(shift, one.shift)
        np.testing.assert_array_equal(processed[row], one.intensity)


# ───────────────────────── the order of the steps ─────────────────────────

@pytest.mark.parametrize("method", METHODS)
def test_first_the_rays_then_the_background_then_the_crop(method):
    y = measured_map()[0]
    regions = list(REGIONS)
    kept = (SHIFT >= CROP[0]) & (SHIFT <= CROP[1])
    without_ray = remove_cosmic_rays(SHIFT, y)[1]
    background, rest = subtract_background(SHIFT, without_ray, method=method, exclude_regions=regions)

    result = process(SHIFT, y, prepared(method))
    np.testing.assert_array_equal(result.shift, SHIFT[kept])
    np.testing.assert_array_equal(result.intensity, rest[kept])
    np.testing.assert_array_equal(result.background, background[kept])

    # Any other order gives other numbers.
    crop_first = subtract_background(SHIFT[kept], without_ray[kept], method=method, exclude_regions=regions)[1]
    assert not np.array_equal(result.intensity, crop_first)
    background_first = subtract_background(SHIFT, y, method=method, exclude_regions=regions)[1]
    assert not np.array_equal(result.intensity, remove_cosmic_rays(SHIFT, background_first)[1][kept])


def test_a_cosmic_ray_is_gone_unless_it_is_wanted():
    y = measured_map()[0]
    around = slice(RAY - 5, RAY + 6)
    clean = process(SHIFT, y, Preprocessing()).intensity
    assert np.ptp(clean[around]) < 10.0 * NOISE
    np.testing.assert_array_equal(process(SHIFT, y, Preprocessing(cosmic_rays=False)).intensity, y)


def test_without_any_step_the_spectrum_is_the_measured_one():
    y = measured_map()[0]
    result = process(SHIFT, y, Preprocessing(cosmic_rays=False))
    np.testing.assert_array_equal(result.shift, SHIFT)
    np.testing.assert_array_equal(result.intensity, y)
    assert result.background is None


# ───────────────────────── background and crop ─────────────────────────

def test_an_excluded_region_is_kept_out_of_the_background():
    """The band is broad, like fluorescence: only the region says that it is not background."""
    broad = 1000.0 * np.exp(-0.5 * ((SHIFT - 400.0) / 60.0) ** 2)
    y = 500.0 + 0.4 * SHIFT + broad + np.random.default_rng(1).normal(0.0, NOISE, len(SHIFT))
    heights = [process(SHIFT, y, prepared("polynomial", regions, None, degree=1)).intensity.max()
               for regions in ((), ((200.0, 600.0),))]
    assert heights[0] < 800.0
    assert heights[1] == pytest.approx(1000.0, abs=5.0 * NOISE)


@pytest.mark.parametrize("method", METHODS)
def test_background_and_rest_add_up_to_the_spectrum_on_the_same_points(method):
    y = measured_map()[0]
    result = process(SHIFT, y, prepared(method, non_negative=False)._replace(cosmic_rays=False))
    kept = (SHIFT >= CROP[0]) & (SHIFT <= CROP[1])
    np.testing.assert_allclose(result.background + result.intensity, y[kept], rtol=1e-12)


def test_the_ends_of_the_crop_belong_to_it():
    result = process(SHIFT, measured_map()[0], Preprocessing(crop=(float(SHIFT[100]), float(SHIFT[200]))))
    np.testing.assert_array_equal(result.shift, SHIFT[100:201])
    shift, processed, _failed = process_many(SHIFT, measured_map(), Preprocessing(crop=(float(SHIFT[100]), float(SHIFT[200]))))
    np.testing.assert_array_equal(shift, SHIFT[100:201])
    assert processed.shape == (6, 101)


# ───────────────────────── spectra that cannot be processed ─────────────────────────

@pytest.mark.parametrize("method", [None, *METHODS])
def test_a_spectrum_with_missing_values_is_reported_and_the_others_are_not_touched(method):
    spectra, prep = measured_map(), prepared(method)
    expected = process_many(SHIFT, spectra, prep)[1]
    spectra[1, 10], spectra[4] = np.nan, np.inf
    _shift, processed, failed = process_many(SHIFT, spectra, prep)
    assert failed == {1: "the spectrum contains missing values", 4: "the spectrum contains missing values"}
    assert np.isnan(processed[[1, 4]]).all(), "not even the part that could be computed"
    np.testing.assert_array_equal(processed[[0, 2, 3, 5]], expected[[0, 2, 3, 5]])


@pytest.mark.parametrize("level", [0.1, 100.0, 54321.7])
@pytest.mark.parametrize("stiffness", [1e5, 1e7, 1e9])
def test_nothing_is_left_of_a_constant_or_straight_spectrum(stiffness, level):
    """The rounding errors that are left differ from one computer to the next, and a peak can be fitted to them."""
    spectra = np.array([np.full(len(SHIFT), level), level * (1.0 + 0.002 * SHIFT)])
    prep = prepared("arPLS", lambda_val=stiffness, ratio=0.001, iterations=50)
    _, processed, failed = process_many(SHIFT, spectra, prep)
    assert failed == {} and not processed.any()
    assert not any(process(SHIFT, y, prep).intensity.any() for y in spectra)


def test_a_background_that_fails_stops_the_fit_but_not_the_map(monkeypatch):
    spectra, prep = measured_map(), prepared("polynomial")
    expected = process_many(SHIFT, spectra, prep)[1]
    spectra[2] += 1e7

    def fails_on_large_values(shift, intensity, **options):
        if intensity.max() > 1e6:
            raise ValueError("no solution")
        return subtract_background(shift, intensity, **options)

    monkeypatch.setattr(preprocess, "subtract_background", fails_on_large_values)
    with pytest.raises(ValueError, match="no solution"):
        process(SHIFT, spectra[2], prep)
    _shift, processed, failed = process_many(SHIFT, spectra, prep)
    assert list(failed) == [2] and "no solution" in failed[2]
    assert np.isnan(processed[2]).all()
    np.testing.assert_array_equal(processed[[0, 1, 3, 4, 5]], expected[[0, 1, 3, 4, 5]])


@pytest.mark.parametrize("method", [None, *METHODS])
def test_the_measured_data_are_never_modified(method):
    spectra, shift = measured_map(), SHIFT.copy()
    process(shift, spectra[0], prepared(method)).intensity[:] = -1.0
    process_many(shift, spectra, prepared(method))[1][:] = -1.0
    process(shift, spectra[0], Preprocessing(cosmic_rays=False, background=prepared(method).background))
    np.testing.assert_array_equal(spectra, measured_map())
    np.testing.assert_array_equal(shift, SHIFT)


# ───────────────────────── settings ─────────────────────────

EVERY_PARAMETER = {"degree": 2, "lambda_val": 2e4, "ratio": 0.01, "iterations": 7, "window_size": 21,
                   "num_points": 30, "smoothing": False, "non_negative": False}


@pytest.mark.parametrize("method", METHODS)
def test_no_setting_that_matters_is_dropped(method):
    """Each method keeps only the parameters it reads; leaving out the others changes nothing."""
    y = measured_map()[0]
    settings = background_settings({"method": method, **EVERY_PARAMETER})
    result = process(SHIFT, y, Preprocessing(cosmic_rays=False, background=settings))
    expected = subtract_background(SHIFT, y, method=method, **EVERY_PARAMETER)[1]
    np.testing.assert_array_equal(result.intensity, expected)


def test_settings_a_method_does_not_read_are_not_recorded():
    everything = {"method": "polynomial", **EVERY_PARAMETER}
    assert background_settings(everything) == {"method": "polynomial", "degree": 2, "non_negative": False}
    assert background_settings({**everything, "method": "None"}) is None


@pytest.mark.parametrize("prep", [
    Preprocessing(),
    Preprocessing(cosmic_rays=False, crop=CROP),
    prepared("SNIP", iterations=20, smoothing=False),
    prepared("arPLS", ((280.0, 320.0), (330.0, 420.0)), None, lambda_val=1e4),
], ids=["nothing", "crop only", "SNIP", "two regions"])
def test_the_record_kept_with_a_result_gives_the_same_spectrum_again(prep):
    again = Preprocessing.from_description(json.loads(json.dumps(prep.describe())))
    for before, after in zip(process(SHIFT, measured_map()[0], prep), process(SHIFT, measured_map()[0], again)):
        np.testing.assert_array_equal(before, after)


def test_the_settings_of_the_session_are_the_ones_that_are_used():
    session = SessionData()
    session.cosmic_ray_removal = False
    session.background_params = {"method": "SNIP", "iterations": 40, "degree": 5}
    session.excluded_regions = [[280, 420]]
    session.crop_min, session.crop_max = 250, 550
    assert Preprocessing.from_session(session) == Preprocessing(cosmic_rays=False, crop=CROP, excluded_regions=REGIONS)
    session.background_subtracted = True
    assert Preprocessing.from_session(session).background == {"method": "SNIP", "iterations": 40}
