"""Every background method recovers a background that is known.

Two methods were wrong in released versions: arPLS gave the weight to the peaks instead of the
points below them, and rubberband followed the whole hull of the spectrum, its upper side
included. On this spectrum, whose background lies between 710 and 868 counts, both came out more
than 1400 counts too high around the strongest peak.

The errors below are stated in units of the noise. A method that looks for the lowest points
(rolling ball, rubberband, SNIP) follows the lower edge of the noise, so its error is mostly
negative; that is how those methods work, not a defect.
"""
import numpy as np
import pytest

from core.background import (SNIP_background, arPLS_background, polynomial_background, rolling_ball_background,
                             rubberband_background, subtract_background)

SHIFT = np.linspace(100.0, 1000.0, 600)
NOISE = 8.0
BACKGROUND = 500.0 + 0.4 * (SHIFT - 100.0) + 300.0 * np.exp(-(SHIFT - 100.0) / 250.0)
METHODS = ("polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP")

# How much the background changes within the 75 points the rolling ball looks at: its floor.
DRIFT = max(np.ptp(BACKGROUND[i:i + 75]) for i in range(len(SHIFT) - 75))
ERRORS = {                                  # lowest and highest error allowed, in counts
    "polynomial": (-2.5 * NOISE, 2.5 * NOISE),
    "arPLS": (-1.5 * NOISE, 4.0 * NOISE),
    "rolling_ball": (-DRIFT - 4.5 * NOISE, 1.5 * NOISE),
    "rubberband": (-5.5 * NOISE, 3.0 * NOISE),
    "SNIP": (-4.5 * NOISE, 1.5 * NOISE),
}


def lorentzian(height, centre, fwhm):
    return height / (1.0 + ((SHIFT - centre) / (fwhm / 2.0)) ** 2)


PEAKS = lorentzian(800.0, 383.0, 8.0) + lorentzian(600.0, 408.0, 8.0) + lorentzian(1500.0, 520.0, 10.0)


def measured(seed, bands=PEAKS):
    return BACKGROUND + bands + np.random.default_rng(seed).normal(0.0, NOISE, len(SHIFT))


def background(method, y, regions=None, **params):
    return subtract_background(SHIFT, y, method=method, exclude_regions=regions, **params)[0]


def inside(regions):
    return np.any([(SHIFT >= lo) & (SHIFT <= hi) for lo, hi in regions], axis=0)


# ───────────────────────── the right background ─────────────────────────

@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("method", METHODS)
def test_a_known_background_is_recovered_under_peaks_and_noise(method, seed):
    """The polynomial goes through everything it is given: its peaks have to be excluded."""
    regions = [(350.0, 440.0), (480.0, 560.0)] if method == "polynomial" else None
    error = background(method, measured(seed), regions) - BACKGROUND
    lowest, highest = ERRORS[method]
    assert lowest < error.min() and error.max() < highest


@pytest.mark.parametrize("call, name", [
    (lambda y: arPLS_background(y), "arPLS"),
    (lambda y: rubberband_background(SHIFT, y), "rubberband"),
])
def test_the_defaults_of_the_functions_are_the_ones_of_the_app(call, name):
    y = measured(6)
    np.testing.assert_array_equal(call(y), background(name, y))


def test_arpls_reads_100000_as_its_default_stiffness():
    y = measured(7)
    np.testing.assert_array_equal(background("arPLS", y), background("arPLS", y, lambda_val=1e5))
    assert np.abs(background("arPLS", y) - background("arPLS", y, lambda_val=1e3)).max() > NOISE


def test_arpls_is_not_pulled_to_zero_at_the_ends():
    flat = 1000.0 + np.random.default_rng(8).normal(0.0, NOISE, len(SHIFT))
    ends = arPLS_background(flat)[[0, 1, -2, -1]]
    assert np.abs(ends - 1000.0).max() < 2.0 * NOISE


def test_rubberband_stays_below_the_spectrum_and_never_bends_down():
    y = measured(9)
    band = rubberband_background(SHIFT, y, num_points=len(SHIFT))
    assert (band <= y).all()
    assert np.diff(band, 2).min() > -1e-9
    assert (band[0], band[-1]) == (y[0], y[-1])


def test_rubberband_leaves_a_convex_background_exactly_as_it_is():
    np.testing.assert_allclose(rubberband_background(SHIFT, BACKGROUND, num_points=len(SHIFT)), BACKGROUND, rtol=1e-12)


def test_a_polynomial_background_is_found_exactly_by_the_polynomial():
    t = (SHIFT - 100.0) / 900.0
    exact = 300.0 - 250.0 * t + 900.0 * t ** 2 - 400.0 * t ** 3
    np.testing.assert_allclose(polynomial_background(SHIFT, exact), exact, rtol=1e-9)
    np.testing.assert_allclose(polynomial_background(SHIFT, exact, degree=1),
                               np.polyval(np.polyfit(SHIFT, exact, 1), SHIFT), rtol=1e-9)


def test_the_rolling_ball_window_is_the_one_that_was_asked_for():
    """The background is the lowest value within the window, here five points."""
    y = np.full(41, 10.0)
    y[20] = 3.0
    low = np.flatnonzero(rolling_ball_background(y, window_size=5, iterations=1) == 3.0)
    assert low.tolist() == [18, 19, 20, 21, 22]


# ───────────────────────── excluded regions ─────────────────────────

REGIONS = [(350.0, 440.0), (480.0, 560.0)]


@pytest.mark.parametrize("method", METHODS)
def test_what_lies_in_an_excluded_region_has_no_influence(method):
    y = measured(10)
    changed = y.copy()
    changed[inside(REGIONS)] = np.random.default_rng(11).uniform(-5000.0, 5000.0, int(inside(REGIONS).sum()))
    np.testing.assert_array_equal(background(method, changed, REGIONS), background(method, y, REGIONS))


ENDS_AND_OVERLAPS = [
    pytest.param([(0.0, 150.0)], id="first points"),
    pytest.param([(900.0, 2000.0)], id="last points"),
    pytest.param([(360.0, 400.0), (380.0, 440.0)], id="overlapping"),
    pytest.param([(350.0, 440.0), (380.0, 400.0)], id="one inside the other"),
]


@pytest.mark.parametrize("regions", ENDS_AND_OVERLAPS)
@pytest.mark.parametrize("method", METHODS)
def test_a_region_at_an_end_or_over_another_one_has_no_influence_either(method, regions):
    y = measured(12)
    changed = y.copy()
    changed[inside(regions)] -= 400.0                    # e.g. the edge of the filter
    np.testing.assert_allclose(background(method, changed, regions), background(method, y, regions), atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_a_broad_band_in_an_excluded_region_is_not_taken_for_background(method):
    broad = 1000.0 * np.exp(-0.5 * ((SHIFT - 700.0) / 60.0) ** 2)
    regions = [(500.0, 900.0)]
    error = background(method, measured(13, broad), regions) - BACKGROUND
    assert np.abs(error[inside(regions)]).max() < 0.06 * 1000.0


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("method", METHODS)
def test_an_excluded_region_is_crossed_without_a_step(method, seed):
    """Even when it begins on the side of a peak, where people often click. In released versions
    SNIP crossed it at the height of the measured values: more than 230 counts too high here."""
    regions = [(376.0, 415.0), (512.0, 528.0)]
    bg = background(method, measured(seed), regions)
    ends = np.flatnonzero(np.diff(inside(regions).astype(int)))
    assert np.abs(bg[ends + 1] - bg[ends]).max() < NOISE
    if method != "polynomial":           # which goes through the sides of the peaks that are left
        error, (lowest, highest) = (bg - BACKGROUND)[inside(regions)], ERRORS[method]
        assert lowest < error.min() and error.max() < highest


@pytest.mark.parametrize("method", METHODS)
def test_a_region_without_points_changes_nothing(method):
    y = measured(14)
    np.testing.assert_array_equal(background(method, y, [(2000.0, 2100.0)]), background(method, y))


# ───────────────────────── what every method keeps ─────────────────────────

@pytest.mark.parametrize("regions", [None, REGIONS], ids=["all points", "excluded regions"])
@pytest.mark.parametrize("method", METHODS)
def test_the_input_is_never_modified_and_the_length_is_kept(method, regions):
    shift, y = SHIFT.copy(), measured(15)
    before = y.copy()
    result, subtracted = subtract_background(shift, y, method=method, exclude_regions=regions)
    np.testing.assert_array_equal(y, before)
    np.testing.assert_array_equal(shift, SHIFT)
    assert result.shape == subtracted.shape == y.shape
    assert np.isfinite(result).all()
    for output in (result, subtracted):
        output[:] = -1.0                                 # not a view of the measurement either
    np.testing.assert_array_equal(y, before)


@pytest.mark.parametrize("method", METHODS)
def test_whole_counts_give_the_same_background_as_decimal_numbers(method):
    counts = np.round(measured(16)).astype(np.int64)
    np.testing.assert_allclose(background(method, counts), background(method, counts.astype(float)), rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_the_background_follows_the_unit_and_the_offset_of_the_intensity(method):
    y = measured(17)
    np.testing.assert_allclose(background(method, 3.5 * y - 700.0), 3.5 * background(method, y) - 700.0, atol=1e-5)


@pytest.mark.parametrize("points", [4, 7, 20])
@pytest.mark.parametrize("method", METHODS)
def test_a_very_short_spectrum_gets_a_background_too(method, points):
    y = measured(18)[:points]
    result = subtract_background(SHIFT[:points], y, method=method)[0]
    assert result.shape == y.shape and np.isfinite(result).all()


# ───────────────────────── subtraction ─────────────────────────

@pytest.mark.parametrize("method", METHODS)
def test_background_and_rest_add_up_to_the_measurement(method):
    y = measured(19)
    result, rest = subtract_background(SHIFT, y, method=method, non_negative=False)
    np.testing.assert_allclose(result + rest, y, rtol=1e-12)


def test_negative_values_become_zero_unless_they_are_wanted():
    y = measured(20)
    signed = subtract_background(SHIFT, y, method="arPLS", non_negative=False)[1]
    clipped = subtract_background(SHIFT, y, method="arPLS")[1]
    assert signed.min() < 0.0
    np.testing.assert_array_equal(clipped, np.maximum(signed, 0.0))


# ───────────────────────── SNIP on a whole map ─────────────────────────

def snip_point_by_point(y, iterations, half_window):
    """SNIP as it is defined, one point after the other."""
    v, n = [float(value) for value in y], len(y)
    for w in range(1, iterations + 1):
        for i in range(w, n - w):
            v[i] = min(v[i], (v[i - w] + v[i + w]) / 2.0)
    return np.array([np.mean(v[max(0, i - half_window):i + half_window + 1]) for i in range(n)])


def test_snip_is_the_algorithm_point_by_point():
    y = measured(21)[:250]
    np.testing.assert_allclose(SNIP_background(y, iterations=40, window_size=5),
                               snip_point_by_point(y, 40, 2), rtol=1e-12)


@pytest.mark.parametrize("regions", [None, REGIONS], ids=["all points", "excluded regions"])
def test_snip_on_many_spectra_is_snip_on_each_of_them(regions):
    spectra = np.array([measured(seed) for seed in range(30, 36)])
    together = background("SNIP", spectra, regions)
    np.testing.assert_array_equal(together, [background("SNIP", y, regions) for y in spectra])
