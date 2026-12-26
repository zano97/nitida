"""The rules of a fit: which peak is which, how far it may move, and what is refused.

There are two engines, "lmfit" (enhanced) and "curve_fit" (standard). The rules are the same
for both, so every test of an outcome runs with both.
"""
import numpy as np
import pytest

from core.fitting import (LOW_BASELINE, MAX_PEAKS, FitError, build_problem, check_spectrum, find_seeds, fit_spectrum,
                          lowest_baseline, make_spec, multi_peak, peak_area, starting_model)

X = np.arange(340.0, 520.0, 0.6)
SHAPES = ("lorentzian", "gaussian", "voigt")
both_engines = pytest.mark.parametrize("method", ["lmfit", "curve_fit"])


def band(shape, height, position, fwhm, x=X):
    """The pseudo-Voigt is half Lorentzian, half Gaussian."""
    t = 2.0 * (x - position) / fwhm
    lorentz, gauss = 1.0 / (1.0 + t ** 2), 0.5 ** (t ** 2)
    share = {"lorentzian": 1.0, "gaussian": 0.0, "voigt": 0.5}[shape]
    return height * (share * lorentz + (1.0 - share) * gauss)


def spectrum(*bands, shape="lorentzian", noise=5.0, seed=1):
    """Bands given as (height, position, FWHM) on a baseline of 40 counts."""
    clean = 40.0 + sum(band(shape, *b) for b in bands)
    return clean + np.random.default_rng(seed).normal(0.0, noise, len(X))


def request(peaks, method="lmfit", **options):
    """What the peak table sends: a position and a FWHM per peak."""
    return make_spec(len(peaks), method, peaks=[{"position": p, "width": w} for p, w in peaks], **options)


def fit(y, peaks, method, **options):
    return fit_spectrum(X, y, request(peaks, method, **options)).peaks()


def limited(**limits):
    """Limits of the first peak, as the interface sends them."""
    return {"use_rigid_constraints": True, "rigid_constraints": {"0": limits}}


def window(peaks, peak=0, **options):
    """(lowest, highest) position allowed for one of the peaks, before anything is fitted."""
    spec = request(peaks, **options)
    problem = build_problem(X, spec, spec.seeds)
    return float(problem.lo[3 * peak + 1]), float(problem.hi[3 * peak + 1])


def assert_found(peak, position, fwhm, atol=0.5):
    np.testing.assert_allclose([peak["position"], peak["fwhm"]], [position, fwhm], atol=atol)


# ───────────────────────── the right numbers ─────────────────────────

@both_engines
@pytest.mark.parametrize("shape", SHAPES)
def test_every_number_is_right_within_its_own_error(shape, method):
    bands = [(800.0, 382.3, 5.0), (600.0, 408.7, 6.5), (300.0, 460.2, 18.0)]
    peaks = fit(spectrum(*bands, shape=shape), [(385.0, 8.0), (406.0, 8.0), (455.0, 12.0)], method, peak_shape=shape)
    for peak, truth in zip(peaks, bands):
        for name, value in zip(("amplitude", "position", "fwhm"), truth):
            assert abs(peak[name] - value) < 4.0 * peak["stderr"][name]


def test_errors_and_statistics_are_the_ones_of_lmfit():
    import lmfit

    def model(x, a1, p1, w1, a2, p2, w2, base):
        return base + band("lorentzian", a1, p1, w1, x) + band("lorentzian", a2, p2, w2, x)

    y = spectrum((800.0, 400.0, 6.0), (300.0, 410.0, 9.0))
    expected = lmfit.Model(model).fit(y, x=X, a1=700.0, p1=401.0, w1=7.0, a2=350.0, p2=409.0, w2=8.0, base=30.0)
    result = fit_spectrum(X, y, request([(401.0, 7.0), (409.0, 8.0)]))
    np.testing.assert_allclose(result.params, [p.value for p in expected.params.values()], rtol=1e-5)
    np.testing.assert_allclose(result.stderr, [p.stderr for p in expected.params.values()], rtol=1e-3)
    for name in ("chisqr", "redchi", "aic", "bic", "ndata", "nvarys"):
        assert result.stats[name] == pytest.approx(getattr(expected, name), rel=1e-6)
    assert result.stats["r_squared"] == pytest.approx(expected.rsquared, rel=1e-6)


@pytest.mark.parametrize("shape", SHAPES)
def test_a_width_is_always_the_full_width_at_half_height(shape):
    result = fit_spectrum(X, spectrum((800.0, 420.0, 12.0), shape=shape), request([(422.0, 9.0)], peak_shape=shape))
    (peak,), base = result.peaks(), result.popt[-1]
    sides = peak["position"] + np.array([-0.5, 0.5]) * peak["fwhm"]
    np.testing.assert_allclose(multi_peak(sides, shape, *result.popt) - base, peak["amplitude"] / 2.0, rtol=1e-9)
    assert peak["fwhm"] == pytest.approx(12.0, abs=0.5)


@pytest.mark.parametrize("shape, eta", [("lorentzian", 1.0), ("gaussian", 0.0), ("voigt", 0.5)])
def test_the_area_is_the_integral_of_the_peak(shape, eta):
    far = np.linspace(-20000.0, 20000.0, 2_000_001)
    assert peak_area(shape, 300.0, 8.0, eta) == pytest.approx(np.trapezoid(band(shape, 300.0, 0.0, 8.0, far), far), rel=1e-3)


# ───────────────────────── the height of the start ─────────────────────────

@both_engines
def test_the_height_that_was_typed_does_not_matter(method):
    y = spectrum((800.0, 382.0, 5.0), (500.0, 408.0, 7.0))
    results = [fit_spectrum(X, y, make_spec(2, method, initial_params=[height, 384.0, 4.0, 0.0, height, 406.0, 4.0, 0.0, base]))
               for height, base in ((1.0, 0.0), (1e6, 500.0), (0.0, -20.0), (-20.0, 1e5))]
    for other in results[1:]:
        np.testing.assert_array_equal(other.popt, results[0].popt)


@pytest.mark.parametrize("shape, slot", [("lorentzian", 3.0), ("gaussian", 6.0 / 2.3548200450309493), ("voigt", 6.0)])
def test_the_starting_curve_has_the_heights_that_suit_the_spectrum(shape, slot):
    """What is drawn before the fit: the positions and FWHMs of the user, the best heights."""
    y = spectrum((800.0, 382.0, 6.0), (500.0, 440.0, 6.0), shape=shape, noise=0.0)
    extra = 0.5 if shape == "voigt" else 0.0
    popt = starting_model(X, y, request([(382.0, 6.0), (440.0, 6.0)], peak_shape=shape))
    np.testing.assert_allclose(popt, [800.0, 382.0, slot, extra, 500.0, 440.0, slot, extra, 40.0], rtol=1e-8)


# ───────────────────────── every peak keeps its number ─────────────────────────

@both_engines
def test_peaks_come_back_in_the_order_they_were_given(method):
    y = spectrum((800.0, 382.3, 5.0), (600.0, 408.7, 6.5), (300.0, 460.2, 18.0))
    peaks = fit(y, [(460.0, 15.0), (382.0, 6.0), (408.0, 6.0)], method)
    assert [peak["index"] for peak in peaks] == [1, 2, 3]
    for peak, truth in zip(peaks, [(460.2, 18.0), (382.3, 5.0), (408.7, 6.5)]):
        assert_found(peak, *truth, atol=0.8)


@both_engines
@pytest.mark.parametrize("narrow", [447.0, 466.6])
def test_a_doublet_keeps_its_order(narrow, method):
    """453 and 451.56 with FWHM 15 and 5: nothing but the FWHM says which is which."""
    y = spectrum((500.0, 457.0, 15.0), (400.0, narrow, 6.0))
    wide_peak, narrow_peak = fit(y, [(453.0, 15.0), (451.56, 5.0)], method)
    assert_found(wide_peak, 457.0, 15.0, atol=0.8)
    assert_found(narrow_peak, narrow, 6.0, atol=0.8)


@both_engines
def test_two_peaks_that_cross_keep_their_numbers(method):
    y = spectrum((500.0, 455.0, 15.0), (400.0, 448.0, 5.0))
    first, second = fit(y, [(450.0, 15.0), (452.0, 5.0)], method)
    assert_found(first, 455.0, 15.0, atol=0.8)
    assert_found(second, 448.0, 5.0, atol=0.8)


@both_engines
def test_two_peaks_that_start_in_the_same_place_find_two_bands(method):
    first, second = fit(spectrum((500.0, 440.0, 8.0), (400.0, 452.0, 8.0)), [(446.0, 8.0), (446.0, 8.0)], method)
    assert_found(first, 440.0, 8.0)
    assert_found(second, 452.0, 8.0)


@both_engines
def test_a_doublet_keeps_its_order_next_to_a_third_band(method):
    y = spectrum((500.0, 457.0, 15.0), (400.0, 467.6, 7.0), (500.0, 474.5, 5.0), noise=0.0)
    peaks = fit(y, [(453.0, 15.0), (451.56, 5.0), (480.0, 8.0)], method)
    for peak, truth in zip(peaks, [(457.0, 15.0), (467.6, 7.0), (474.5, 5.0)]):
        assert_found(peak, *truth)


@both_engines
def test_peaks_whose_limits_overlap_keep_their_numbers(method):
    same = {"use_rigid_constraints": True, "rigid_constraints": {i: {"position": [395, 435]} for i in "01"}}
    first, second = fit(spectrum((600.0, 408.0, 6.0), (400.0, 420.0, 6.0), seed=0), [(408.0, 6.0), (420.0, 6.0)],
                        method, **same)
    assert_found(first, 408.0, 6.0)
    assert_found(second, 420.0, 6.0)


# ───────────────────────── limits set by the user ─────────────────────────

BAND_AT_408 = (800.0, 408.7, 6.0)


@both_engines
@pytest.mark.parametrize("limits, stops_at", [
    ([None, 405], 405.0), ([410, None], 410.0), ([400, 405], 405.0), ([410, 415], 410.0),
])
def test_a_peak_never_leaves_its_position_limits(limits, stops_at, method):
    """One-sided limits too: null is an open end."""
    result = fit_spectrum(X, spectrum(BAND_AT_408), request([(408.0, 6.0)], method, **limited(position=limits)))
    (peak,) = result.peaks()
    assert peak["position"] == stops_at
    assert "position" in peak["at_limit"] and peak["limits"]["position"]["user"]
    assert result.warnings == [f"Peak 1 stopped at its position limit ({stops_at:.1f} cm⁻¹)."]


@both_engines
@pytest.mark.parametrize("limits, stops_at", [([None, 4], 4.0), ([9, None], 9.0), ([1, 5], 5.0)])
def test_a_fwhm_never_leaves_its_limits(limits, stops_at, method):
    result = fit_spectrum(X, spectrum(BAND_AT_408), request([(408.0, 6.0)], method, **limited(width=limits)))
    (peak,) = result.peaks()
    assert peak["fwhm"] == stops_at and "fwhm" in peak["at_limit"]
    assert result.warnings == [f"Peak 1 reached its FWHM limit ({stops_at:.1f} cm⁻¹)."]


@both_engines
def test_a_baseline_that_falls_to_its_limit_is_told(method):
    """A hump as wide as the crop: a peak and the baseline can take each other's place."""
    y = spectrum(BAND_AT_408) + 2400.0 * np.cos(np.linspace(-0.5 * np.pi, 0.5 * np.pi, len(X)))
    result = fit_spectrum(X, y, request([(408.0, 6.0), (430.0, 100.0)], method))
    assert result.params[-1] == lowest_baseline(y.min(), np.ptp(y))
    assert result.warnings == [LOW_BASELINE]
    assert fit_spectrum(X, spectrum(BAND_AT_408), request([(408.0, 6.0)], method)).warnings == []


@both_engines
def test_the_errors_count_a_baseline_that_fell_to_its_limit(method):
    """That limit is the program's own: with the baseline held there, the height would look better known than it is."""
    x = np.linspace(1540.0, 1620.0, 81)
    clean = 100.0 + band("lorentzian", 1000.0, 1580.0, 60.0, x)
    fits = [fit_spectrum(x, clean + np.random.default_rng(seed).normal(0.0, 8.0, len(x)), make_spec(1, method)) for seed in range(40)]
    assert sum(bool(fit.at_limit[-1]) for fit in fits) > 30
    heights, errors = np.transpose([(peak["amplitude"], peak["stderr"]["amplitude"]) for fit in fits for peak in fit.peaks()])
    assert 0.5 < np.median(errors) / heights.std() < 2.0


@both_engines
@pytest.mark.parametrize("profile, eta", [(lambda t: (1 + t ** 2) ** -0.8, 1.0), (lambda t: 0.5 ** (np.abs(t) ** 2.6), 0.0)],
                         ids=["tails longer than those of a Lorentzian", "shorter than those of a Gaussian"])
def test_a_line_shape_at_its_end_is_told_without_a_warning(profile, eta, method):
    """The mixture of the two cannot go further: eta is no measured value then, and has no error."""
    y = spectrum() + 700.0 * profile((X - 430.0) / 8.0)
    result = fit_spectrum(X, y, request([(428.0, 14.0)], method, peak_shape="voigt"))
    (peak,) = result.peaks()
    assert (peak["eta"], peak["stderr"]["eta"], peak["at_limit"]) == (eta, None, ["eta"])
    assert result.warnings == []
    (peak,) = fit(spectrum((700.0, 430.0, 16.0), shape="voigt"), [(428.0, 14.0)], method, peak_shape="voigt")
    assert 0.0 < peak["eta"] < 1.0 and peak["stderr"]["eta"] > 0 and peak["at_limit"] == []


@both_engines
@pytest.mark.parametrize("limits, stops_at", [([None, 500], 500.0), ([1000, None], 1000.0)])
def test_a_height_never_leaves_its_limits(limits, stops_at, method):
    (peak,) = fit(spectrum(BAND_AT_408), [(408.0, 6.0)], method, **limited(amplitude=limits))
    assert peak["amplitude"] == stops_at and "amplitude" in peak["at_limit"]


@both_engines
@pytest.mark.parametrize("start", [390.0, 420.0, 1200.0])
def test_a_start_outside_the_limits_of_the_user_is_moved_to_the_limit(start, method):
    options = limited(position=[400, 412])
    spec = request([(start, 6.0)], **options)
    assert build_problem(X, spec, spec.seeds).start[1] == np.clip(start, 400.0, 412.0)
    (peak,) = fit(spectrum(BAND_AT_408), [(start, 6.0)], method, **options)
    assert_found(peak, 408.7, 6.0)


def test_limits_that_are_switched_off_do_not_count():
    options = {**limited(position=[410, 415]), "use_rigid_constraints": False}
    assert window([(408.0, 6.0)], **options) == window([(408.0, 6.0)])


def test_an_open_end_and_a_limit_beyond_the_data_stop_at_the_fitted_range():
    assert window([(408.0, 6.0)], **limited(position=[None, 415])) == (X[0], 415.0)
    assert window([(408.0, 6.0)], **limited(position=[405, 9000])) == (405.0, X[-1])


def test_a_neighbour_does_not_cut_the_limits_of_the_user():
    peaks = [(400.0, 6.0), (420.0, 6.0)]
    assert window(peaks, **limited(position=[395, 418])) == (395.0, 418.0)
    assert window(peaks, peak=1, **limited(position=[395, 418])) == (410.0, 440.0)


# ───────────────────────── automatic limits ─────────────────────────

@pytest.mark.parametrize("fwhm, reach", [(5.0, 20.0), (20.0, 20.0), (30.0, 30.0), (50.0, 50.0), (80.0, 50.0)])
def test_a_peak_may_move_by_its_fwhm_but_at_least_20_and_at_most_50(fwhm, reach):
    assert window([(430.0, fwhm)]) == (430.0 - reach, 430.0 + reach)


@pytest.mark.parametrize("max_shift", [1.0, 7.0, 70.0])
def test_a_maximum_shift_replaces_the_automatic_one(max_shift):
    assert window([(430.0, 30.0)], max_shift=max_shift) == (430.0 - max_shift, 430.0 + max_shift)


def test_a_peak_never_leaves_the_fitted_range():
    assert window([(345.0, 10.0)]) == (X[0], 365.0)
    assert window([(515.0, 10.0)]) == (495.0, X[-1])


def test_neighbours_do_not_cross_the_point_half_way_between_them():
    assert window([(400.0, 6.0), (420.0, 6.0)]) == (380.0, 410.0)
    assert window([(400.0, 6.0), (420.0, 6.0)], peak=1) == (410.0, 440.0)
    assert window([(420.0, 6.0), (400.0, 6.0)]) == (410.0, 440.0), "whatever the order in the table"


@both_engines
def test_a_band_out_of_reach_is_not_taken(method):
    y = spectrum((800.0, 455.0, 6.0))
    (narrow,), (wide,) = fit(y, [(430.0, 5.0)], method), fit(y, [(430.0, 30.0)], method)
    assert narrow["position"] == 450.0 and "position" in narrow["at_limit"]
    assert_found(wide, 455.0, 6.0)


@both_engines
def test_neighbours_that_both_move_stay_on_their_own_side(method):
    """The bands are at 412 and 425: the first one is beyond the point half way between the starts."""
    left, right = fit(spectrum((500.0, 412.0, 6.0), (500.0, 425.0, 6.0)), [(400.0, 6.0), (420.0, 6.0)], method)
    assert_found(left, 412.0, 6.0)
    assert_found(right, 425.0, 6.0)
    half_way = left["limits"]["position"]["max"]
    assert half_way == right["limits"]["position"]["min"]
    assert left["position"] < half_way < right["position"]


@both_engines
def test_a_maximum_shift_is_never_exceeded(method):
    (peak,) = fit(spectrum(BAND_AT_408), [(411.0, 6.0)], method, max_shift=1)
    assert peak["position"] == 410.0


@both_engines
def test_a_maximum_shift_of_zero_holds_the_positions(method):
    y = spectrum(BAND_AT_408, (500.0, 457.0, 15.0), (400.0, 449.0, 6.0))
    peaks = fit(y, [(411.3, 6.0), (453.0, 15.0), (451.56, 5.0)], method, max_shift=0)
    assert [peak["position"] for peak in peaks] == [411.3, 453.0, 451.56]
    assert not any("position" in peak["at_limit"] for peak in peaks)


@both_engines
def test_heights_and_fwhms_are_fitted_while_the_positions_are_held(method):
    y = spectrum(BAND_AT_408, (500.0, 457.0, 15.0))
    first, second = fit(y, [(408.7, 12.0), (457.0, 7.0)], method, max_shift=0)
    np.testing.assert_allclose([first["fwhm"], second["fwhm"]], [6.0, 15.0], atol=0.5)
    np.testing.assert_allclose([first["amplitude"], second["amplitude"]], [800.0, 500.0], atol=15.0)


def test_in_a_map_the_fwhm_stays_within_a_factor_of_the_reference():
    spec = request([(430.0, 10.0)])
    problem = build_problem(X, spec, spec.seeds, fwhm_ratio=4.0)
    assert (problem.lo[2], problem.hi[2]) == (2.5, 40.0)


# ───────────────────────── requests that cannot be fitted ─────────────────────────

@both_engines
@pytest.mark.parametrize("options", [{}, limited(width=[2, 20]), limited(amplitude=[0, None])])
def test_a_peak_outside_the_fitted_range_is_an_error(options, method):
    with pytest.raises(FitError) as refusal:
        fit(spectrum(BAND_AT_408), [(408.0, 6.0), (700.0, 6.0)], method, **options)
    assert str(refusal.value) == ("Peak 2 (700 cm⁻¹) is outside the part of the spectrum that is fitted, 340 to 519 cm⁻¹. "
                                  "Leave it out, move it or change the crop.")


@pytest.mark.parametrize("options", [{}, limited(position=[518.0, 519.4]), limited(position=[519.4, 519.4]), limited(position=[519.4, 525.0])])
def test_a_peak_at_the_very_edge_is_not_outside_because_it_was_rounded(options):
    """The page shows and sends positions with two decimals: a peak at 519.396, the end of the spectrum, comes as 519.4."""
    x, spec = X - 0.004, request([(519.4, 6.0)], **options)
    problem = build_problem(x, spec, spec.seeds)
    assert problem.lo[1] <= problem.start[1] == problem.hi[1] == x[-1] < 519.4


@pytest.mark.parametrize("options", [{}, limited(position=[340.0, 342.0]), limited(position=[340.0, 340.0]), limited(position=[330.0, 340.0])])
def test_nor_is_one_at_the_very_beginning(options):
    x, spec = X + 0.002, request([(340.0, 6.0)], **options)
    problem = build_problem(x, spec, spec.seeds)
    assert problem.hi[1] >= problem.start[1] == problem.lo[1] == x[0] > 340.0


def test_a_peak_between_the_last_point_and_the_end_of_the_crop_is_in_the_crop():
    """The points are 0.6 cm⁻¹ apart: a crop from 339.5 to 519.9 has them from 340 to 519.4."""
    for position, point in ((339.5, X[0]), (519.9, X[-1])):
        spec = request([(position, 6.0)])
        assert build_problem(X, spec, spec.seeds).start[1] == point
    # What the user wrote as a limit holds: no point of the spectrum is within this one.
    spec = request([(519.9, 6.0)], **limited(position=[519.6, 521.0]))
    with pytest.raises(FitError):
        build_problem(X, spec, spec.seeds)


@pytest.mark.parametrize("narrow", [2.0, 3.0, 6.0])
def test_two_peaks_at_the_end_of_the_crop_stay_in_it(narrow):
    """Where one begins at the last point and the other just before it, the point half way between them is not beyond that point."""
    for one, other in ((518.7, 520.2), (519.3, 520.2), (518.0, 520.2), (340.8, 339.2), (340.1, 339.2), (341.4, 339.2)):
        spec = request([(408.0, 6.0), (one, narrow), (other, narrow)])
        problem = build_problem(X, spec, spec.seeds)
        places = slice(1, None, 3)
        assert np.all(problem.lo[places] <= problem.start[places]) and np.all(problem.start[places] <= problem.hi[places])
        assert X[0] <= problem.lo[places].min() and problem.hi[places].max() <= X[-1]


@pytest.mark.parametrize("quantity, name", [("position", "position"), ("width", "FWHM"), ("amplitude", "amplitude")])
def test_a_minimum_above_its_maximum_is_an_error(quantity, name):
    with pytest.raises(FitError) as refusal:
        request([(408.0, 6.0)], **limited(**{quantity: [30, 20]}))
    assert str(refusal.value) == f"Peak 1: the minimum {name} (30) is larger than the maximum (20)."
    assert request([(408.0, 6.0)], **limited(**{quantity: [20, 20]})).limits == ({quantity: (20.0, 20.0)},)


@pytest.mark.parametrize("limit, where", [([600, 700], "600 to 700"), ([600, None], "above 600"), ([None, 300], "below 300")])
def test_position_limits_outside_the_fitted_range_are_an_error(limit, where):
    with pytest.raises(FitError) as refusal:
        window([(408.0, 6.0)], **limited(position=limit))
    assert str(refusal.value).startswith(f"Peak 1 ({where} cm⁻¹) is outside the part of the spectrum that is fitted, ")


def test_all_the_peaks_outside_the_fitted_range_are_named_at_once():
    limits = {"use_rigid_constraints": True, "rigid_constraints": {"3": {"position": [590, 610]}}}
    with pytest.raises(FitError) as refusal:
        window([(300.0, 6.0), (408.0, 6.0), (540.0, 6.0), (600.0, 6.0)], **limits)
    assert str(refusal.value) == ("Peaks 1 (300 cm⁻¹), 3 (540 cm⁻¹) and 4 (590 to 610 cm⁻¹) are outside the part of the spectrum "
                                  "that is fitted, 340 to 519 cm⁻¹. Leave them out, move them or change the crop.")


def test_at_most_30_peaks_can_be_fitted():
    assert request([(400.0 + i, 5.0) for i in range(30)]).num_peaks == make_spec(30).num_peaks == MAX_PEAKS == 30
    for too_many in (lambda: request([(400.0 + i, 5.0) for i in range(31)]), lambda: make_spec(31)):
        with pytest.raises(FitError, match="^At most 30 peaks can be fitted together.$"):
            too_many()


@pytest.mark.parametrize("shape, per_peak", [("lorentzian", 3), ("gaussian", 3), ("voigt", 4)])
@pytest.mark.parametrize("peaks", [1, 2, 3])
def test_too_few_points_are_an_error_that_says_how_many_are_needed(shape, per_peak, peaks):
    """One more than the parameters: the numbers of each peak and the baseline."""
    needed, spec = per_peak * peaks + 2, make_spec(peaks, peak_shape=shape)
    check_spectrum(X[:needed], np.arange(needed, dtype=float), spec)
    with pytest.raises(FitError, match=f"^Only {needed - 1} points in the fitted range: .* need at least {needed}. "
                                       "Widen the crop or use fewer peaks.$"):
        check_spectrum(X[:needed - 1], np.arange(needed - 1, dtype=float), spec)


@both_engines
def test_the_smallest_number_of_points_can_be_fitted_and_one_less_cannot(method):
    y, spec = spectrum((800.0, 341.0, 3.0)), request([(341.0, 3.0)], method)
    assert len(fit_spectrum(X[:5], y[:5], spec).peaks()) == 1
    with pytest.raises(FitError, match="^Only 4 points"):
        fit_spectrum(X[:4], y[:4], spec)


@pytest.mark.parametrize("y, message", [
    (np.full(len(X), 40.0), "The spectrum is flat: there is nothing to fit."),
    (np.where(X < 341.0, np.nan, 40.0 + X), "The spectrum contains missing values and cannot be fitted."),
])
def test_a_spectrum_without_usable_data_is_an_error(y, message):
    with pytest.raises(FitError) as refusal:
        fit_spectrum(X, y, request([(408.0, 6.0)]))
    assert str(refusal.value) == message


@pytest.mark.parametrize("position", [None, "", "abc", float("nan"), float("inf")])
def test_a_peak_without_a_usable_position_is_an_error(position):
    with pytest.raises(FitError, match="^Peak 1"):
        request([(position, 6.0)])


def test_no_peaks_at_all_and_a_negative_shift_are_errors():
    with pytest.raises(FitError, match="^Choose at least one peak to fit.$"):
        make_spec(0)
    with pytest.raises(FitError, match="^The maximum peak shift cannot be negative.$"):
        request([(408.0, 6.0)], max_shift=-1)


# ───────────────────────── without peaks: find them ─────────────────────────

THREE_BANDS = [(400.0, 380.0, 6.0), (400.0, 408.0, 8.0), (400.0, 460.0, 14.0)]


@pytest.mark.parametrize("slope", [0.0, 2.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_bands_of_a_spectrum_are_found_also_on_a_slope(shape, slope):
    seeds = find_seeds(X, spectrum(*THREE_BANDS, shape=shape) + slope * (X - X[0]), 3, shape)
    np.testing.assert_allclose([seed.position for seed in seeds], [380.0, 408.0, 460.0], atol=1.0)


@both_engines
def test_without_a_start_the_peaks_are_found_and_fitted(method):
    peaks = fit_spectrum(X, spectrum(*THREE_BANDS), make_spec(3, method)).peaks()
    for peak, (_height, position, fwhm) in zip(peaks, THREE_BANDS, strict=True):
        assert_found(peak, position, fwhm, atol=0.8)


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_as_many_peaks_as_requested_are_found(count):
    y = spectrum((800.0, 382.0, 5.0), (300.0, 440.0, 8.0))
    peaks = fit_spectrum(X, y, make_spec(count, "curve_fit")).peaks()
    assert len(peaks) == count
    assert min(abs(peak["position"] - 382.0) for peak in peaks) < 0.5, "the strongest band is always one of them"


@both_engines
def test_a_band_that_is_not_there_is_reported(method):
    result = fit_spectrum(X, spectrum(BAND_AT_408), request([(408.0, 6.0), (470.0, 6.0)], method, max_shift=5))
    assert [peak["above_noise"] for peak in result.peaks()] == [True, False]
    assert len(result.warnings) == 1 and result.warnings[0].endswith("is not above the noise.")


@both_engines
def test_a_peak_without_a_height_has_not_stopped_at_a_limit(method):
    """There is no such peak: where the search for its place and its FWHM came to an end says nothing."""
    limits = {"use_rigid_constraints": True, "rigid_constraints": {"1": {"position": [446.0, 454.0], "width": [4.0, 20.0]}}}
    result = fit_spectrum(X, spectrum(BAND_AT_408, (-150.0, 450.0, 10.0)), request([(408.0, 6.0), (450.0, 10.0)], method, **limits))
    _found, missing = result.peaks()
    assert (missing["amplitude"], missing["at_limit"], missing["above_noise"]) == (0.0, [], False)
    assert result.warnings == [f"Peak 2 ({missing['position']:.1f} cm⁻¹) is not above the noise."]


@both_engines
def test_no_message_says_minus_zero(method):
    """An axis that starts a little below the line of the laser, and a peak on this line."""
    x = np.arange(-0.4, 200.0, 0.6)
    with pytest.raises(FitError, match=r"fitted, 0 to 199 cm⁻¹"):
        fit_spectrum(x, spectrum(noise=5.0)[:len(x)], request([(900.0, 6.0)], method))
    x = X - 408.7
    result = fit_spectrum(x, spectrum(BAND_AT_408), request([(0.0, 6.0)], method, **limited(position=[-3.0, -0.01])))
    assert result.warnings == ["Peak 1 stopped at its position limit (0.0 cm⁻¹)."]


@pytest.mark.parametrize("step", [0.5, 1.0, 2.0])
@both_engines
def test_a_weak_band_between_strong_ones_is_no_noise(method, step):
    """The noise is what the fit leaves over. From one point to the next the sides of strong bands count as well, and in
    a narrow crop there is little else."""
    x = np.arange(370.0, 420.1, step)
    clean = 200.0 + sum(band("lorentzian", *b, x=x) for b in [(1400.0, 384.0, 4.0), (200.0, 395.0, 4.0), (2000.0, 405.0, 5.0)])
    for seed in range(5):
        result = fit_spectrum(x, clean + np.random.default_rng(seed).normal(0.0, 20.0, len(x)),
                              request([(384.0, 5.0), (395.0, 5.0), (405.0, 5.0)], method))
        assert [peak["above_noise"] for peak in result.peaks()] == [True, True, True]
        assert not any("noise" in warning for warning in result.warnings)
        assert result.noise == pytest.approx(20.0, rel=0.7)


# ───────────────────────── the unit of the intensity ─────────────────────────

@pytest.mark.parametrize("unit", [1e-3, 1e6, 1e-9])
@both_engines
def test_the_unit_of_the_intensity_does_not_change_positions_and_fwhm(unit, method):
    y, start = spectrum(BAND_AT_408), [(406.0, 9.0)]
    (counts,), (scaled,) = fit(y, start, method), fit(unit * y, start, method)
    assert_found(scaled, counts["position"], counts["fwhm"], atol=1e-3)
    assert scaled["amplitude"] == pytest.approx(unit * counts["amplitude"], rel=1e-3)
