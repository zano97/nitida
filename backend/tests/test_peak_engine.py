"""The engine behind every fit: one spectrum or a whole map, always inside the limits.

The spectra are written here with formulas of their own, so the engine is never
compared with itself. A vector is what the engine works on:
``[height, centre, FWHM(, Lorentzian share)] per peak + [baseline]``.
"""
import tracemalloc

import numpy as np
import pytest
import threadpoolctl
from scipy.optimize import lsq_linear

from core import peak_engine as engine

X = np.arange(300.0, 600.0)
SHAPES = ("lorentzian", "gaussian", "voigt")
PEAKS = ((800.0, 382.3, 5.0, 0.3), (600.0, 408.7, 6.5, 0.7), (300.0, 460.2, 18.0, 0.5))
BASELINE = 25.0


def per_peak(shape):
    return 4 if shape == "voigt" else 3


def vector(shape, peaks=PEAKS, baseline=BASELINE):
    return np.array([v for peak in peaks for v in peak[:per_peak(shape)]] + [baseline])


def curve(shape, height, centre, fwhm, eta=0.5):
    t = 2.0 * (X - centre) / fwhm
    lorentz, gauss = 1.0 / (1.0 + t ** 2), 0.5 ** (t ** 2)
    share = {"lorentzian": 1.0, "gaussian": 0.0, "voigt": eta}[shape]
    return height * (share * lorentz + (1.0 - share) * gauss)


def spectrum(shape, params):
    return params[-1] + sum(curve(shape, *peak) for peak in np.reshape(params[:-1], (-1, per_peak(shape))))


def box(shape, centres=tuple(peak[1] for peak in PEAKS)):
    """Wide limits: the centre within 15 cm^-1, a FWHM of 2 to 60."""
    size = per_peak(shape)
    lo = [v for c in centres for v in (0.0, c - 15.0, 2.0, 0.0)[:size]] + [-500.0]
    hi = [v for c in centres for v in (5000.0, c + 15.0, 60.0, 1.0)[:size]] + [1000.0]
    return np.array(lo), np.array(hi)


def displaced(shape, params):
    """A start as a user gives it: beside the band, the wrong FWHM, no idea of the height."""
    start, size = params.copy(), per_peak(shape)
    start[0:-1:size] = 1.0
    start[1:-1:size] += np.resize([3.0, -3.0, 6.0], len(start[1:-1:size]))
    start[2:-1:size] *= 1.6
    if size == 4:
        start[3:-1:size] = 0.5
    start[-1] = 0.0
    return start


def fit(shape, spectra, start, lo, hi, **options):
    """``start``, ``lo`` and ``hi`` are one vector for every spectrum, or one row each."""
    spectra = np.atleast_2d(spectra)
    start, lo, hi = (np.broadcast_to(v, (len(spectra), np.shape(v)[-1])) for v in (start, lo, hi))
    return engine.fit_batch(X, spectra, shape, [start], lo, hi, **options)


def noisy_map(shape, count, seed):
    """Spectra with different bands in each pixel, more than one chunk of the engine."""
    rng = np.random.default_rng(seed)
    params = np.repeat(vector(shape)[None], count, axis=0)
    size = per_peak(shape)
    params[:, 0:-1:size] *= rng.uniform(0.3, 2.0, (count, 3))
    params[:, 1:-1:size] += rng.uniform(-6.0, 6.0, (count, 3))
    params[:, 2:-1:size] *= rng.uniform(0.8, 1.5, (count, 3))
    return np.array([spectrum(shape, p) for p in params]) + rng.normal(0.0, 8.0, (count, len(X)))


def slopes(shape, params, step=1e-4):
    """Change of the spectrum with each parameter, by central differences."""
    rows = []
    for shift in step * np.eye(len(params)):
        rows.append((spectrum(shape, params + shift) - spectrum(shape, params - shift)) / (2.0 * step))
    return np.array(rows)


# ───────────────────────── the model ─────────────────────────

@pytest.mark.parametrize("shape", SHAPES)
def test_the_model_is_the_sum_of_peaks_given_by_height_centre_and_fwhm(shape):
    params = vector(shape)
    model = engine.evaluate(X, shape, params[None])[0][0]
    np.testing.assert_allclose(model, spectrum(shape, params), rtol=1e-12)


@pytest.mark.parametrize("shape", SHAPES)
def test_the_derivatives_agree_with_finite_differences(shape):
    params = vector(shape)
    exact = engine.evaluate(X, shape, params[None], jacobian=True)[1][0]
    numeric = slopes(shape, params)
    largest = np.abs(numeric).max(axis=1, keepdims=True)
    np.testing.assert_allclose(exact / largest, numeric / largest, atol=1e-6)


# ───────────────────────── right numbers ─────────────────────────

@pytest.mark.parametrize("shape", SHAPES)
def test_without_noise_the_true_parameters_are_found_exactly(shape):
    truth = vector(shape)
    result = fit(shape, spectrum(shape, truth), displaced(shape, truth), *box(shape))
    np.testing.assert_allclose(result.params[0], truth, rtol=1e-9)
    assert result.converged[0]


@pytest.mark.parametrize("shape", SHAPES)
def test_with_noise_the_errors_are_the_ones_the_noise_makes_unavoidable(shape):
    """The best possible standard errors follow from the noise and the slopes alone."""
    noise, count, truth = 5.0, 300, vector(shape)
    spectra = spectrum(shape, truth) + np.random.default_rng(2).normal(0.0, noise, (count, len(X)))
    fitted = fit(shape, spectra, displaced(shape, truth), *box(shape)).params

    j = slopes(shape, truth)
    errors = (fitted - truth) / (noise * np.sqrt(np.diag(np.linalg.inv(j @ j.T))))
    assert np.abs(errors).max() < 5.0
    assert np.abs(errors.mean(axis=0)).max() < 4.0 / np.sqrt(count)
    assert np.abs(errors.std(axis=0) - 1.0).max() < 4.0 / np.sqrt(2.0 * count)


def test_the_best_of_several_starts_is_kept_whatever_their_order():
    truth = vector("gaussian", [(500.0, 540.0, 8.0)])
    lo, hi = box("gaussian", [450.0])
    lo[1], hi[1] = 320.0, 580.0
    lost, close = (vector("gaussian", [(1.0, centre, 8.0)])[None] for centre in (360.0, 543.0))
    y, lo, hi = spectrum("gaussian", truth)[None], lo[None], hi[None]

    alone = engine.fit_batch(X, y, "gaussian", [lost], lo, hi)
    assert abs(alone.params[0, 1] - 540.0) > 50.0, "this start must not find the band"
    for starts in ([lost, close], [close, lost]):
        found = engine.fit_batch(X, y, "gaussian", starts, lo, hi).params[0]
        np.testing.assert_allclose(found, truth, rtol=1e-9)


# ───────────────────────── one spectrum or many ─────────────────────────

@pytest.mark.parametrize("shape", SHAPES)
def test_a_batch_gives_the_same_numbers_as_one_spectrum_at_a_time(shape):
    spectra, start, limits = noisy_map(shape, 100, seed=3), vector(shape), box(shape)
    together = fit(shape, spectra, start, *limits)
    alone = [fit(shape, y, start, *limits) for y in spectra]
    np.testing.assert_array_equal(together.params, np.vstack([one.params for one in alone]))
    np.testing.assert_array_equal(together.ssr, np.concatenate([one.ssr for one in alone]))


def test_the_number_of_threads_does_not_change_the_numbers(monkeypatch):
    spectra, start, limits = noisy_map("voigt", 200, seed=4), vector("voigt"), box("voigt")
    threaded = fit("voigt", spectra, start, *limits)
    monkeypatch.setattr(engine, "worker_count", lambda tasks: 1)
    np.testing.assert_array_equal(fit("voigt", spectra, start, *limits).params, threaded.params)


def test_a_start_can_be_worked_out_for_some_spectra_at_a_time():
    spectra, (lo, hi) = noisy_map("gaussian", 150, seed=9), box("gaussian")
    lo, hi = (np.repeat(limit[None], 150, axis=0) for limit in (lo, hi))
    start = np.repeat(vector("gaussian")[None], 150, axis=0) + np.arange(150)[:, None] / 100
    asked = []

    def some(rows):
        asked.append(len(rows))
        return start[rows]

    expected = engine.fit_batch(X, spectra, "gaussian", [start], lo, hi)
    np.testing.assert_array_equal(engine.fit_batch(X, spectra, "gaussian", [some], lo, hi).params, expected.params)
    assert sum(asked) == 150 and max(asked) <= 64


def test_no_table_of_all_the_models_of_a_map_is_made(monkeypatch):
    """The one of 10,000 spectra of 1,000 points with 5 peaks has 0.4 GB, and several of them were made."""
    monkeypatch.setattr(engine, "worker_count", lambda tasks: 1)
    count = 700
    truth, (lo, hi) = np.repeat(vector("voigt")[None], count, axis=0), box("voigt")
    lo, hi = (np.repeat(limit[None], count, axis=0) for limit in (lo, hi))
    lo[:, 1] = truth[:, 1] - 0.001                              # a hair above its limit in every spectrum
    spectra = np.repeat(spectrum("voigt", truth[0])[None], count, axis=0)
    spectra += np.random.default_rng(2).normal(0.0, 30.0, spectra.shape)
    misfit = ((spectra - spectrum("voigt", truth[0])) ** 2).sum(axis=1)
    found = engine.BatchFit(truth, misfit, np.zeros(count, dtype=int), np.ones(count, dtype=bool))
    tracemalloc.start()
    try:
        snapped, at_limit = engine.snap_to_limits(X, spectra, "voigt", found, lo, hi)
        assert tracemalloc.get_traced_memory()[1] < count * len(PEAKS) * len(X) * 8
    finally:
        tracemalloc.stop()
    assert at_limit[:, 1].mean() > 0.5 and (snapped.params[at_limit[:, 1], 1] == lo[0, 1]).all()


def test_fits_that_overlap_give_the_threads_back_when_the_last_one_ends(monkeypatch):
    """A pixel fitted while a map runs left the linear algebra with one thread until the program was closed."""
    threads = [8]

    class Limits:
        def __init__(self, limits, user_api):
            self.found, threads[0] = threads[0], limits

        def restore_original_limits(self):
            threads[0] = self.found

    monkeypatch.setattr(threadpoolctl, "threadpool_limits", Limits)
    the_map, pixel = engine._one_thread_blas, engine._one_thread_blas
    for _ in range(2):
        the_map.__enter__()
        pixel.__enter__()
        the_map.__exit__(None, None, None)
        assert threads == [1], "the other one is still running"
        pixel.__exit__(None, None, None)
        assert threads == [8]
    spectra, start, limits = noisy_map("gaussian", 100, seed=3), vector("gaussian"), box("gaussian")
    fit("gaussian", spectra, start, *limits, progress=lambda _done: threads.append(threads[0]))
    assert set(threads[1:]) == {1} and threads[0] == 8


@pytest.mark.parametrize("shape", SHAPES)
def test_an_unusable_spectrum_does_not_disturb_the_others(shape):
    spectra, start, limits = noisy_map(shape, 80, seed=5), vector(shape), box(shape)
    expected = fit(shape, spectra, start, *limits)
    spoiled = spectra.copy()
    spoiled[5], spoiled[17, 100], spoiled[41, 3] = np.nan, np.nan, np.inf     # not fitted
    spoiled[40], spoiled[70] = 0.0, 1234.0                                    # nothing to see

    result = fit(shape, spoiled, start, *limits)
    others = np.setdiff1d(np.arange(80), [5, 17, 40, 41, 70])
    np.testing.assert_array_equal(result.params[others], expected.params[others])
    assert np.isnan(result.params[[5, 17, 41]]).all() and np.isinf(result.ssr[[5, 17, 41]]).all()
    heights = result.params[40, 0:-1:per_peak(shape)]
    assert np.abs(heights).max() < 1e-6, "no band can come out of a spectrum of zeros"


@pytest.mark.parametrize("shape", SHAPES)
def test_the_height_and_baseline_of_the_start_do_not_matter(shape):
    y, limits = spectrum(shape, vector(shape)) + np.random.default_rng(6).normal(0.0, 8.0, len(X)), box(shape)
    results = []
    for height, baseline in ((1.0, 0.0), (0.0, -400.0), (1e6, 900.0), (-50.0, 1e7)):
        start = displaced(shape, vector(shape))
        start[0:-1:per_peak(shape)], start[-1] = height, baseline
        results.append(fit(shape, y, start, *limits).params)
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])


def test_a_finite_spectrum_always_gets_a_finite_result():
    """A narrow peak in a hole of the axis touches no point: its height is 0, not a NaN."""
    axis = X[(X < 400.0) | (X > 500.0)]
    y = 40.0 + 500.0 * 0.5 ** ((2.0 * (axis - 350.0) / 7.0) ** 2)
    start = vector("gaussian", [(1.0, 350.0, 7.0), (1.0, 450.0, 3.0)])
    lo, hi = box("gaussian", (350.0, 450.0))
    result = engine.fit_batch(axis, y[None], "gaussian", [start[None]], lo[None], hi[None])
    assert np.isfinite(result.params).all()


# ───────────────────────── limits ─────────────────────────

@pytest.mark.parametrize("shape", SHAPES)
def test_nothing_ever_leaves_its_limits(shape):
    """Windows from the size of a rounding error to a wide one, mostly without the truth
    inside, some of zero width: a value may touch a limit, never pass it."""
    rng, count, size = np.random.default_rng(7), 400, per_peak(shape)
    truth = np.repeat(vector(shape, PEAKS[1:])[None], count, axis=0)
    truth[:, 1:-1:size] += rng.uniform(-30.0, 30.0, (count, 2))
    y = np.array([spectrum(shape, p) for p in truth]) + rng.normal(0.0, 5.0, (count, len(X)))
    width = np.maximum(np.abs(truth), 1.0) * 10.0 ** rng.uniform(-15.5, 0.0, truth.shape)
    width[:, 1:-1:size] *= 0.05                  # the centres stay on the data, as in every real fit
    width[rng.random(truth.shape) < 0.1] = 0.0
    lo = truth + width * rng.uniform(-3.0, 2.0, truth.shape)
    lo[:, 2:-1:size] = np.maximum(lo[:, 2:-1:size], 2.0)
    if size == 4:
        lo[:, 3:-1:size] = np.clip(lo[:, 3:-1:size], 0.0, 1.0)
    hi = lo + width

    result = fit(shape, y, truth, lo, hi)
    snapped, _ = engine.snap_to_limits(X, y, shape, result, lo, hi)
    for params in (result.params, snapped.params):
        assert ((params >= lo) & (params <= hi)).all()


def test_a_parameter_held_by_a_limit_ends_exactly_on_it():
    """385.9997 for a limit of 386 looks like a limit that was not respected."""
    y = (spectrum("lorentzian", vector("lorentzian")) + np.random.default_rng(8).normal(0.0, 5.0, len(X)))[None]
    lo, hi = (v[None] for v in box("lorentzian"))
    hi[0, 4] = 405.0                             # the band is at 408.7
    result = fit("lorentzian", y, vector("lorentzian"), lo, hi)
    snapped, at_limit = engine.snap_to_limits(X, y, "lorentzian", result, lo, hi)
    assert snapped.params[0, 4] == 405.0
    assert np.flatnonzero(at_limit[0]).tolist() == [4]


def test_a_band_that_is_not_there_gets_a_height_of_exactly_zero():
    """1e-25 counts would give an amplitude ratio of 1e+27 in a map."""
    y = spectrum("lorentzian", vector("lorentzian", [PEAKS[0], (-60.0, 460.0, 10.0)]))[None]     # a dip
    lo, hi = (v[None] for v in box("lorentzian", (382.3, 460.0)))
    result = fit("lorentzian", y, vector("lorentzian", [PEAKS[0], (1.0, 460.0, 10.0)]), lo, hi)
    snapped, at_limit = engine.snap_to_limits(X, y, "lorentzian", result, lo, hi)
    assert snapped.params[0, 3] == 0.0 and at_limit[0, 3]


def test_a_good_value_close_to_a_limit_is_left_where_it_is():
    truth = vector("lorentzian")
    lo, hi = (v[None] for v in box("lorentzian"))
    hi[0, 1] = truth[1] + 0.01
    y = spectrum("lorentzian", truth)[None]
    result = fit("lorentzian", y, truth, lo, hi)
    snapped, at_limit = engine.snap_to_limits(X, y, "lorentzian", result, lo, hi)
    np.testing.assert_allclose(snapped.params[0], truth, rtol=1e-6)
    assert not at_limit.any()


def test_a_fixed_parameter_keeps_its_value_and_is_not_reported_as_at_a_limit():
    y = spectrum("gaussian", vector("gaussian"))[None]
    lo, hi = (v[None] for v in box("gaussian"))
    lo[0, 1] = hi[0, 1] = 383.1
    result = fit("gaussian", y, vector("gaussian"), lo, hi)
    snapped, at_limit = engine.snap_to_limits(X, y, "gaussian", result, lo, hi)
    assert snapped.params[0, 1] == 383.1 and not at_limit[0, 1]
    np.testing.assert_allclose(snapped.params[0, 7], PEAKS[2][1], atol=0.05)     # the others are still fitted


# ───────────────────────── starts ─────────────────────────

def test_the_start_finds_the_heights_and_the_baseline_by_itself():
    truth = vector("voigt")
    start = truth.copy()
    start[0:-1:4], start[-1] = 0.0, 0.0
    lo, hi = (v[None] for v in box("voigt"))
    found = engine.linear_start(X, spectrum("voigt", truth)[None], "voigt", start[None], lo, hi)
    np.testing.assert_allclose(found[0], truth, rtol=1e-8)


def test_the_heights_of_the_start_are_the_best_ones_within_their_limits():
    truth = vector("lorentzian")
    lo, hi = (v[None] for v in box("lorentzian"))
    hi[0, 0] = 500.0                             # the first band is 800 high
    y = spectrum("lorentzian", truth)
    found = engine.linear_start(X, y[None], "lorentzian", truth[None], lo, hi)[0]

    linear = [0, 3, 6, 9]
    basis = [curve("lorentzian", 1.0, *peak[1:3]) for peak in PEAKS] + [np.ones(len(X))]
    best = lsq_linear(np.column_stack(basis), y, bounds=(lo[0, linear], hi[0, linear])).x
    np.testing.assert_allclose(found[linear], best, rtol=1e-3)


def test_the_automatic_starts_are_repeatable_and_cover_the_window():
    lo, hi = box("lorentzian")
    starts = np.array(engine.spread_starts(lo, hi, "lorentzian", 12))
    np.testing.assert_array_equal(starts, engine.spread_starts(lo, hi, "lorentzian", 12))
    assert starts.shape == (12, len(lo)) and ((starts >= lo) & (starts <= hi)).all()
    place = (starts[:, 1::3] - lo[1::3]) / (hi - lo)[1::3]
    for third in range(3):
        assert ((place >= third / 3) & (place <= (third + 1) / 3)).any(axis=0).all()


# ───────────────────────── stored results ─────────────────────────

@pytest.mark.parametrize("shape, slot", [("lorentzian", 1 / 2), ("gaussian", 1 / 2.3548200450309493), ("voigt", 1)])
def test_a_stored_result_has_four_numbers_per_peak_and_reads_back_unchanged(shape, slot):
    params = vector(shape)
    stored = engine.params_to_popt(shape, params)
    expected = [v for height, centre, fwhm, eta in PEAKS
                for v in (height, centre, fwhm * slot, eta if shape == "voigt" else 0.0)] + [BASELINE]
    np.testing.assert_allclose(stored, expected, rtol=1e-12)
    np.testing.assert_allclose(engine.popt_to_params(shape, stored), params, rtol=1e-12)


def test_the_offset_per_peak_of_old_results_goes_into_the_baseline():
    params = engine.popt_to_params("lorentzian", [800.0, 382.0, 2.5, 7.0, 600.0, 408.0, 3.0, 4.0, 20.0])
    np.testing.assert_allclose(params, [800.0, 382.0, 5.0, 600.0, 408.0, 6.0, 31.0])


@pytest.mark.parametrize("length", [0, 1, 4, 8])
def test_a_stored_result_of_the_wrong_length_is_refused(length):
    with pytest.raises(ValueError, match="4 numbers per peak"):
        engine.popt_to_params("lorentzian", [1.0] * length)


# ───────────────────────── long jobs ─────────────────────────

def test_the_progress_only_grows_and_ends_at_one():
    seen = []
    fit("lorentzian", noisy_map("lorentzian", 200, seed=9), vector("lorentzian"), *box("lorentzian"),
        progress=seen.append)
    assert len(seen) > 1 and seen == sorted(seen) and seen[-1] == 1.0


def test_a_cancelled_job_leaves_no_made_up_numbers():
    result = fit("lorentzian", noisy_map("lorentzian", 10, seed=10), vector("lorentzian"), *box("lorentzian"),
                 cancelled=lambda: True)
    assert np.isnan(result.params).all() and np.isinf(result.ssr).all() and not result.converged.any()
