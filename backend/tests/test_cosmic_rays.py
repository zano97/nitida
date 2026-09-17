"""Cosmic-ray removal must never clip a real Raman band.

Until v2.1.1 ``remove_cosmic_rays`` (on by default for the fit, the map workers, the plots and
MVA) accepted a candidate on the Laplacian z-score alone. That score only says "the curvature here
is large compared with the noise", which is just as true at the apex of any intense band
(curvature ~ 8 * height / FWHM^2), so real bands were flattened:

  * tester file (Renishaw frame series, 21x21 graphene map, 1024 points, ~3.7 cm^-1 per point):
    pixel (10,10) G band 4215 -> 1063 counts, 2-Lorentzian fit R^2 0.65 -> 0.17; 69 of the 81
    pixels with a clear G band lost > 30 % of it, and the 2nd-order Si band (~960 cm^-1) was
    rewritten in 349 of 441 spectra;
  * synthetic: 53 % of all real bands were clipped, and for intense ones the rate GREW with the
    width (93 % at FWHM 12 samples) — it was never just a coarse-sampling problem.

The fix validates every candidate by its shape in the intensity domain. These tests pin both sides:
real bands of any width / intensity / line shape / sub-pixel position are left untouched, and
genuine 1-2 sample spikes and flat streaks are still removed.
"""
import math
import os
import pathlib

import numpy as np
import pytest

from core.peak_detection import remove_cosmic_rays

N = 1024
STEP = 4.2                                   # cm^-1 per sample: the tester's coarse grating
SHIFT = 590.0 + STEP * np.arange(N)
BASE = 700.0
SIGMA = math.sqrt(BASE)                      # shot noise of the baseline


def lorentz(x, c, w):
    return 1.0 / (1.0 + ((x - c) / (w / 2.0)) ** 2)


def gauss(x, c, w):
    return np.exp(-4.0 * math.log(2.0) * ((x - c) / w) ** 2)


def pvoigt(x, c, w):
    return 0.5 * lorentz(x, c, w) + 0.5 * gauss(x, c, w)


SHAPES = {"lorentz": lorentz, "gauss": gauss, "pvoigt": pvoigt}


def spectrum(bands, seed, base=BASE):
    """Baseline + bands [(centre_index, fwhm_samples, height, shape)] with shot noise."""
    x = np.arange(N, dtype=float)
    clean = np.full(N, float(base))
    for c, w, h, shape in bands:
        clean = clean + h * SHAPES[shape](x, c, w)
    rng = np.random.default_rng(seed)
    return clean + rng.normal(0.0, 1.0, N) * np.sqrt(clean)


def clean(y):
    shift, out = remove_cosmic_rays(SHIFT, y.copy())
    assert shift is SHIFT
    return out


def untouched(raw, cleaned, lo, hi):
    return bool(np.array_equal(raw[lo:hi], cleaned[lo:hi]))


# ───────────────────────── real bands are never clipped ─────────────────────────

@pytest.mark.parametrize("phase", [0.0, 0.25, 0.5, 0.75])
@pytest.mark.parametrize("seed", range(5))
def test_coarsely_sampled_narrow_lorentzian_keeps_its_height(phase, seed):
    """The reported case: FWHM ~20 cm^-1 sampled every ~4.2 cm^-1 (4.8 samples), ~3500 counts on a
    ~700-count baseline. It used to lose 75 % of its height."""
    c = 235 + phase
    y = spectrum([(c, 20.0 / STEP, 3500.0, "lorentz")], seed)
    out = clean(y)
    lo, hi = int(c) - 20, int(c) + 21
    assert out[lo:hi].max() - BASE >= 0.95 * (y[lo:hi].max() - BASE)
    assert untouched(y, out, lo, hi)


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("snr", [30, 150, 2000])
@pytest.mark.parametrize("phase", [0.0, 0.2, 0.35, 0.5])
def test_narrowest_supported_band_is_untouched(shape, snr, phase):
    """FWHM 2.5 samples — the resolution limit of a spectrometer — at any sub-pixel position."""
    c = 400 + phase
    y = spectrum([(c, 2.5, snr * SIGMA, shape)], seed=int(snr + 100 * phase))
    assert untouched(y, clean(y), int(c) - 12, int(c) + 13)


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("width", [4.0, 6.0, 12.0, 20.0, 40.0])
@pytest.mark.parametrize("snr", [150, 2000])
def test_intense_bands_of_any_width_are_untouched(shape, width, snr):
    """The old filter clipped MORE the wider an intense band was (93 % at 12 samples)."""
    c = 500.3
    y = spectrum([(c, width, snr * SIGMA, shape)], seed=int(width * 7 + snr))
    lo, hi = int(c - 4 * width) - 5, int(c + 4 * width) + 6
    assert untouched(y, clean(y), max(lo, 0), min(hi, N))


@pytest.mark.parametrize("separation", [3.15, 3.34, 4.0, 6.0])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_close_doublet_and_its_valley_are_untouched(separation, shape):
    """Two narrow bands of similar height: neither the weaker one (its baseline window lands on
    the stronger) nor the 1-sample valley between two flat-looking tops is a glitch."""
    c = 300.4
    h = 2000 * SIGMA
    y = spectrum([(c, 2.5, h, shape), (c + separation, 2.6, 0.94 * h, shape)], seed=int(separation * 100))
    assert untouched(y, clean(y), int(c) - 15, int(c + separation) + 16)


def test_saturated_flat_top_is_untouched():
    """A saturated band has a flat top but gentle shoulders — it is not a streak."""
    x = np.arange(N, dtype=float)
    band = 500 * SIGMA * lorentz(x, 600.3, 8.0)
    sat = np.minimum(BASE + band, BASE + 0.8 * band.max())
    rng = np.random.default_rng(11)
    y = sat + rng.normal(0.0, 1.0, N) * np.sqrt(sat)
    assert untouched(y, clean(y), 560, 641)


def test_band_on_a_steep_fluorescence_slope_is_untouched():
    x = np.arange(N, dtype=float)
    base = 500.0 + 6.0 * x                                   # steep background
    sig = base + 300 * math.sqrt(3000) * pvoigt(x, 420.5, 3.0)
    rng = np.random.default_rng(3)
    y = sig + rng.normal(0.0, 1.0, N) * np.sqrt(sig)
    assert untouched(y, clean(y), 400, 441)


def test_pure_noise_is_untouched():
    y = spectrum([], seed=21)
    assert np.array_equal(clean(y), y)


# ───────────────────────── genuine cosmic rays are still removed ─────────────────────────

def _assert_removed(raw_without, spiked, cleaned, idx, height):
    for i in idx:
        assert abs(cleaned[i] - raw_without[i]) < 0.2 * height, f"sample {i} still carries the ray"
    far = np.ones(N, bool)
    far[min(idx) - 3:max(idx) + 4] = False
    assert np.array_equal(cleaned[far], spiked[far]), "samples away from the ray were modified"


@pytest.mark.parametrize("height_sigma", [30, 100, 1000])
@pytest.mark.parametrize("position", [50, 511, 900])
def test_single_sample_spike_is_removed(height_sigma, position):
    y = spectrum([], seed=height_sigma + position)
    spiked = y.copy()
    spiked[position] += height_sigma * SIGMA
    _assert_removed(y, spiked, clean(spiked), [position], height_sigma * SIGMA)


@pytest.mark.parametrize("second", [1.0, 0.7, 0.3])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("height_sigma", [30, 100, 1000])
def test_two_sample_spike_is_removed(second, mirrored, height_sigma):
    """Charge shared between two pixels, in any proportion and either order."""
    y = spectrum([], seed=int(10 * second) + height_sigma)
    h = height_sigma * SIGMA
    prof = [second * h, h] if mirrored else [h, second * h]
    spiked = y.copy()
    spiked[640:642] += prof
    _assert_removed(y, spiked, clean(spiked), [640, 641], h)


def test_flat_three_sample_streak_is_removed():
    y = spectrum([], seed=5)
    h = 100 * SIGMA
    spiked = y.copy()
    spiked[300:303] += h * np.array([0.9, 1.0, 0.85])
    _assert_removed(y, spiked, clean(spiked), [300, 301, 302], h)


@pytest.mark.parametrize("seed", range(4))
def test_ray_removed_while_the_narrow_band_next_to_it_survives(seed):
    """The scenario from the bug report in one spectrum: a coarsely sampled narrow band plus a true
    1-sample cosmic ray elsewhere."""
    c = 235.37
    y = spectrum([(c, 20.0 / STEP, 3500.0, "lorentz")], seed)
    spiked = y.copy()
    spiked[700] += 60 * SIGMA
    out = clean(spiked)
    assert untouched(spiked, out, int(c) - 20, int(c) + 21)
    assert abs(out[700] - y[700]) < 0.2 * 60 * SIGMA


def test_ray_on_top_of_a_band_is_removed_and_the_band_is_restored():
    """A ray much taller than the band it hit: the band must come back, not a flattened top."""
    c = 450.0
    band_h = 200 * SIGMA
    y = spectrum([(c, 8.0, band_h, "lorentz")], seed=9)
    spiked = y.copy()
    spiked[450] += 5 * band_h
    out = clean(spiked)
    assert abs(out[450] - y[450]) < 0.10 * band_h
    assert untouched(spiked, out, 300, 440) and untouched(spiked, out, 461, 600)


def test_dead_pixel_is_removed_but_a_real_valley_is_not():
    y = spectrum([], seed=13, base=3000.0)
    dead = y.copy()
    dead[512] -= 0.6 * 3000.0
    out = clean(dead)
    assert abs(out[512] - y[512]) < 0.2 * 0.6 * 3000.0
    far = np.ones(N, bool)
    far[509:516] = False
    assert np.array_equal(out[far], dead[far])


# ───────────────────────── API contract (callers pass defaults everywhere) ─────────────────────────

def test_input_is_not_modified_and_a_float_array_of_the_same_length_is_returned():
    y = spectrum([], seed=1)
    y[100] += 80 * SIGMA
    before = y.copy()
    shift, out = remove_cosmic_rays(SHIFT, y)
    assert shift is SHIFT and np.array_equal(y, before)
    assert out.dtype == float and out.shape == y.shape and out is not y


def test_integer_counts_lists_short_and_nan_inputs_do_not_crash():
    ints = np.round(spectrum([(300.2, 5.0, 4000.0, "lorentz")], seed=2)).astype(np.int64)
    ints[800] += 5000
    _, out = remove_cosmic_rays(SHIFT, ints)
    assert out.dtype == float and abs(out[800] - BASE) < 1000 and out[295:306].max() > 0.95 * ints[295:306].max()
    _, as_list = remove_cosmic_rays(list(SHIFT), [float(v) for v in ints])
    assert np.allclose(as_list, out)
    short = np.array([1.0, 50.0, 1.0, 1.0, 1.0, 1.0])
    assert remove_cosmic_rays(short, short)[1] is short          # < 7 samples: returned as is
    flat = np.full(64, 5.0)
    assert np.array_equal(remove_cosmic_rays(flat, flat)[1], flat)
    with_nan = spectrum([], seed=4)
    with_nan[10] = np.nan
    assert len(remove_cosmic_rays(SHIFT, with_nan)[1]) == N


# ───────────────────────── the tester's real map (skipped when the file is not around) ─────────────────────────

# The tester's Renishaw frame series (441 frames x 1024 points, 21x21 map). Not in the repo:
# point NITIDA_TESTER_FRAME_SERIES at it to run the two real-data tests, otherwise they skip.
_TESTER = pathlib.Path(os.environ.get(
    "NITIDA_TESTER_FRAME_SERIES",
    "/Volumes/Extreme_SSD/Dottorato/Programmi/2025/Programs/Belnet FileSender Transfer/"
    "Graphene bulk/BEC_Gr_2.txt"))


@pytest.fixture(scope="module")
def tester_map():
    if not _TESTER.is_file():
        pytest.skip(f"tester frame series not available ({_TESTER}); set NITIDA_TESTER_FRAME_SERIES")
    from io_utils.file_loader import process_frame_series
    return process_frame_series(_TESTER.read_text(errors="replace"))[0]


def _pixel(df, x, y):
    g = df[(df.x == x) & (df.y == y)].sort_values("Raman_shift")
    return g.Raman_shift.to_numpy(float), g.Intensity.to_numpy(float)


def test_tester_pixel_10_10_keeps_its_g_band(tester_map):
    shift, raw = _pixel(tester_map, 10, 10)
    _, out = remove_cosmic_rays(shift, raw.copy())
    g = (shift > 1500) & (shift < 1650)
    assert raw[g].max() == pytest.approx(4215.0)
    assert out[g].max() == raw[g].max()                      # was 1063 after the old filter
    assert np.array_equal(out[g], raw[g])


def test_tester_map_keeps_every_real_band(tester_map):
    bands = {"Si 2nd order": (900, 1020), "G": (1520, 1640), "2D": (2600, 2800)}
    checked = {name: 0 for name in bands}
    for (_x, _y), grp in tester_map.groupby(["x", "y"], sort=True):
        grp = grp.sort_values("Raman_shift")
        shift = grp.Raman_shift.to_numpy(float)
        raw = grp.Intensity.to_numpy(float)
        _, out = remove_cosmic_rays(shift, raw.copy())
        for name, (lo, hi) in bands.items():
            m = (shift >= lo) & (shift <= hi)
            side = ((shift >= lo - 80) & (shift < lo)) | ((shift > hi) & (shift <= hi + 80))
            floor = np.median(raw[side])
            height = raw[m].max() - floor
            if height > 500:
                checked[name] += 1
                assert out[m].max() - floor >= 0.95 * height, f"{name} clipped at pixel ({_x}, {_y})"
    assert checked["G"] >= 80 and checked["Si 2nd order"] >= 300


# ───────────── v2.1.3: cases an adversarial review found the first shape check still failed ─────────────

def _ray(y, at, profile, height):
    out = y.copy()
    out[at:at + len(profile)] += height * np.asarray(profile, dtype=float)
    return out


@pytest.mark.parametrize("offset", [1, 2])
@pytest.mark.parametrize("width", [3.0, 5.0, 8.0])
def test_dead_pixel_next_to_a_band_apex_does_not_cost_the_band(offset, width):
    """A detector defect sits at the same index in EVERY spectrum of a map, so reading the band's
    own apex as a "spike wall" destroyed that band across the whole map."""
    c = 400.0
    y = spectrum([(c, width, 300 * SIGMA, "lorentz")], seed=int(width * 10 + offset))
    apex = int(np.argmax(y[380:421])) + 380
    dead = y.copy()
    dead[apex + offset] = 0.2 * BASE                     # cold / dead pixel
    out = clean(dead)
    assert out[apex] == dead[apex], "the band apex was rewritten"


@pytest.mark.parametrize("spacing", [3.5, 4.0, 4.5])
@pytest.mark.parametrize("shape", ["gauss", "lorentz"])
def test_three_close_lines_keep_their_middle_one(spacing, shape):
    """Both baseline windows of the middle line sit in a valley, so its shoulders read as
    "at baseline" — the middle line of a triplet was erased."""
    c, w, h = 300.0, 2.7, 5000.0
    y = spectrum([(c - spacing, w, h, shape), (c, w, h, shape), (c + spacing, w, h, shape)],
                 seed=int(spacing * 10))
    assert untouched(y, clean(y), int(c - 3 * spacing) - 6, int(c + 3 * spacing) + 7)


@pytest.mark.parametrize("seed", range(4))
def test_low_count_poisson_band_is_kept(seed):
    """60 counts on a 0.5-count baseline: the shoulder's own shot noise is larger than the
    read-noise margin, so the band was clipped."""
    x = np.arange(N, dtype=float)
    clean_sig = 0.5 + 60.0 * gauss(x, 500.3, 2.6)
    rng = np.random.default_rng(seed)
    y = rng.poisson(clean_sig).astype(float)
    assert untouched(y, clean(y), 480, 521)


@pytest.mark.parametrize("ceiling_fraction", [0.15, 0.3, 0.6])
def test_saturated_narrow_band_is_kept(ceiling_fraction):
    """A clipped narrow line is a plateau with steep walls — it must not read as a streak."""
    x = np.arange(N, dtype=float)
    band = 40000.0 * gauss(x, 600.4, 2.8)
    sat = np.minimum(BASE + band, BASE + ceiling_fraction * band.max())
    rng = np.random.default_rng(int(ceiling_fraction * 100))
    y = sat + rng.normal(0.0, 1.0, N) * np.sqrt(sat)
    assert untouched(y, clean(y), 560, 641)


def test_step_edge_with_a_ray_next_to_it_is_not_smeared():
    """A ray three samples before a detector/stitching step: repairing across the step drew a ramp."""
    y = spectrum([], seed=3)
    y[520:] += 300 * SIGMA                               # the step
    spiked = _ray(y, 517, [1.0, 0.5], 60 * SIGMA)
    out = clean(spiked)
    assert np.array_equal(out[520:530], spiked[520:530]), "the step itself was rewritten"
    assert out.min() > 0


@pytest.mark.parametrize("gap", [2, 3, 4])
def test_two_rays_a_few_samples_apart_are_removed_without_inventing_structure(gap):
    y = spectrum([], seed=gap)
    h = 200 * SIGMA
    spiked = y.copy()
    spiked[400] += h
    spiked[400 + gap] += h
    out = clean(spiked)
    assert out.min() > 0, "negative intensity was written"
    zone = slice(395, 411)
    assert np.max(out[zone] - y[zone]) < 0.2 * h, "a residue was left where the rays were"
    assert np.min(out[zone] - y[zone]) > -0.2 * h, "a dip was carved where the rays were"


def test_a_ray_and_a_dead_pixel_together_never_produce_negative_values():
    y = spectrum([], seed=8, base=50.0)
    spiked = y.copy()
    spiked[300:302] += 1000 * math.sqrt(50.0) * np.array([1.0, 0.5])
    spiked[304] = 0.0                                    # dead pixel two samples later
    out = clean(spiked)
    assert out.min() >= 0.0, f"negative intensity: {out.min():.1f}"


def test_ray_on_a_fluorescence_slope_is_still_removed():
    x = np.arange(N, dtype=float)
    base = 500.0 + 4.0 * x
    rng = np.random.default_rng(5)
    y = base + rng.normal(0.0, 1.0, N) * np.sqrt(base)
    h = 60 * math.sqrt(base[700])
    spiked = y.copy()
    spiked[700] += h
    assert abs(clean(spiked)[700] - y[700]) < 0.2 * h


def test_result_does_not_depend_on_the_axis_direction():
    """Some vendor exports store the spectrum descending; both must clean to the same values."""
    y = spectrum([(300.2, 6.0, 2000.0, "lorentz")], seed=2)
    y[700] += 80 * SIGMA
    up = remove_cosmic_rays(SHIFT, y.copy())[1]
    down = remove_cosmic_rays(SHIFT[::-1], y[::-1].copy())[1][::-1]
    assert np.allclose(up, down, atol=1e-9)


def test_a_second_pass_over_a_cleaned_spectrum_changes_nothing():
    y = spectrum([(300.2, 5.0, 3000.0, "lorentz")], seed=6)
    for at, prof, h in ((150, [1.0], 300), (600, [1.0, 0.6], 80), (820, [0.9, 1.0, 0.85], 120)):
        y = _ray(y, at, prof, h * SIGMA)
    once = clean(y)
    assert np.array_equal(clean(once), once)
