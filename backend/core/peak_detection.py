"""
Peak detection and cosmic ray removal for Raman spectroscopy.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.signal import find_peaks, peak_widths


# ── Cosmic-ray removal ──────────────────────────────────────────────────────────────────────────
# The Laplacian z-score only says "the curvature here is large compared with the noise". The apex of
# ANY intense Raman band satisfies that (curvature ~ 8 * height / FWHM^2), so on its own it cannot
# tell a band from a cosmic ray — it used to clip the G band of graphene and the 2nd-order Si band.
# What does differ is the shape on the pixel scale:
#   * a cosmic ray deposits charge in 1-2 detector pixels (sometimes a short flat streak) and has
#     vertical walls;
#   * a Raman band is the sample's line shape convolved with the instrument response, so it is
#     smooth: FWHM >= ~2.5 px. For every Lorentzian / Gaussian / Voigt of that width, at every
#     sub-pixel position, BOTH neighbours of the highest sample keep >= 41 % of its height.
# The threshold sits between that bound and the cosmic-ray value (0), and a shoulder only counts as
# "missing" when it is _CR_N_SIGMA noise sigmas below the limit, so noise errs towards keeping data.
_CR_MIN_SHOULDER = 0.35   # real bands >= 0.41; a 1-2 px cosmic ray has a neighbour at baseline (0)
_CR_WALL = 0.20           # flat streaks: a shoulder below this is a vertical wall (smooth tops >= 0.31)
_CR_FLAT = 0.75           # flat streaks: every top sample is at least this fraction of the maximum
_CR_N_SIGMA = 3.0
_CR_MIN_SNR = 5.0         # a spike must stand this many noise sigmas above its local baseline


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """(first, last) index of every run of True in mask."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(np.r_[idx[0], idx[cuts + 1]].tolist(), np.r_[idx[cuts], idx[-1]].tolist()))


def _floor_outside(v: np.ndarray, a: int, b: int, gap: int, width: int) -> Optional[float]:
    """Lowest sample in the two windows just outside [a, b].

    Deliberately a LOWER bound of the local baseline: a neighbouring band inside a window can only
    raise the measured shoulders, so contamination errs towards keeping a real peak, never clipping it.
    """
    n = len(v)
    vals = []
    for lo, hi in ((a - gap - width, a - gap - 1), (b + gap + 1, b + gap + width)):
        lo, hi = max(lo, 0), min(hi, n - 1)
        if hi >= lo:
            vals.append(float(v[lo:hi + 1].min()))
    return min(vals) if vals else None


def _local_sigma(lap: np.ndarray, p: int, fallback: float) -> float:
    """Noise sigma near p from the Laplacian (Var[L] = 6 sigma^2); never below the global estimate.

    Shot noise grows with the signal, so the noise on top of a band exceeds the baseline's.
    """
    lo, hi = max(p - 25, 1), min(p + 25, len(lap) - 2)
    w = np.abs(np.r_[lap[lo:max(p - 4, lo)], lap[min(p + 5, hi):hi + 1]])
    if w.size < 8:
        return fallback
    return max(fallback, float(np.median(w)) / 0.6745 / np.sqrt(6.0))


def _cosmic_extent(v: np.ndarray, lap: np.ndarray, p: int, sigma_g: float,
                   max_top: int) -> Optional[Tuple[int, int]]:
    """(first, last) sample of a genuine cosmic ray at candidate p, or None if p is a real band."""
    n = len(v)
    for _ in range(3):                                   # settle on the local maximum
        if 0 < p < n - 1 and max(v[p - 1], v[p + 1]) > v[p]:
            p += 1 if v[p + 1] > v[p - 1] else -1
    if p < 2 or p > n - 3 or max(v[p - 1], v[p + 1]) > v[p]:
        return None

    base = _floor_outside(v, p - 1, p + 1, gap=0, width=3)
    if base is None:
        return None
    amp = v[p] - base
    sigma = _local_sigma(lap, p, sigma_g)
    if amp < _CR_MIN_SNR * sigma:
        return None
    noise = _CR_N_SIGMA * 1.5 * sigma / amp
    rel = lambda i: (v[i] - base) / amp

    # (a) isolated 1-2 px spike: a neighbour of the highest sample sits at the local baseline
    left, right = rel(p - 1), rel(p + 1)
    if min(left, right) + noise < _CR_MIN_SHOULDER:
        return (p - 1 if left >= 0.5 else p), (p + 1 if right >= 0.5 else p)

    # (b) flat-topped streak: every top sample near the maximum AND a vertical wall on both sides.
    #     A smooth band with a top that flat necessarily has gentle shoulders; so does a saturated one.
    a = p
    while a > 0 and p - a < max_top and rel(a - 1) >= 0.5:
        a -= 1
    b = p
    while b < n - 1 and b - p < max_top and rel(b + 1) >= 0.5:
        b += 1
    if b - a + 1 > max_top or a < 1 or b > n - 2:
        return None
    wide = _floor_outside(v, a, b, gap=1, width=3)
    if wide is None:
        return None
    amp_w = v[p] - wide
    if amp_w < _CR_MIN_SNR * sigma:
        return None
    relw = lambda i: (v[i] - wide) / amp_w
    if (min(relw(i) for i in range(a, b + 1)) >= _CR_FLAT
            and max(relw(a - 1), relw(b + 1)) + _CR_N_SIGMA * 1.5 * sigma / amp_w < _CR_WALL):
        return a, b
    return None


def _is_dead_pixel(y: np.ndarray, lap: np.ndarray, p: int, sigma_g: float) -> bool:
    """A single-sample downward glitch (dead pixel / over-subtracted hot pixel) on a locally level
    stretch: all six neighbours p±1..3 agree with each other to within a fraction of the depth.

    The valley between two close real bands never qualifies — even when both tops straddle two
    pixels and look level next to the valley, their outer flanks fall away within those samples.
    """
    n = len(y)
    if p < 3 or p > n - 4:
        return False
    around = np.r_[y[p - 3:p], y[p + 1:p + 4]]
    depth = float(around.min() - y[p])
    sigma = _local_sigma(lap, p, sigma_g)
    if depth < _CR_MIN_SNR * sigma:
        return False
    return float(around.max() - around.min()) + _CR_N_SIGMA * 1.5 * sigma < _CR_MIN_SHOULDER * depth


def _fill_gap(cleaned: np.ndarray, a: int, b: int) -> None:
    """Replace cleaned[a..b] in place from the clean samples on either side."""
    n = len(cleaned)
    if b - a + 1 <= 3 and a >= 2 and b <= n - 3:
        # short gap: a cubic through two clean points per side keeps the curvature of a band's top
        # or flank, so a ray that hit a real peak does not flatten it
        nodes = [a - 2, a - 1, b + 1, b + 2]
        coef = np.polyfit(np.array(nodes, dtype=float) - a, cleaned[nodes], 3)
        cleaned[a:b + 1] = np.polyval(coef, np.arange(a, b + 1, dtype=float) - a)
        return
    left = [cleaned[i] for i in (a - 1, a - 2) if i >= 0]
    right = [cleaned[i] for i in (b + 1, b + 2) if i < n]
    if left and right:
        lm, rm = float(np.mean(left)), float(np.mean(right))
        t = (np.arange(a, b + 1) - a + 1) / ((b - a + 1) + 2)
        cleaned[a:b + 1] = lm * (1 - t) + rm * t
    elif left or right:
        cleaned[a:b + 1] = float(np.mean(left or right))


def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray,
                       threshold: float = 6.0, max_width: int = 7,
                       n_passes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from a Raman spectrum without touching real Raman bands.

    Two stages per pass:

    1. *Candidates* — local minima of the second derivative (discrete Laplacian) whose robust,
       MAD-based z-score exceeds ``threshold``. This is sensitive to spikes but just as sensitive
       to the apex of any intense band, so a candidate is never removed on this evidence alone.
    2. *Shape validation in the intensity domain* — a candidate is a cosmic ray only if it is
       (a) a 1-2 sample spike with a neighbour of its highest sample at the local baseline, or
       (b) a short flat-topped streak with a vertical wall on both sides.
       A Raman band is smooth on the pixel scale (FWHM >= ~2.5 samples), so both neighbours of
       its apex keep >= 41 % of its height and it fails both tests at any width, intensity or
       sub-pixel position — including coarsely sampled narrow bands, doublets and saturated tops.
       Thresholds are noise-aware and err towards keeping data: a weak spike that cannot be told
       from noise-distorted signal is left in place.

    Cosmic rays only add charge, so downward features are left alone except a single dead pixel
    on a locally level stretch. Removed samples (plus one pixel a side, which may hold spilled
    charge) are re-interpolated from their clean neighbours; short gaps use a cubic so that a ray
    which hit a real band does not flatten it. A second pass catches a spike partly masked by an
    adjacent one.

    Features narrower than ~2.5 samples FWHM cannot be distinguished from cosmic rays by shape and
    may be removed; no spectrometer resolves a Raman line that sharply.

    Parameters
    ----------
    raman_shift : array
        Raman shift values (returned unmodified).
    intensity : array
        Intensity values to clean (not modified; a float copy is returned).
    threshold : float
        Modified z-score of the Laplacian above which a sample becomes a candidate. Lower values
        examine more candidates; the shape validation still decides.
    max_width : int
        Widest candidate in Laplacian points. A k-sample streak lights up about k+2 Laplacian
        points, so the default of 7 allows flat streaks up to 5 samples long.
    n_passes : int
        Number of detection-replacement passes.
    """
    n = len(intensity)
    if n < 7:
        return raman_shift, intensity

    cleaned = np.asarray(intensity, dtype=float).copy()
    max_top = max(1, max_width - 2)

    for _pass in range(n_passes):
        # --- 1. Second derivative (discrete Laplacian): L[i] = I[i-1] - 2*I[i] + I[i+1] ---
        lap = np.zeros(n)
        lap[1:-1] = cleaned[:-2] - 2.0 * cleaned[1:-1] + cleaned[2:]

        # --- 2. Robust z-score of |laplacian| (MAD-based) ---
        abs_L = np.abs(lap)
        med = np.median(abs_L)
        mad = np.median(np.abs(abs_L - med))
        if not mad > 1e-10:
            # Perfectly smooth spectrum (synthetic data or already clean), or NaNs
            break
        z = 0.6745 * (abs_L - med) / mad  # modified Z-score
        sigma_g = med / 0.6745 / np.sqrt(6.0)  # noise sigma: Var[L] = 6 sigma^2, median|N| = 0.6745 sigma

        # --- 3. Candidates: local extrema of the signed Laplacian above the threshold ---
        # The apex of a spike (or the corner of a streak) is a sharp negative extremum. Taken one by
        # one, so a ray sitting on an intense band is examined even though the band's own curvature
        # surrounds it.
        hot = np.flatnonzero(z > threshold)
        hot = hot[(hot > 0) & (hot < n - 1)]
        up = hot[(lap[hot] < 0) & (lap[hot] <= lap[hot - 1]) & (lap[hot] <= lap[hot + 1])]
        down = hot[(lap[hot] > 0) & (lap[hot] >= lap[hot - 1]) & (lap[hot] >= lap[hot + 1])]

        # --- 4. Validate each candidate by its shape; mark what really is a cosmic ray ---
        bad = np.zeros(n, dtype=bool)
        for p in down.tolist():
            if _is_dead_pixel(cleaned, lap, p, sigma_g):
                bad[p] = True
        for p in up.tolist():
            if bad[p]:
                continue
            extent = _cosmic_extent(cleaned, lap, p, sigma_g, max_top)
            if extent is not None:
                # +1 pixel a side: the shoulders of a ray may hold spilled charge
                bad[max(extent[0] - 1, 0):min(extent[1] + 1, n - 1) + 1] = True
        if not bad.any():
            break  # nothing detected — done

        # --- 5. Replace each marked run by interpolation from its clean neighbours ---
        for a, b in _runs(bad):
            _fill_gap(cleaned, a, b)

    return raman_shift, cleaned


def detect_peaks(raman_shift: np.ndarray, intensity: np.ndarray,
                 prominence: float = 0.1, width: int = 3,
                 adaptive: bool = True, snr_threshold: float = 3.0) -> List[Dict[str, float]]:
    """Detect peaks in a Raman spectrum with improved sensitivity."""
    intensity_range = np.max(intensity) - np.min(intensity)
    if intensity_range == 0:
        return []

    norm_intensity = (intensity - np.min(intensity)) / intensity_range

    if adaptive:
        diff = np.diff(norm_intensity)
        noise_level = np.median(np.abs(diff - np.median(diff))) * 1.4826

        adaptive_prominence = max(prominence, noise_level * snr_threshold)

        if noise_level > 0.05:
            width = max(2, width - 1)
            adaptive_prominence = min(adaptive_prominence, 0.05)
        else:
            adaptive_prominence = min(adaptive_prominence, prominence)

        prominence = adaptive_prominence

    all_peaks = []
    width_values = [width, max(2, width - 1), width + 1]
    prominence_values = [prominence, prominence * 0.75, prominence * 0.5]

    for w, p in zip(width_values, prominence_values):
        peak_indices, properties = find_peaks(norm_intensity, prominence=p, width=w)

        for i, idx in enumerate(peak_indices):
            pos = raman_shift[idx]
            height = intensity[idx]

            if not any(abs(pos - existing_peak['position']) < 5.0 for existing_peak in all_peaks):
                width_val = 5.0
                try:
                    width_indices = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
                    points_per_cm = len(raman_shift) / (raman_shift[-1] - raman_shift[0])
                    width_val = width_indices / points_per_cm
                except Exception:
                    pass

                all_peaks.append({
                    'position': pos,
                    'height': height,
                    'width': width_val
                })

    all_peaks = sorted(all_peaks, key=lambda x: x['height'], reverse=True)
    return all_peaks


def match_literature_peaks(detected_peaks: List[Dict[str, float]],
                           literature_peaks: List[Dict[str, Any]],
                           tolerance: float = 15.0) -> List[Dict[str, Any]]:
    """Match detected peaks with literature peaks."""
    matched_peaks = []

    for lit_peak in literature_peaks:
        best_match = None
        min_diff = float('inf')

        lit_position = lit_peak.get('position', 0)

        for det_peak in detected_peaks:
            diff = abs(det_peak['position'] - lit_position)
            if diff < tolerance and diff < min_diff:
                min_diff = diff
                best_match = det_peak

        if best_match:
            matched_peak = {
                'position': best_match['position'],
                'literature_position': lit_position,
                'height': best_match['height'],
                'width': best_match['width'],
                'assignment': lit_peak.get('assignment', 'Unknown'),
                'source': lit_peak.get('source', None)
            }
            matched_peaks.append(matched_peak)

    return matched_peaks
