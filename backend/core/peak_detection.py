"""
Peak detection and cosmic ray removal for Raman spectroscopy.
"""

import math
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.signal import find_peaks, peak_widths


# ── Cosmic-ray removal ──────────────────────────────────────────────────────────────────────────
# The Laplacian z-score only says "the curvature here is large compared with the noise". The apex of
# ANY intense Raman band satisfies that (curvature ~ 8 * height / FWHM^2), so it only nominates
# candidates; every candidate is then judged by its SHAPE in the intensity domain:
#   * a cosmic ray deposits charge in 1-2 detector pixels (sometimes a short flat streak or a compact
#     3-pixel blob) and has vertical walls on BOTH sides;
#   * a Raman band is the line shape convolved with the instrument response: FWHM >= ~2.5 samples,
#     and the instrument alone is >= 1.5 samples wide on any dispersive spectrometer - which bounds
#     how peaked a recorded band can be (rule (d)).
# Priorities: (1) never modify a real band, (2) never fabricate structure - an event that cannot be
# removed cleanly is left raw, (3) remove what is unambiguous, (4) repair only from clean samples.
# Every threshold states the bound it comes from.
_CR_MIN_SNR = 5.0         # a spike must stand this many local noise sigmas above its local baseline
_CR_N_SIGMA = 3.0         # a shoulder is "missing" only if it is 3 sigma (x1.5: it is a ratio of two
                          # noisy numbers) below the limit -> noise errs towards keeping data
_CR_MIN_SHOULDER = 0.35   # rule (a): any line with FWHM >= 2.5 samples (symmetric or not) is >= 3.08
                          # samples wide at 35 % of its height, and both neighbours of the apex of a
                          # symmetric one keep >= 41 %; a 1-2 sample ray has both outer neighbours at 0
_CR_ISOLATED = 0.35       # rule (a)/(b): next to a ray the ground is simple. If the samples just outside
                          # spread over > 35 % of the feature's height, the "baseline" is really a valley
                          # between other bands (triplets, forests, dip pairs) and shape means nothing
_CR_COMPACT = 0.15        # rule (c): the most compact real line (Gaussian, FWHM 2.5) is 4.14 samples wide at
                          # 15 % of its height -> >= 4 samples above it; a blob confined to 3 is no line
_CR_FLAT = 0.75           # rule (b): every sample of a streak's top is at least this fraction of it
_CR_WALL = 0.20           # rule (b): smooth (unclipped) tops that flat keep >= 0.31 next to the top
_CR_STRAIGHT = 0.15       # "straight ground": also within 15 % of the feature's height - where bands crowd
                          # (forests) the local sigma is inflated by their curvature and "4 sigma" means nothing
_CR_LEVEL = 5.0           # "level ground": 6-8 samples whose spread is below 5 sigma (pure noise
                          # exceeds that in < 1 % of cases; any band foot > 5 sigma breaks it)
_CR_AROUND = np.array([-5, -4, -3, -2, 2, 3, 4, 5])      # the ground samples around a candidate
_CR_CUT = 0.25            # a wall below 25 % of the sample past it is a cut (dead pixel), not a band sample: the sample
                          # next to a band apex keeps >= 41 % of the apex sample (Gaussian FWHM 2.5, worst phase; Lorentzian 48 %)
# rule (d), rays on STRUCTURED ground (band flank / apex / valley). A recorded spectrum is its content convolved with
# the instrument function. For a Gaussian of std s and ANY non-negative content, log g is exactly quadratic, so
# Cauchy-Schwarz gives u(p) <= K sqrt(u(p-1) u(p+1)) and Hoelder u(p) <= K^2 u(p-1)^(2/3) u(p+2)^(1/3),
# K = exp(1 / (2 s^2)) = 3.43 at FWHM 1.5 samples - reached only by content narrower than the instrument. A
# PROTECTED line (recorded FWHM >= 2.5 after an instrument of FWHM >= 1.5, any asymmetry, any sub-sample position)
# measured from the floor below reaches at most 2.10 / 4.37 at a local maximum (the hard-edged exponential is the
# worst shape; pixel integration 1.93 / 3.70; symmetric lines 1.64); sums of such lines stay below (Monte Carlo).
_CR_BOUND_1 = 2.3         # (d) 1 sample: 2.10 + 10 %
_CR_BOUND_2 = 4.8         # (d) 2 samples: 4.37 + 10 %
_CR_FLOOR_HALF = 12       # (d) floor = lowest sample within +-12, lowering it only makes (d) stricter
_CR_IDEAL_1 = 0.02        # (d) superpositions of such lines stay below the bounds (Monte Carlo, 1.8 M sums of 2-3
_CR_IDEAL_2 = 0.05        # lines, hard-edged shapes, noise-free) once the neighbours get this share of the local range
                          # as tolerance: 1 sample 0.01 suffices, 2 samples 0.04 (x ~1.5-2 margin)
_CR_RETURN = 0.25         # (d) a line's high side runs on through its maximum (second difference there <= 0.074 of
                          # its height); so do a step, a cut-on edge, a plateau corner. A ray passing the bound
                          # stands >= 1 - 1/2.3 = 57 % of its height above that continuation
_CR_SLOPE4 = np.array([-0.3, -0.1, 0.1, 0.3])             # least-squares slope of 4 consecutive values
_CR_CUBIC_MAX_GAP = 5     # a band's curve is bridged up to here (cubic noise gain 1.85 at 5, 2.3 at 7); longer -> raw


def _lagrange(nodes, g: int) -> np.ndarray:
    """Weights of the polynomial through the node offsets (the gap is 0..g-1) evaluated at 0..g-1."""
    xn = np.asarray(nodes, dtype=float); xe = np.arange(g, dtype=float)
    w = np.ones((g, xn.size))
    for j in range(xn.size):
        for k in range(xn.size):
            if k != j:
                w[:, j] *= (xe - xn[k]) / (xn[j] - xn[k])
    return w


def _fill_tables(g: int):
    """For a gap of g samples: cubic weights (nodes -2, -1, g, g+1), quintic weights (-3..-1, g..g+2),
    and in sigmas the noise of the largest cubic-minus-line and quintic-minus-cubic differences."""
    cubic = _lagrange((-2, -1, g, g + 1), g)
    quint = _lagrange((-3, -2, -1, g, g + 1, g + 2), g)
    t = ((np.arange(g) + 1.5) / (g + 2.0))[:, None]              # the line through the two side means
    line = np.hstack([(1 - t) / 2, (1 - t) / 2, t / 2, t / 2])
    pad = np.hstack([np.zeros((g, 1)), cubic, np.zeros((g, 1))])
    return (cubic, float(np.linalg.norm(cubic - line, axis=1).max()),
            quint, float(np.linalg.norm(quint - pad, axis=1).max()), line)

_CR_FILL = {g: _fill_tables(g) for g in range(1, 17)}       # read-only constants (longer gaps: computed on use)


def _median(a: np.ndarray) -> float:
    """np.median without its per-call overhead (this runs a few times per spectrum of a map)."""
    k = a.size // 2
    if a.size % 2:
        return float(np.partition(a, k)[k])
    part = np.partition(a, (k - 1, k))
    return 0.5 * float(part[k - 1] + part[k])


def _runs(mask: np.ndarray, join: int = 0) -> List[Tuple[int, int]]:
    """(first, last) index of every run of True; runs separated by <= join False samples are merged."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1 + join)
    return list(zip(np.r_[idx[0], idx[cuts + 1]].tolist(), np.r_[idx[cuts], idx[-1]].tolist()))


def _floor_outside(v: np.ndarray, a: int, b: int, gap: int, width: int) -> Optional[float]:
    """Lowest sample in the two windows just outside [a, b]: a LOWER bound of the local baseline, so
    a neighbouring band can only raise the measured shoulders (errs towards keeping a real peak)."""
    n = len(v)
    vals = []
    for lo, hi in ((a - gap - width, a - gap - 1), (b + gap + 1, b + gap + width)):
        lo, hi = max(lo, 0), min(hi, n - 1)
        if hi >= lo:
            vals.append(float(v[lo:hi + 1].min()))
    return min(vals) if vals else None


def _local_sigma(lap: np.ndarray, p: int, fallback: float) -> float:
    """Noise sigma near p from the Laplacian (Var[L] = 6 sigma^2); never below the global estimate."""
    lo, hi = max(p - 25, 1), min(p + 25, len(lap) - 2)
    w = np.abs(np.concatenate((lap[lo:max(p - 4, lo)], lap[min(p + 5, hi):hi + 1])))
    if w.size < 8:
        return fallback
    return max(fallback, _median(w) / 0.6745 / np.sqrt(6.0))


def _line(y: np.ndarray, xi: np.ndarray):
    """Least-squares straight line through y[xi]: (function of the index, largest |residual|)."""
    yo = y[xi]; xm = xi.mean(); ym = yo.mean(); dx = xi - xm
    slope = float(np.dot(dx, yo - ym) / np.dot(dx, dx))
    fit = lambda i: ym + slope * (i - xm)
    return fit, float(np.max(np.abs(yo - fit(xi))))


def _ground(v: np.ndarray, a: int, b: int, amp: float, sigma: float) -> float:
    """How far can the local floor under the feature [a, b] be trusted? Looks at the four samples
    beyond its margins on each side and returns the factor to apply to the shoulder limits:
      1.0  true ground, the band bounds hold as stated: all eight samples follow one straight line
           within the noise (level or sloping background), or one side is level within the noise and
           the two samples that would anchor the repair on the other side sit on that same level
           (a second ray further out is fine; a valley floor, a tail or junk is not);
      0.5  both sides are merely smooth (each spreads < 35 % of the height: a broad band under a
           dominant ray). The floor may be over-estimated, so the walls must be twice as low:
           (0.37 - d) / (1 - d) < 0.175 needs a floor error d > 23 % of the height;
      0.0  neither: the "floor" is a valley between other bands (triplets, forests) or junk."""
    n = len(v)
    left, right = v[max(a - 5, 0):max(a - 1, 0)], v[b + 2:min(b + 6, n)]
    xi = np.concatenate((np.arange(max(a - 5, 0), max(a - 1, 0)), np.arange(b + 2, min(b + 6, n))))
    if xi.size >= 6 and _line(v, xi)[1] < min(4.0 * sigma, _CR_STRAIGHT * amp):
        return 1.0
    for near, nodes in ((left, right[:2]), (right, left[-2:])):          # (no nodes = the array ends there)
        if (near.size == 4 and near.max() - near.min() < 4.0 * sigma
                and (nodes.size == 0 or np.max(np.abs(nodes - near.mean())) <= 4.0 * sigma)):
            return 1.0
    spread = lambda w: float(w.max() - w.min()) if w.size else 0.0
    return 0.5 if max(spread(left), spread(right)) < _CR_ISOLATED * amp else 0.0


def _cut_wall(v: np.ndarray, i: int, step: int, other: int, floor: float, sigma: float, gain: float) -> bool:
    """Is the wall v[i] a dead / cold pixel (or a negative spike left by a dark frame) that CUT a band next to its apex,
    rather than the foot of a spike? Past such a cut the band goes on: the next sample outwards stands above the wall
    by more than 3 sigma of a difference, and either
      (A) that sample is a local maximum outwards and the wall is below _CR_CUT of it above the floor, or
      (B) the wall is also that far below the opposite wall while the ground beyond the opposite wall is level.
    Next to a ray on level ground either needs a 3-sigma noise excursion of a difference (~1e-3 per wall); on a band
    flank the samples outwards keep rising (A fails) and the opposite wall is the lower one (B fails)."""
    n = len(v); j, k, o = i + step, i + 2 * step, other - step
    if not 0 <= j < n:
        return False
    tol = lambda d: _CR_N_SIGMA * np.sqrt(2.0 * sigma * sigma + gain * max(d, 0.0))
    rise = float(v[j] - v[i]); dip = float(v[other] - v[i])
    if rise <= tol(rise):
        return False
    if (not 0 <= k < n or v[j] >= v[k]) and v[i] - floor < _CR_CUT * (v[j] - floor):
        return True
    return dip > tol(dip) and (not 0 <= o < n or v[o] - v[other] <= tol(v[o] - v[other]))


def _cosmic_extent(v: np.ndarray, lap: np.ndarray, p: int, sigma_g: float, gain: float,
                   vmax: float, max_top: int) -> Optional[Tuple[int, int, bool]]:
    """(first, last, grow) of a genuine cosmic ray at candidate p, or None if it may be a real band. grow: the
    extent comes from rules (a)-(c) and may still have spilled charge around it (see _grow)."""
    n = len(v)
    for _ in range(3):                                   # settle on the local maximum
        if 0 < p < n - 1 and max(v[p - 1], v[p + 1]) > v[p]:
            p += 1 if v[p + 1] > v[p - 1] else -1
    if p < 1 or p > n - 2 or max(v[p - 1], v[p + 1]) > v[p]:
        return None
    if np.count_nonzero(v[max(p - 4, 0):p + 5] >= vmax) >= 2:
        return None                # >= 2 samples exactly AT the spectrum maximum: the ADC ceiling (clipped band)
    base = _floor_outside(v, p - 1, p + 1, gap=0, width=3)
    if base is None or v[p] - base < _CR_MIN_SNR * sigma_g:        # cheap exit before the local sigma
        return None
    sigma = _local_sigma(lap, p, sigma_g)
    ext = _simple_ground(v, p, base, sigma, sigma_g, gain, max_top)
    if ext is not None:
        return ext[0], ext[1], True
    ext = _structured_ground(v, p, sigma, gain)          # exact extent: next to a band the neighbours are band
    return None if ext is None else (ext[0], ext[1], False)


def _simple_ground(v: np.ndarray, p: int, base: float, sigma: float, sigma_g: float, gain: float,
                   max_top: int) -> Optional[Tuple[int, int]]:
    """Rules (a), (c), (b) for a local maximum p that stands on level, straight or smooth ground."""
    n = len(v)
    floor = lambda i: base
    if 5 <= p <= n - 6:
        # the eight samples p+-2..5 follow ONE straight line within the noise (level or sloping
        # background, no band foot among them): that line is an unbiased floor. The minimum sits
        # 1.3 sigma low and, on a slope, far below the uphill neighbour - both of which make the
        # neighbours of a ray look like shoulders.
        yo = v[p + _CR_AROUND]; ym = float(yo.mean())
        slope = float(np.dot(_CR_AROUND, yo)) / 108.0    # offsets sum to 0, their squares to 108
        worst = float(np.max(np.abs(yo - ym - slope * _CR_AROUND)))
        if worst < min(4.0 * sigma, _CR_STRAIGHT * (v[p] - ym)):
            floor = lambda i: ym + slope * (i - p)
    amp = v[p] - floor(p)
    if amp < _CR_MIN_SNR * sigma:
        return None

    def margin(frac, a, k=_CR_N_SIGMA * 1.5):
        # k-sigma noise allowance on the relative height `frac` of a feature of height a. Shot noise
        # grows with the signal: gain * frac * a is the extra variance up there (low-count data).
        return k * np.sqrt(sigma * sigma + gain * frac * a) / a

    # (a) 1-2 sample spike, TWO-SIDED: the run of samples around the maximum that cannot be shown to
    #     lie below the shoulder limit is <= 2 samples long and ends in a wall on BOTH sides. A band,
    #     the sharp side of an asymmetric line, the corner of a clipped plateau and a step all hold >= 3.
    m_a = margin(0.41, amp)
    rel = lambda i: (v[i] - floor(i)) / amp
    ra = p
    while ra > 0 and p - ra < 3 and rel(ra - 1) >= _CR_MIN_SHOULDER - m_a:
        ra -= 1
    rb = p
    while rb < n - 1 and rb - p < 3 and rel(rb + 1) >= _CR_MIN_SHOULDER - m_a:
        rb += 1
    if rb - ra <= 1 and ra >= 1 and rb <= n - 2:
        walls = (rel(ra - 1), rel(rb + 1))
        if min(walls) * amp < -4.5 * sigma:
            return None            # a wall far BELOW the floor is a dead pixel, not the wall of a spike
        cut = (_cut_wall(v, ra - 1, -1, rb + 1, floor(ra - 1), sigma, gain)
               or _cut_wall(v, rb + 1, 1, ra - 1, floor(rb + 1), sigma, gain))
        trust = 0.0 if cut else _ground(v, ra, rb, amp, sigma)       # a cut wall: not (a); (c) may still apply
        if trust and max(walls) < trust * _CR_MIN_SHOULDER - m_a:
            return ra, rb

    # (c) blob on LEVEL ground confined to 3 samples, whatever its inner shape: the three samples
    #     beyond each end are level, and both samples next to it sit on that level. Every real line
    #     (Gaussian FWHM 2.5 = the most compact) holds >= 4 samples above 15 % of its height.
    for a in (p - 1, p - 2, p):
        b = a + 2
        if a < 4 or b > n - 5:
            continue
        far = np.concatenate((v[a - 4:a - 1], v[b + 2:b + 5]))
        if far.max() - far.min() >= _CR_LEVEL * sigma_g:
            continue               # level = within the GLOBAL noise: the local sigma is inflated inside a comb / forest
        lvl = _median(far); amp_c = v[p] - lvl
        ends = (v[a - 1] - lvl, v[b + 1] - lvl)
        if (amp_c >= _CR_MIN_SNR * sigma and min(ends) > -3.0 * sigma
                and max(ends) / amp_c + margin(0.17, amp_c, 5.5) < _CR_COMPACT):
            return a, b

    # (b) flat-topped streak: every top sample near the maximum AND a vertical wall on both sides.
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
    top = v[a:b + 1]
    walls = max(v[a - 1], v[b + 1]) - wide
    if (top.min() - wide < _CR_FLAT * amp_w or min(v[a - 1], v[b + 1]) < wide - 4.5 * sigma
            or _cut_wall(v, a - 1, -1, b + 1, wide, sigma, gain) or _cut_wall(v, b + 1, 1, a - 1, wide, sigma, gain)):
        return None                                      # not flat / a dead pixel is not a wall
    # >= 2 top samples tied within the noise up there = possibly a CLIPPED band whose ceiling is no
    # longer exact (dark-subtracted). A clipped line with FWHM >= 2.5 whose top is that flat keeps
    # >= 8.2 % of the plateau in a sample next to it, so then the walls must be AT the baseline.
    tie = _CR_N_SIGMA * np.sqrt(2.0 * (sigma * sigma + gain * amp_w))
    if np.count_nonzero(top >= v[p] - tie) >= 2 and walls > 4.0 * sigma:
        return None
    trust = _ground(v, a, b, amp_w, sigma)
    return (a, b) if trust and walls / amp_w + margin(0.0, amp_w) < trust * _CR_WALL else None


def _structured_ground(v: np.ndarray, p: int, sigma: float, gain: float) -> Optional[Tuple[int, int]]:
    """(d) 1-2 sample ray at the local maximum p ON a band (flank, apex, valley between bands): the event breaks the
    instrument bound (see _CR_BOUND_1). Heights are measured from the floor m below; noise errs towards keeping
    data (the top is lowered, the neighbours raised by 3 sigma, shot noise included)."""
    n = len(v)
    if p < 5 or p > n - 6:
        return None
    s2 = sigma * sigma
    noise = lambda h: _CR_N_SIGMA * math.sqrt(s2 + gain * h) if h > 0.0 else _CR_N_SIGMA * sigma
    q = p - 1 if v[p - 1] >= v[p + 1] else p + 1                    # the higher neighbour
    # cheap exit (never changes a decision): the floor below is <= the lowest of p+-3, p+-4 (in every window), and
    # both tests only weaken as the floor drops (their slope in m is >= K - 1 > 0)
    m0 = min(v[p - 4], v[p - 3], v[p + 3], v[p + 4])
    up = lambda h: max(h + noise(h), 0.0)
    a0, b0 = min(p, q), max(p, q)
    t0, l0, r0 = v[p] - m0, up(v[a0 - 1] - m0), up(v[b0 + 1] - m0)
    if (t0 - noise(t0) <= _CR_BOUND_1 * math.sqrt(up(v[p - 1] - m0) * up(v[p + 1] - m0))
            and v[a0] - m0 - noise(v[a0] - m0) <= _CR_BOUND_2 * l0 ** (2 / 3) * r0 ** (1 / 3)
            and v[b0] - m0 - noise(v[b0] - m0) <= _CR_BOUND_2 * l0 ** (1 / 3) * r0 ** (2 / 3)):
        return None
    lo_w, hi_w = max(p - _CR_FLOOR_HALF, 0), min(p + _CR_FLOOR_HALF, n - 1)
    for a, b in ((p, p), (min(p, q), max(p, q))):
        if a - lo_w < 5 or hi_w - b < 5:
            return None
        left, right = v[lo_w:a - 1], v[b + 2:hi_w + 1]
        il, ir = int(np.argmin(left)), int(np.argmin(right))
        m = min(float(left[il]), float(right[ir]))
        wl, wr = float(v[a - 1]) - m, float(v[b + 1]) - m          # the two outer neighbours
        if min(wl, wr) < -noise(0.0):
            return None            # a neighbour below everything around: dead pixel / a deeper dip - cannot judge
        if ((left[il] == m and lo_w + il >= a - 4) or (right[ir] == m and ir <= 2)) \
                and left.max() > v[p] and right.max() > v[p]:
            return None            # a peak in a valley with the floor right beside it: the ridge between two dips or
                                   # Fano antiresonances (NOT non-negative content, the bound does not hold)
        slack = (_CR_IDEAL_1 if a == b else _CR_IDEAL_2) * (max(float(left.max()), float(right.max())) - m)
        L, Rn = wl + noise(wl) + slack, wr + noise(wr) + slack
        if a == b:
            t = float(v[p]) - m
            if v[q] > v[p] - 1.414 * noise(t) or t - noise(t) <= _CR_BOUND_1 * np.sqrt(L * Rn):
                continue                                            # tied with / explained by its neighbours: try the pair
        else:
            tl, tr = float(v[a]) - m, float(v[b]) - m
            if abs(tl - tr) < 1.414 * 1.5 * noise(max(tl, tr)):
                return None        # two tied tops with steep walls: exactly a clipped narrow band
            if (tl - noise(tl) <= _CR_BOUND_2 * L ** (2 / 3) * Rn ** (1 / 3)
                    and tr - noise(tr) <= _CR_BOUND_2 * L ** (1 / 3) * Rn ** (2 / 3)):
                return None
        # the higher side must not run on smoothly into the event (_CR_RETURN)
        o = a - 1 if wl >= wr else b + 1
        top, o2 = (a, o - 1) if o < a else (b, o + 1)
        if o2 < 0 or o2 > n - 1 or (float(v[top] - 2.0 * v[o] + v[o2]) - 2.45 * noise(max(wl, wr))
                                    < _CR_RETURN * (float(v[top]) - m)):
            return None
        # the WHOLE event: an outer neighbour that stands clear above the cubic bridging it and the event is spilled
        # charge and joins (on a band the cubic errs by a fraction of its curvature, cubic - line: that raises the
        # bar; if cubic and line differ by a fifth of the event, a node may itself be contaminated - e.g. a second
        # ray - and only the higher of the two counts, so ground cannot look high). An event that grows beyond 2
        # samples is a multi-sample event: leave it raw (no half removal)
        grown = True
        while grown:
            grown = False
            for s in (a - 1, b + 1):
                c, d = min(a, s), max(b, s)
                if c < 2 or d > n - 3:
                    return None
                nodes = v[[c - 2, c - 1, d + 1, d + 2]]
                cub, lin = _CR_FILL[d - c + 1][0] @ nodes, _CR_FILL[d - c + 1][4] @ nodes
                k, kp, gap = s - c, p - c, abs(cub[s - c] - lin[s - c])
                bridge = cub[k] if gap < 0.2 * (v[p] - max(cub[kp], lin[kp])) else max(cub[k], lin[k])
                if v[s] - bridge > 2.0 * noise(float(v[s]) - m) + 0.3 * gap:
                    a, b, grown = c, d, True
                    break
            if b - a > 1:
                return None
        # on LEVEL ground (everything >= 7 samples away on one straight line within the noise) what stands up is no
        # wider than a cosmic event (<= 7 samples) and may be the SAME event (irregular, streak, tail): rules (a)-(c)
        # judged it, (d) must not half-remove it. It takes the event only if bounded by that ground on both sides,
        # or sitting on top of a single hump (both neighbours up, falling on for two more samples each side)
        far = np.concatenate((np.arange(lo_w, max(a - 6, lo_w)), np.arange(min(b + 7, hi_w + 1), hi_w + 1)))
        if far.size >= 6:
            fit, worst = _line(v, far)
            if worst < 2.0 * noise(0.0):
                up_l, up_r = v[a - 1] - fit(a - 1) > noise(0.0), v[b + 1] - fit(b + 1) > noise(0.0)
                hump = (v[a - 3] <= v[a - 2] + noise(0.0) and v[a - 2] <= v[a - 1] + noise(0.0)
                        and v[b + 3] <= v[b + 2] + noise(0.0) and v[b + 2] <= v[b + 1] + noise(0.0))
                if (up_l or up_r) and not (up_l and up_r and hump):
                    return None
        return a, b
    return None


def _edge_ray(v: np.ndarray, lap: np.ndarray, sigma_g: float, at_end: bool) -> bool:
    """A 1-sample ray on the very first / last sample (one-sided, so deliberately strict): its inner
    neighbour must be at the baseline AND level with the interior - the truncated flank of a band or
    a Rayleigh tail keeps falling there."""
    n = len(v)
    w = v[::-1] if at_end else v
    if n < 12 or not w[0] > w[1]:
        return False
    sigma = _local_sigma(lap, n - 2 if at_end else 1, sigma_g)
    interior = w[2:6]
    base = float(interior.min()); amp = w[0] - base
    if amp < _CR_MIN_SNR * sigma or interior.max() - base > _CR_LEVEL * sigma:
        return False
    # the inner neighbour sits ON the interior level: not above it (a truncated band), and not more than
    # 3 sigma below it either (a band / tail falling out of the array: a constant repair would lift it)
    return ((w[1] - base + _CR_N_SIGMA * 1.5 * sigma) < _CR_MIN_SHOULDER * amp
            and -3.0 * sigma <= w[1] - _median(interior) <= 1.0 * sigma)


def _is_dead_pixel(y: np.ndarray, lap: np.ndarray, p: int, sigma_g: float, ceiling: float) -> bool:
    """A single-sample downward glitch on a locally level stretch: all six neighbours p+-1..3 agree
    to within a fraction of the depth. The valley between two close bands never qualifies (their
    outer flanks fall away within those samples) - unless both are clipped at the detector ceiling
    (>= 2 neighbours at the top of the tallest structure of the spectrum), hence that guard."""
    n = len(y)
    if p < 3 or p > n - 4:
        return False
    around = np.concatenate((y[p - 3:p], y[p + 1:p + 4]))
    lo = float(around.min()); depth = lo - float(y[p]); spread = float(around.max()) - lo
    if depth < _CR_MIN_SNR * sigma_g or spread >= _CR_MIN_SHOULDER * depth:        # cheap exits
        return False
    if np.any(y[max(p - 12, 0):p + 13] < y[p]):
        return False               # a dead pixel reads below its whole neighbourhood; the 1-sample valley between two
                                   # clipped (or intensity-corrected) bands does not: the ground outside them is lower
    sigma = _local_sigma(lap, p, sigma_g)
    if depth < _CR_MIN_SNR * sigma or np.count_nonzero(around >= ceiling) >= 2:
        return False
    return spread + _CR_N_SIGMA * 1.5 * sigma < _CR_MIN_SHOULDER * depth


def _straight(v: np.ndarray, a: int, b: int, sigma: float, reach: int):
    """The ground under [a, b] as a straight line (function of the index), from the four samples on each
    side just beyond `reach` samples of it - or None if they do not follow one line within 4 sigma
    (a band, a valley, another event nearby, the array end): 8 samples of pure noise exceed that in
    < 1e-3 of cases."""
    xi = np.r_[a - reach - 4:a - reach, b + reach + 1:b + reach + 5]
    if xi[0] < 0 or xi[-1] > len(v) - 1:
        return None
    fit, worst = _line(v, xi)
    return fit if worst < 4.0 * sigma else None


def _grow(v: np.ndarray, a: int, b: int, sigma: float) -> Tuple[int, int]:
    """The samples around a ray [a, b] that still carry its charge (spill, graded tail; <= 3 a side).
    A neighbour k joins only if it stands above BOTH continuations a band under the ray would follow:
      * the straight continuation of the two samples beyond it - lies ABOVE a band's concave upper
        half (apex, upper flanks), so those are never swallowed;
      * the cubic through those two samples and the two beyond the other end of the event - lies above
        a band's convex foot (a Gaussian foot is off by < 2 % of the band there);
    by 3 sigma of their noise (2.45 sigma -> 7.5 sigma), or by 3.5 sigma on STRAIGHT ground where the
    ground line itself says what 'no charge' is. Both sides are grown together (mirror-symmetric).
    What stays outside is a repair node and is judged by _unsafe."""
    n = len(v); a0, b0 = a, b
    straight = _straight(v, a, b, sigma, reach=4)
    tol = (3.5 if straight is not None else 7.5) * sigma
    for _ in range(3):
        grown = [a, b]
        for j, (k, step) in enumerate(((a - 1, -1), (b + 1, 1))):
            far = k + 2 * step
            other = (b + 1, b + 2) if step < 0 else (a - 1, a - 2)
            if not (0 <= far < n and 0 <= min(other) and max(other) < n) or v[k] >= v[k - step]:
                continue
            g = b - a + 2                                # gap length if k joins
            nodes = v[[k + 2 * step, k + step, other[0], other[1]]] if step < 0 else v[[other[1], other[0], k + step, k + 2 * step]]
            cw = _CR_FILL[g][0] if g in _CR_FILL else _fill_tables(g)[0]
            cubic = float((cw @ nodes)[0 if step < 0 else -1])
            cont = 2.0 * v[k + step] - v[k + 2 * step]
            if v[k] > max(cubic, cont) + tol and (straight is None or v[k] - straight(k) > 3.5 * sigma):
                grown[j] = k
        if grown == [a, b]:
            break
        a, b = grown
    if (a0 - a > 1 and b > b0) or (b - b0 > 1 and a < a0):
        # a graded tail (> 1 sample) is ONE-sided: the other end of the event stands on the ground at once.
        # Charge on both sides beyond one spill sample = the shoulders of a narrow band under the ray (a
        # Gaussian FWHM 3 falls 0.82 / 0.41 / 0.11 a side, exactly like a tail): one sample a side at most
        a, b = max(a, a0 - 1), min(b, b0 + 1)
    return a, b


def _unsafe(y: np.ndarray, a: int, b: int, sigma: float) -> bool:
    """All or nothing, BEFORE the repair: True if filling [a, b] from the two samples on each side would
    spread part of an event (a graded tail, a second ray, a dead pixel) or bridge a step:
      * straight ground around: the four nodes must lie on it within 4 sigma;
      * otherwise no cliff at the nodes: the two steps node-node and node-next may not exceed 3x the
        median of the four steps further out + 6 sigma (on a band flank neighbouring steps differ by
        less than 3x; a ray / tail / dead pixel is a cliff);
      * a step under the gap (stitching, filter edge): four samples a side follow parallel lines offset
        by more than 4 sd of that offset."""
    n = len(y)
    ground = _straight(y, a, b, sigma, reach=2)
    nodes = [i for i in (a - 2, a - 1, b + 1, b + 2) if 0 <= i < n]
    if ground is not None:
        return bool(np.max(np.abs(y[nodes] - ground(np.array(nodes)))) > 4.0 * sigma)
    for edge, step in ((a - 1, -1), (b + 1, 1)):
        idx = edge + step * np.arange(7)
        if idx.min() < 0 or idx.max() > n - 1:
            continue                                     # the array ends: _fill_gap's level test decides
        d = np.diff(y[idx])                              # signed steps, node-node first, going outwards
        if max(abs(d[0]), abs(d[1])) > 3.0 * _median(np.abs(d[2:])) + 6.0 * sigma:
            return True
        # on a steady SLOPE (four outer steps of one sign, each > 3 sigma: a fluorescence flank, a band's
        # side) the steps are large, so a cliff hides in them: the two node steps must also follow the
        # linear trend of the outer steps within 6 sigma + the largest outer step (the trend of a band
        # flank bends by less than that over two samples, even where it turns over into the apex)
        out = d[2:]
        if np.all(out > 3.0 * sigma) or np.all(out < -3.0 * sigma):
            beta = float(np.dot(_CR_SLOPE4, out))        # least-squares slope of the outer steps
            pred = float(np.mean(out)) - 3.5 * beta + beta * np.array([0.0, 1.0])
            if np.max(np.abs(d[:2] - pred)) > 6.0 * sigma + float(np.max(np.abs(out))):
                return True
    if a >= 4 and b <= n - 5:
        c = np.array([-1.5, -0.5, 0.5, 1.5])             # sum c = 0, sum c^2 = 5
        left, right = y[a - 4:a], y[b + 1:b + 5]
        slope = float(np.dot(c, left) + np.dot(c, right)) / 10.0
        res = np.r_[left - left.mean(), right - right.mean()] - slope * np.r_[c, c]
        if np.max(np.abs(res)) < 4.0 * sigma:
            dist = b - a + 5.0                           # between the centres of the two groups
            offset = float(right.mean() - left.mean()) - slope * dist
            return abs(offset) > 4.0 * sigma * np.sqrt(0.5 + dist * dist / 10.0)
    return False


def _fill_gap(y: np.ndarray, a: int, b: int, sigma: float) -> bool:
    """Replace y[a..b] in place from the clean samples on either side; False (nothing written) if there
    are none, or if the repair would be a guess."""
    n = len(y); g = b - a + 1
    left = [i for i in (a - 2, a - 1) if i >= 0 and np.isfinite(y[i])]
    right = [i for i in (b + 1, b + 2) if i < n and np.isfinite(y[i])]
    if not left and not right:
        return False
    if not left or not right:
        y[a:b + 1] = float(np.mean(y[left or right]))       # the array ends inside the gap: a constant from the other side
        return True
    if len(left) < 2 or len(right) < 2:
        # one side has a single node (the array ends 1 sample beyond the gap): a line is a repair only if that
        # node and three samples on the other side lie on one (within 4 sigma) - not on a band cut by a crop
        pts = np.array(sorted(set(left + right + [i for i in (a - 3, b + 3) if 0 <= i < n and np.isfinite(y[i])])))
        if pts.size < 4 or _line(y, pts)[1] > 4.0 * sigma:
            return False
    # straight line through the two side means, each placed where it really sits (mirror-symmetric)
    xl, xr = float(np.mean(left)), float(np.mean(right))
    yl, yr = float(np.mean(y[left])), float(np.mean(y[right]))
    line = yl + (yr - yl) * (np.arange(a, b + 1) - xl) / (xr - xl)
    if len(left) == 2 and len(right) == 2:
        # the ground is CURVED (a band) if the cubic through the nodes differs from the line by > 3 sigma
        # of what node noise alone would produce; on level ground the line is 2-3x quieter
        cw, c_noise, qw, q_noise, _ = _CR_FILL[g] if g in _CR_FILL else _fill_tables(g)
        nodes = y[[a - 2, a - 1, b + 1, b + 2]]
        cubic = cw @ nodes
        if np.max(np.abs(cubic - line)) > 3.0 * c_noise * sigma:
            # A curve can only be bridged over a short gap, and only where the quintic through three
            # nodes a side agrees with the cubic: their difference is >= 1/2 of the cubic's own error on
            # any band with FWHM >= 5 samples (1/5 at FWHM 3), so beyond max(2.5 sigma, 3 sd of noise)
            # the fill would be a guess (a band apex cut, a flank bent) - the event is left RAW.
            if g > _CR_CUBIC_MAX_GAP or a < 3 or b > n - 4:
                return False
            outer = y[[a - 3, a - 2, a - 1, b + 1, b + 2, b + 3]]
            if not np.all(np.isfinite(outer)) or np.max(np.abs(qw @ outer - cubic)) > max(2.5, 3.0 * q_noise) * sigma:
                return False
            # on a FLANK (all four nodes rise, or all fall) the signal between the two inner nodes lies between
            # them; a cubic that leaves that interval by > 3 sigma is bending wrongly (narrow steep bands)
            d = np.diff(nodes)
            lo_, hi_ = sorted((float(nodes[1]), float(nodes[2])))
            if (np.all(d > 0) or np.all(d < 0)) and (cubic.min() < lo_ - 3.0 * sigma or cubic.max() > hi_ + 3.0 * sigma):
                return False
            # floored at everything seen locally: no fake dips
            line = np.maximum(cubic, min(float(nodes.min()), float(y[a:b + 1].min())) - 3.0 * sigma)
    y[a:b + 1] = line
    return True


def _residue(y: np.ndarray, a: int, b: int, sigma: float) -> bool:
    """All-or-nothing net, AFTER the repair. True if, on simple ground, the repaired zone stands out: the
    four samples beyond the nodes on each side define a straight line (or, on the flank of a broad band,
    a parabola); if they agree with it within 4 sigma, every sample of the zone must lie within 5 sigma
    of it, above OR below. A half-removed event (contaminated nodes) or a fill that dips fails, and is
    then left RAW: an honest spike beats a plausible fake band or a fake dip."""
    n = len(y)
    lo, hi = a - 2, b + 2
    xi = np.concatenate((np.arange(max(lo - 4, 0), max(lo, 0)), np.arange(min(hi + 1, n), min(hi + 5, n))))
    if xi.size < 6:
        return False
    zone = np.arange(max(lo, 0), min(hi, n - 1) + 1)
    fit, worst = _line(y, xi)
    if worst > 4.0 * sigma:
        # curved ground (the flank of a broad band): a parabola through the eight samples, if it holds
        xm = float(xi.mean()); V = np.vander(xi - xm, 3, increasing=True)
        coef = np.linalg.solve(V.T @ V, V.T @ y[xi])        # normal equations, 3 x 3 (8 distinct x)
        fit = lambda i: coef[0] + coef[1] * (i - xm) + coef[2] * (i - xm) ** 2
        if np.max(np.abs(y[xi] - fit(xi))) > 4.0 * sigma:
            return False                                 # a narrow band nearby: cannot judge, keep the repair
    return bool(np.max(np.abs(y[zone] - fit(zone))) > 5.0 * sigma)       # a fake bump OR a fake dip


def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray,
                       threshold: float = 6.0, max_width: int = 7,
                       n_passes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from a Raman spectrum without touching real Raman bands.

    Per pass:

    1. *Candidates* - local extrema of the discrete Laplacian whose robust (MAD) z-score exceeds
       ``threshold``. The apex of any intense band qualifies too, so this only nominates.
    2. *Shape validation in the intensity domain* - a candidate is a cosmic ray only if it is
       (a) a 1-2 sample spike with a wall on BOTH sides, standing on simple ground,
       (b) a short flat-topped streak with a vertical wall on both sides,
       (c) a blob no wider than 3 samples on level ground, or
       (d) a 1-2 sample event ON a band (flank, apex, valley between two bands) that breaks the
           bound u(p) <= 2.3 sqrt(u(p-1) u(p+1)) obeyed by every line recorded through an instrument
           function of FWHM >= 1.5 samples (heights above the local floor).
       A Raman band (recorded FWHM >= ~2.5 samples; symmetric or not, in a multiplet, next to a dead
       or cold detector pixel, clipped by the detector, on a filter edge or a stitching step, at low
       counts, near the array ends) fails all four; every threshold is noise-aware (read noise AND
       shot noise) and errs towards keeping data.
    3. *Repair* - the flagged samples plus the neighbours that still carry charge (spill, a one-sided
       graded tail) are re-interpolated from the two samples on each side: a straight line, or - where
       the data are curved (a ray on a band) - a cubic that a quintic through three nodes a side
       confirms, floored so that it cannot undershoot.
    4. *All or nothing* - if those nodes still carry part of an event (a graded tail, a second ray, a
       dead pixel), if a step runs under the gap, if the fill would be a guess (a long gap on a curve,
       a bent flank), or if the repaired zone still stands out from its surroundings, the event is
       left exactly as recorded: a visible spike is honest, a smooth fake band is not.

    Guaranteed by construction and measured (see the battery): a genuine band of recorded FWHM >= 2.5
    samples is never modified - symmetric or asymmetric (Fano/BWF, split Lorentzian, EMG), isolated or
    in a multiplet, at any count level (Poisson backgrounds of 0.2-20 counts, dark- or baseline-
    subtracted data), saturated or clipped, next to a dead or cold pixel, on a filter cut-on or a
    stitching step, or truncated by the array ends. Neither is a step edge.

    Removed: 1-2 sample rays >= 30 sigma on the baseline (~100 %), compact 3-sample blobs and flat
    streaks up to `max_width - 2` (<= 5) samples on level ground, single dead pixels on level ground,
    rays at the very first / last sample (1-sample variant only), and rays on a band flank, apex or in
    a doublet valley as far as (d) allows (~0.4-0.6 at 30-100 sigma, rising with the ray height).
    Weaker rays (5-25 sigma) are removed only where the shape is unambiguous.

    Known limits. Cosmic rays only add charge, so downward features are left alone except a single
    dead pixel on a locally level stretch. Content narrower than the instrument cannot be told from a
    ray: a line whose RECORDED FWHM is below ~2.5 samples may be removed, and rule (d) additionally
    assumes an instrument function at least as smooth as a Gaussian of FWHM 1.5 samples (data binned
    by the vendor software below that, or an instrument-limited line on a flat-topped slit image of
    2.4-3.1 samples with a sub-Nyquist PSF, are out of scope). Data whose feet have been cut at zero
    (a background subtraction with 'non-negative', a 'denoised' export with everything below 3 sigma
    set to 0) show band tops as isolated spikes and can lose them: run this function on the RAW
    spectrum, before any background subtraction or crop.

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
    max_top = min(max(1, max_width - 2), 5)       # the rule (b) bound (walls of a clipped band) is only verified up to 5 tops

    # Counts scaled up by a step q > 1 (counts per second from a short exposure: every sample an exact multiple of the
    # smallest difference) have a variance of q per unit of signal: the shot-noise gain below may reach q, not only 1.
    steps = np.abs(np.diff(cleaned)); steps = steps[steps > 0]
    q = float(steps.min()) if steps.size else 0.0
    q = q if q > 1.0 and np.all(np.abs(cleaned / q - np.round(cleaned / q)) < 1e-6) else 1.0

    for _pass in range(n_passes):
        # --- 1. discrete Laplacian and its robust scale ---
        lap = np.zeros(n)
        lap[1:-1] = cleaned[:-2] - 2.0 * cleaned[1:-1] + cleaned[2:]
        abs_L = np.abs(lap)
        tiny = 1e-9 * float(abs_L.max())                 # RELATIVE gate: data in any unit
        if not np.isfinite(tiny):
            break                                        # NaN / inf in the data: hands off
        med = _median(abs_L)
        mad = _median(np.abs(abs_L - med))
        if mad > tiny:
            z = 0.6745 * (abs_L - med) / mad             # modified z-score
            sigma_g = med / 0.6745 / np.sqrt(6.0)        # Var[L] = 6 sigma^2, median|N| = 0.6745 sigma
        else:
            # > half of the Laplacian identical (sparse photon counts, zero padding): MAD = 0.
            # Fall back to the RMS of the lowest 98 %, on the same scale (MAD of |N(0,s)| = 0.40 s).
            s_L = float(np.sqrt(np.mean(np.sort(abs_L * abs_L)[:max(int(0.98 * n), 1)])))
            if not s_L > tiny:
                break                                    # perfectly smooth: nothing to do
            z = (abs_L / s_L - 0.6745) * 0.6745 / 0.40
            sigma_g = s_L / np.sqrt(6.0)
        # shot-noise gain (variance per unit signal), assuming a zero offset: sigma^2 / level. With a
        # bias offset it is under-estimated (-> plain Gaussian margins, as before). For dark- or
        # baseline-subtracted data the level is unknown (median ~ 0): assume detector counts or smaller
        # units, where the variance of a signal S is at most S -> gain <= 1. (Without the cap a
        # subtracted bright baseline would inflate it ~sigma-fold and rays < 100 sigma would stay.)
        # Passed down explicitly: no module state.
        med_y = _median(cleaned)
        gain = min(q, float(sigma_g ** 2 / max(med_y, sigma_g, 1e-300)))
        vmax = float(cleaned.max())
        ceiling = vmax - _CR_N_SIGMA * sigma_g if vmax - med_y > 10.0 * sigma_g else vmax    # exact ties always count

        # --- 2. candidates: sharp local extrema of the signed Laplacian ---
        hot = np.flatnonzero(z > threshold)
        hot = hot[(hot > 0) & (hot < n - 1)]
        up = hot[(lap[hot] < 0) & (lap[hot] <= lap[hot - 1]) & (lap[hot] <= lap[hot + 1])]
        down = hot[(lap[hot] > 0) & (lap[hot] >= lap[hot - 1]) & (lap[hot] >= lap[hot + 1])]

        # --- 3. validate each candidate by its shape ---
        bad = np.zeros(n, dtype=bool)
        for p in down.tolist():
            if _is_dead_pixel(cleaned, lap, p, sigma_g, ceiling):
                bad[p] = True
        for p in up.tolist():
            if bad[p]:
                continue
            extent = _cosmic_extent(cleaned, lap, p, sigma_g, gain, vmax, max_top)
            if extent is not None and not extent[2]:
                bad[extent[0]:extent[1] + 1] = True
            elif extent is not None:
                # plus the neighbours that still carry charge (spill, graded tail) - see _grow
                lo, hi = _grow(cleaned, extent[0], extent[1], _local_sigma(lap, p, sigma_g))
                bad[lo:hi + 1] = True
        if _edge_ray(cleaned, lap, sigma_g, at_end=False):
            bad[:2] = True
        if _edge_ray(cleaned, lap, sigma_g, at_end=True):
            bad[-2:] = True
        if not bad.any():
            break

        # --- 4. repair (runs one clean sample apart are one gap: that sample cannot anchor a fill),
        #        then keep only the repairs that came out clean ---
        changed = False
        for a, b in _runs(bad, join=2):
            raw = cleaned[a:b + 1].copy()
            sigma = max(_local_sigma(lap, a, sigma_g), _local_sigma(lap, b, sigma_g))    # mirror-symmetric
            if _unsafe(cleaned, a, b, sigma) or not _fill_gap(cleaned, a, b, sigma) or _residue(cleaned, a, b, sigma):
                cleaned[a:b + 1] = raw
            else:
                changed = True
        if not changed:
            break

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
