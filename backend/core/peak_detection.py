"""
Peak detection and cosmic ray removal for Raman spectroscopy.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.signal import find_peaks, peak_widths


def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray,
                       threshold: float = 6.0, max_width: int = 7,
                       n_passes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from a Raman spectrum.

    Uses a multi-pass modified Z-score approach on the second derivative
    (Laplacian) of the intensity, which is much more sensitive to sharp
    spikes than first-derivative methods. Real Raman peaks are broad and
    have small second derivatives; cosmic rays are narrow (1-3 points) and
    produce very large second derivatives.

    Each detected spike and its immediate neighbours are replaced by local
    linear interpolation from clean points farther away, then a second pass
    catches any residual artefacts that were partially masked by a nearby
    spike in the first pass.

    Parameters
    ----------
    raman_shift : array
        Raman shift values (returned unmodified).
    intensity : array
        Intensity values to clean.
    threshold : float
        Modified Z-score threshold for spike detection. Lower values are
        more aggressive. Default 6.0 catches most cosmic rays without
        false-positiving on sharp Raman peaks.
    max_width : int
        Maximum width (in Laplacian-Z points) that a cosmic ray region can
        span. A 3-point cosmic ray in the original data produces ~5 elevated
        Laplacian points, so the default of 7 covers spikes up to ~4 original
        points wide. Wider regions are assumed to be real peaks.
    n_passes : int
        Number of detection-replacement passes. A second pass catches
        spikes that were partially hidden by an adjacent spike.
    """
    n = len(intensity)
    if n < 7:
        return raman_shift, intensity

    cleaned = intensity.astype(float).copy()

    for _pass in range(n_passes):
        # --- 1. Second derivative (discrete Laplacian) ---
        # L[i] = I[i-1] - 2*I[i] + I[i+1]
        # A sharp upward spike at index i gives a large NEGATIVE L[i] and
        # large positive L at neighbours — we look at |L|.
        laplacian = np.zeros(n)
        laplacian[1:-1] = cleaned[:-2] - 2.0 * cleaned[1:-1] + cleaned[2:]

        # --- 2. Robust Z-score of |laplacian| (MAD-based) ---
        abs_L = np.abs(laplacian)
        med = np.median(abs_L)
        mad = np.median(np.abs(abs_L - med))
        if mad < 1e-10:
            # Perfectly smooth spectrum (synthetic data or already clean)
            break
        z = 0.6745 * (abs_L - med) / mad  # modified Z-score

        # --- 3. Detect spike regions (connected runs of high Z) ---
        spike_mask = z > threshold

        # Group the core spike mask into connected regions
        core_regions: List[Tuple[int, int]] = []
        in_region = False
        start = 0
        for i in range(n):
            if spike_mask[i] and not in_region:
                start = i
                in_region = True
            elif not spike_mask[i] and in_region:
                core_regions.append((start, i - 1))
                in_region = False
        if in_region:
            core_regions.append((start, n - 1))

        if not core_regions:
            break  # nothing detected — done

        # --- 4. Filter: reject regions wider than max_width (real peaks) ---
        spike_regions = [r for r in core_regions if (r[1] - r[0] + 1) <= max_width]

        if not spike_regions:
            break

        # Build an expanded mask that includes ±1 neighbour of each spike
        # for replacement (shoulders of the cosmic ray), but use the CORE
        # region width for the real-peak rejection above.
        expanded = spike_mask.copy()
        for lo, hi in spike_regions:
            if lo > 0:
                expanded[lo - 1] = True
            if hi < n - 1:
                expanded[hi + 1] = True

        # --- 5. Replace each spike region (+shoulders) by linear interpolation ---
        # Expand lo/hi by 1 on each side for replacement
        for lo, hi in spike_regions:
            lo = max(0, lo - 1)
            hi = min(n - 1, hi + 1)
            # Find clean anchor points outside the spike.
            # Use 2 clean points on each side for a more stable baseline.
            left_anchor = lo - 1
            while left_anchor >= 0 and expanded[left_anchor]:
                left_anchor -= 1
            right_anchor = hi + 1
            while right_anchor < n and expanded[right_anchor]:
                right_anchor += 1

            # Collect up to 2 clean points on each side
            left_vals = []
            li = left_anchor
            while li >= 0 and len(left_vals) < 2:
                if not expanded[li]:
                    left_vals.append(cleaned[li])
                li -= 1
            right_vals = []
            ri = right_anchor
            while ri < n and len(right_vals) < 2:
                if not expanded[ri]:
                    right_vals.append(cleaned[ri])
                ri += 1

            if left_vals and right_vals:
                # Linear interpolation between the mean of left and right anchors
                left_mean = np.mean(left_vals)
                right_mean = np.mean(right_vals)
                span = (hi - lo + 1) + 2  # +2 for the anchor positions
                for j in range(lo, hi + 1):
                    t = (j - lo + 1) / span
                    cleaned[j] = left_mean * (1 - t) + right_mean * t
            elif left_vals:
                cleaned[lo:hi + 1] = np.mean(left_vals)
            elif right_vals:
                cleaned[lo:hi + 1] = np.mean(right_vals)
            # else: isolated at both edges — leave as-is (very rare)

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
