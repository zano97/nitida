"""
Peak detection and cosmic ray removal for Raman spectroscopy.
"""

import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from scipy.signal import find_peaks, peak_widths


def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray,
                       threshold: float = 8.0, max_width: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from Raman spectrum using Whitaker-Hayes algorithm."""
    if len(intensity) < 5:
        return raman_shift, intensity

    cleaned_intensity = intensity.copy()
    cleaned_raman_shift = raman_shift.copy()

    diff = np.diff(intensity)
    median_diff = np.median(diff)
    mad = np.median(np.abs(diff - median_diff))

    if mad == 0:
        return raman_shift, intensity

    modified_z_scores = 0.6745 * np.abs(diff - median_diff) / mad

    spike_candidates = []
    for i in range(len(modified_z_scores) - 1):
        if modified_z_scores[i] > threshold:
            if i + 1 < len(modified_z_scores) and modified_z_scores[i + 1] > threshold:
                if diff[i] * diff[i + 1] < 0:
                    spike_candidates.append(i + 1)

    if len(spike_candidates) == 0:
        return raman_shift, intensity

    confirmed_spikes = []
    for spike_idx in spike_candidates:
        left_bound = max(0, spike_idx - max_width)
        right_bound = min(len(intensity) - 1, spike_idx + max_width)

        baseline_left = intensity[left_bound] if left_bound < spike_idx else intensity[spike_idx]
        baseline_right = intensity[right_bound] if right_bound > spike_idx else intensity[spike_idx]
        baseline = (baseline_left + baseline_right) / 2

        spike_height = intensity[spike_idx] - baseline

        elevated_count = 0
        for j in range(left_bound, right_bound + 1):
            if intensity[j] > baseline + 0.3 * spike_height:
                elevated_count += 1

        if elevated_count <= max_width and spike_height > 0:
            confirmed_spikes.append(spike_idx)

    if len(confirmed_spikes) == 0:
        return raman_shift, intensity

    for spike_idx in confirmed_spikes:
        left_idx = max(0, spike_idx - 2)
        right_idx = min(len(intensity) - 1, spike_idx + 2)

        left_val = intensity[left_idx] if left_idx not in confirmed_spikes else np.median(intensity)
        right_val = intensity[right_idx] if right_idx not in confirmed_spikes else np.median(intensity)

        cleaned_intensity[spike_idx] = (left_val + right_val) / 2

    return cleaned_raman_shift, cleaned_intensity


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
