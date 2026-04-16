"""
Fitting functions for Raman spectroscopy peak deconvolution.

Supports three peak shapes — Lorentzian, Gaussian, and pseudo-Voigt — through
both scipy curve_fit and lmfit, with multiple optimization strategies and
robust parameter handling.

Parameter layout (``popt``) — 4 slots per peak + 1 global baseline = ``4N + 1``:

    [amp, center, width, extra] × N + [global_baseline]

where the meaning of `width` and `extra` depends on ``peak_shape``:

    ┌─────────────┬───────────┬──────────┬────────────────────────┐
    │ shape       │ width (c) │ extra(d) │ amplitude semantics    │
    ├─────────────┼───────────┼──────────┼────────────────────────┤
    │ lorentzian  │ γ (HWHM)  │ 0 (—)    │ peak height            │
    │ gaussian    │ σ         │ 0 (—)    │ peak height            │
    │ voigt       │ FWHM      │ η ∈ 0..1 │ peak height (η=1 → L)  │
    └─────────────┴───────────┴──────────┴────────────────────────┘

All three shapes use the same 4-wide slot so ``popt_json`` in saved map
results stays the same length across shapes. The 4th slot was already
vestigial for Lorentzian / Gaussian (individual baseline was almost always
zero); for pseudo-Voigt it carries a physically meaningful parameter.
"""

import numpy as np
import time
from typing import List, Dict, Any, Tuple, Optional, Union
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter, argrelextrema

from .peak_detection import detect_peaks, match_literature_peaks

try:
    from lmfit import Model, Parameters, CompositeModel
    LMFIT_AVAILABLE = True
except ImportError:
    LMFIT_AVAILABLE = False


# -------------------- Peak-shape primitives (all peak-height) --------------------

def lorentzian(x: np.ndarray, a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    """Lorentzian, peak-height amplitude. ``c`` is HWHM γ. ``d`` is vestigial baseline."""
    return a / (1 + ((x - b) / c) ** 2) + d


def gaussian(x: np.ndarray, a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    """Gaussian, peak-height amplitude. ``c`` is σ. ``d`` is vestigial baseline."""
    # Clamp sigma away from zero to avoid divide-by-zero under fitter perturbations
    c_safe = c if abs(c) > 1e-12 else 1e-12
    return a * np.exp(-((x - b) ** 2) / (2.0 * c_safe ** 2)) + d


def pseudo_voigt(x: np.ndarray, a: float, b: float, fwhm: float, eta: float) -> np.ndarray:
    """Pseudo-Voigt η·L + (1-η)·G with shared FWHM and peak-height amplitude.

    At x = b both L and G evaluate to `a`, so the total peak height is `a`
    regardless of η (clean for single-spectrum and map readouts).
    """
    w = fwhm if abs(fwhm) > 1e-12 else 1e-12
    eta_c = float(np.clip(eta, 0.0, 1.0))
    gamma = w / 2.0
    sigma = w / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    L = a / (1.0 + ((x - b) / gamma) ** 2)
    G = a * np.exp(-((x - b) ** 2) / (2.0 * sigma ** 2))
    return eta_c * L + (1.0 - eta_c) * G


def _single_peak(x: np.ndarray, peak_shape: str,
                 amp: float, center: float, c: float, d: float) -> np.ndarray:
    """Return the pure peak shape (no global baseline) for the given shape."""
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return gaussian(x, amp, center, c, 0.0)
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return pseudo_voigt(x, amp, center, c, d)
    # Default: lorentzian
    return lorentzian(x, amp, center, c, 0.0)


def multi_peak(x: np.ndarray, peak_shape: str, *params) -> np.ndarray:
    """Multi-peak evaluator dispatching on ``peak_shape``.

    ``params`` has length ``4N + 1`` — see module docstring for slot semantics.
    """
    num_peaks = (len(params) - 1) // 4
    baseline = float(params[-1])
    result = np.zeros_like(x, dtype=float) + baseline
    for i in range(num_peaks):
        a = float(params[i * 4])
        b = float(params[i * 4 + 1])
        c = float(params[i * 4 + 2])
        d = float(params[i * 4 + 3])
        result = result + _single_peak(x, peak_shape, a, b, c, d)
    return result


def compute_fwhm(peak_shape: str, c: float, d: float = 0.0) -> float:
    """Return the FWHM (cm^-1) given the 3rd/4th popt slots for a given shape."""
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return float(2.0 * abs(c) * np.sqrt(2.0 * np.log(2.0)))
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return float(abs(c))  # for pseudo-Voigt we fit FWHM directly in slot c
    return float(2.0 * abs(c))  # lorentzian: c is HWHM


def eta_for_shape(peak_shape: str, d_slot: float) -> float:
    """Return the lorentzian fraction η implied by the shape + 4th slot.

    - Lorentzian → 1.0
    - Gaussian   → 0.0
    - Voigt      → slot value clipped to [0,1]
    """
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return 0.0
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return float(np.clip(d_slot, 0.0, 1.0))
    return 1.0


def width_seed_from_detected(peak_shape: str, detected_width: float) -> float:
    """Turn a `detect_peaks`-style width (≈ FWHM-ish) into the initial 3rd-slot
    value for the requested shape so the fitter starts on the right scale."""
    w = max(float(detected_width), 0.5)
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return w / (2.0 * np.sqrt(2.0 * np.log(2.0)))  # σ
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return w  # we fit FWHM directly
    return w / 2.0  # lorentzian HWHM


def width_bounds_for_shape(peak_shape: str, shift_range: float, detected_c: Optional[float] = None) -> Tuple[float, float]:
    """Return (lower, upper) bounds for the 3rd-slot width parameter."""
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        # σ bounds — σ = FWHM / (2·√(2·ln2)), cap at equivalent of FWHM ≈ 100
        lo, hi = 0.05, min(50.0 / (2.0 * np.sqrt(2.0 * np.log(2.0))),
                           max(5.0, shift_range / 3.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))))
    elif shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        # FWHM bounds
        lo, hi = 0.2, min(100.0, max(10.0, shift_range / 3.0))
    else:
        # Lorentzian γ (HWHM) bounds — cap at 50 (FWHM up to 100 cm⁻¹).
        # This is the original value that prevents the solver from settling on
        # unphysically wide peaks spanning the entire spectrum.
        lo, hi = 0.2, min(50.0, max(5.0, shift_range / 3.0))
    if detected_c is not None and detected_c > 0:
        lo = max(lo, detected_c * 0.2)
        hi = min(hi, detected_c * 5.0)
    return float(lo), float(hi)


# -------------------- Backward-compatibility wrappers --------------------

def multi_lorentzian(x: np.ndarray, *params) -> np.ndarray:
    """Multi-peak Lorentzian evaluator (back-compat wrapper around ``multi_peak``)."""
    return multi_peak(x, "lorentzian", *params)


# -------------------- lmfit Integration --------------------

def lmfit_lorentzian(x, amplitude, center, sigma, baseline=0):
    """Lorentzian for lmfit. Amplitude = peak height, sigma = HWHM γ."""
    return amplitude / (1 + ((x - center) / sigma) ** 2) + baseline


def lmfit_gaussian(x, amplitude, center, sigma, baseline=0):
    """Gaussian for lmfit. Amplitude = peak height, sigma = standard deviation."""
    c = sigma if abs(sigma) > 1e-12 else 1e-12
    return amplitude * np.exp(-((x - center) ** 2) / (2.0 * c ** 2)) + baseline


def lmfit_pseudo_voigt(x, amplitude, center, sigma, fraction):
    """Pseudo-Voigt for lmfit. Amplitude = peak height at center, sigma = FWHM, fraction = η ∈ [0,1].

    No per-peak baseline — pseudo-Voigt uses its 4 slots for (amp, center, fwhm, η).
    Per-peak baseline is redundant with the global_baseline in the composite model.
    """
    w = sigma if abs(sigma) > 1e-12 else 1e-12
    eta_c = float(np.clip(fraction, 0.0, 1.0))
    gamma = w / 2.0
    sig = w / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    L = amplitude / (1.0 + ((x - center) / gamma) ** 2)
    G = amplitude * np.exp(-((x - center) ** 2) / (2.0 * sig ** 2))
    return eta_c * L + (1.0 - eta_c) * G


def _model_func_for(peak_shape: str):
    """Return the lmfit model function for the given shape."""
    shape = (peak_shape or "lorentzian").lower()
    if shape == "gaussian":
        return lmfit_gaussian
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return lmfit_pseudo_voigt
    return lmfit_lorentzian


def _extra_param_name_for(peak_shape: str) -> str:
    """Name of the 4th per-peak lmfit parameter ('baseline' or 'fraction')."""
    shape = (peak_shape or "lorentzian").lower()
    if shape in ("voigt", "pseudo_voigt", "pseudovoigt"):
        return "fraction"
    return "baseline"


def _normalize_rigid_constraints(rc):
    """Accept rigid-constraints dicts with str OR int keys and return a dict with
    integer keys.

    The frontend sends JSON, so object keys are always strings ('0', '1', ...),
    but the fitters look up constraints by peak index (int). Without this
    normalization ``peak_idx in rigid_cons`` is always False and the
    constraints are silently ignored.
    """
    if not rc:
        return {}
    normalized = {}
    for key, val in rc.items():
        try:
            normalized[int(key)] = val
        except (TypeError, ValueError):
            # Skip entries with non-numeric keys rather than crashing
            continue
    return normalized


def create_lmfit_model(num_peaks, peak_shape: str = "lorentzian"):
    """Create an lmfit model for multiple peaks of the given shape.

    All shapes share the per-peak parameters ``{prefix}amplitude``, ``{prefix}center``,
    ``{prefix}sigma``. The 4th per-peak parameter is ``{prefix}baseline`` for
    Lorentzian/Gaussian and ``{prefix}fraction`` (mixing η ∈ [0,1]) for pseudo-Voigt.
    """
    model_func = _model_func_for(peak_shape)
    extra_name = _extra_param_name_for(peak_shape)
    shape = (peak_shape or "lorentzian").lower()
    is_voigt = shape in ("voigt", "pseudo_voigt", "pseudovoigt")

    def _add_peak_params(params, prefix, center_val):
        params.add(f'{prefix}amplitude', value=100.0, min=0)
        params.add(f'{prefix}center', value=center_val, min=0)
        params.add(f'{prefix}sigma', value=5.0, min=0.1, max=100)
        if is_voigt:
            # Mixing fraction: start at 0.5, constrained to [0, 1].
            params.add(f'{prefix}fraction', value=0.5, min=0.0, max=1.0)
        else:
            params.add(f'{prefix}baseline', value=0, min=0)

    single_model = Model(model_func, prefix='p1_')
    params = Parameters()
    _add_peak_params(params, 'p1_', 1000)

    if num_peaks == 1:
        params.add('global_baseline', value=0, min=0)
        return single_model, params

    model = single_model
    for i in range(2, num_peaks + 1):
        prefix = f'p{i}_'
        peak_model = Model(model_func, prefix=prefix)
        _add_peak_params(params, prefix, 1000 + (i - 1) * 100)
        model = model + peak_model

    params.add('global_baseline', value=0, min=0)
    return model, params


def initialize_lmfit_params(params, raman_shift, intensity, literature_peaks=None,
                            shift_range=None, peak_sensitivity=0.05,
                            peak_shape: str = "lorentzian"):
    """Initialize lmfit Parameters object with better starting values and multiple attempts if needed.

    Args:
        params: lmfit Parameters object
        raman_shift: Raman shift values
        intensity: Intensity values
        literature_peaks: Optional list of peaks from literature
        shift_range: Optional range of Raman shifts to consider
        peak_sensitivity: Sensitivity for peak detection (replaces st.session_state.get('peak_sensitivity', 0.05))

    Returns:
        Initialized Parameters object
    """
    extra_name = _extra_param_name_for(peak_shape)

    def _set_extra(params_obj, prefix, shape):
        """Set the 4th per-peak param to a sensible default for the shape."""
        name = f"{prefix}{_extra_param_name_for(shape)}"
        if name not in params_obj:
            return
        if _extra_param_name_for(shape) == "fraction":
            params_obj[name].value = 0.5  # neutral mixing
        else:
            params_obj[name].value = 0

    # First detect peaks in the actual spectrum with improved sensitivity
    sensitivity = peak_sensitivity
    detected_peaks = detect_peaks(raman_shift, intensity, prominence=sensitivity, adaptive=True)

    # Determine the number of peaks from the parameters
    num_peaks = len([p for p in params.keys() if p.endswith('_amplitude')])

    # Set global baseline to minimum intensity
    if 'global_baseline' in params:
        params['global_baseline'].value = np.min(intensity)

    # Filter literature peaks based on the available spectrum range if provided
    filtered_lit_peaks = []
    if literature_peaks:
        if shift_range:
            min_shift, max_shift = shift_range
            filtered_lit_peaks = [
                peak for peak in literature_peaks
                if min_shift <= peak['position'] <= max_shift
            ]
        else:
            min_shift, max_shift = np.min(raman_shift), np.max(raman_shift)
            filtered_lit_peaks = [
                peak for peak in literature_peaks
                if min_shift <= peak['position'] <= max_shift
            ]

    # Baseline parameter adjustments
    baseline = np.min(intensity)
    max_intensity = np.max(intensity) - baseline

    # Create multiple initialization strategies
    strategies = []

    # Strategy 1: Use detected peaks if enough are found
    # BUT ONLY if we don't already have valid manual parameters
    has_manual_params = any(
        params[f'p{i}_center'].value != 1000 + (i - 1) * 100
        for i in range(1, num_peaks + 1)
    )

    if not has_manual_params and len(detected_peaks) >= num_peaks:
        strategy1 = params.copy()
        for i in range(1, num_peaks + 1):
            peak = detected_peaks[i - 1]
            strategy1[f'p{i}_amplitude'].value = peak['height']
            strategy1[f'p{i}_center'].value = peak['position']
            strategy1[f'p{i}_sigma'].value = width_seed_from_detected(peak_shape, peak['width'])
            _set_extra(strategy1, f'p{i}_', peak_shape)
        strategies.append(("detected_peaks", strategy1))
    elif has_manual_params:
        # If we have manual parameters, use them as the primary strategy
        strategies.append(("manual_params", params.copy()))

    # Strategy 2: Use literature peaks if available
    if filtered_lit_peaks and len(filtered_lit_peaks) >= num_peaks:
        strategy2 = params.copy()
        for i in range(1, num_peaks + 1):
            peak = filtered_lit_peaks[i - 1]
            # Estimate amplitude based on intensity descriptor or use default
            intensity_factor = 0.5  # Default
            if peak.get('intensity'):
                intensity_factor = {
                    'strong': 0.8, 'medium': 0.5, 'weak': 0.3,
                    'intense': 1.0, 'sharp': 0.7, 'broad': 0.4
                }.get(peak['intensity'].lower(), 0.5)

            amplitude = max_intensity * intensity_factor
            strategy2[f'p{i}_amplitude'].value = amplitude
            strategy2[f'p{i}_center'].value = peak['position']
            strategy2[f'p{i}_sigma'].value = width_seed_from_detected(peak_shape, 10.0)
            _set_extra(strategy2, f'p{i}_', peak_shape)
        strategies.append(("literature_peaks", strategy2))

    # Strategy 3: Hybrid approach - find detected peaks near literature positions
    if filtered_lit_peaks and detected_peaks:
        strategy3 = params.copy()
        for i in range(1, num_peaks + 1):
            if i - 1 < len(filtered_lit_peaks):
                lit_peak = filtered_lit_peaks[i - 1]
                # Find closest detected peak
                closest_peak = None
                min_distance = float('inf')
                for dp in detected_peaks:
                    distance = abs(dp['position'] - lit_peak['position'])
                    if distance < min_distance and distance < 20:  # Within 20 cm^-1
                        min_distance = distance
                        closest_peak = dp

                if closest_peak:
                    # Use detected peak with literature position as a guide
                    strategy3[f'p{i}_amplitude'].value = closest_peak['height']
                    strategy3[f'p{i}_center'].value = lit_peak['position']  # Use literature position
                    strategy3[f'p{i}_sigma'].value = width_seed_from_detected(peak_shape, closest_peak['width'])
                    _set_extra(strategy3, f'p{i}_', peak_shape)
                else:
                    # Fall back to literature peak with estimated amplitude
                    intensity_factor = 0.5
                    if lit_peak.get('intensity'):
                        intensity_factor = {
                            'strong': 0.8, 'medium': 0.5, 'weak': 0.3,
                            'intense': 1.0, 'sharp': 0.7, 'broad': 0.4
                        }.get(lit_peak['intensity'].lower(), 0.5)

                    strategy3[f'p{i}_amplitude'].value = max_intensity * intensity_factor
                    strategy3[f'p{i}_center'].value = lit_peak['position']
                    strategy3[f'p{i}_sigma'].value = width_seed_from_detected(peak_shape, 10.0)
                    _set_extra(strategy3, f'p{i}_', peak_shape)
            elif i - 1 < len(detected_peaks):
                # Use remaining detected peaks if we have more than literature peaks
                dp = detected_peaks[i - 1]
                strategy3[f'p{i}_amplitude'].value = dp['height']
                strategy3[f'p{i}_center'].value = dp['position']
                strategy3[f'p{i}_sigma'].value = width_seed_from_detected(peak_shape, dp['width'])
                _set_extra(strategy3, f'p{i}_', peak_shape)
        strategies.append(("hybrid", strategy3))

    # Strategy 4: Fallback - evenly spaced peaks with scaled amplitudes
    strategy4 = params.copy()
    # Get spectrum range
    min_shift, max_shift = np.min(raman_shift), np.max(raman_shift)
    # Find local maxima in the spectrum
    maxima_indices = argrelextrema(intensity, np.greater)[0]

    for i in range(1, num_peaks + 1):
        # Position evenly across spectrum or at major maxima if available
        if len(maxima_indices) >= num_peaks:
            # Choose largest maxima
            max_idx = sorted(maxima_indices, key=lambda idx: intensity[idx], reverse=True)[i - 1]
            pos = raman_shift[max_idx]
            amp = intensity[max_idx] - baseline
        else:
            pos = min_shift + i * (max_shift - min_shift) / (num_peaks + 1)
            amp = max_intensity * 0.5

        strategy4[f'p{i}_amplitude'].value = amp
        strategy4[f'p{i}_center'].value = pos
        # The fallback width guess is an ad-hoc fraction of the total range.
        # It represents a σ-like quantity already (not FWHM), so DON'T pass it
        # through width_seed_from_detected which would halve it again for Lorentzian.
        strategy4[f'p{i}_sigma'].value = (max_shift - min_shift) / (num_peaks * 5)
        _set_extra(strategy4, f'p{i}_', peak_shape)
    strategies.append(("evenly_spaced", strategy4))

    # Return the most appropriate strategy based on available information
    if detected_peaks and len(detected_peaks) >= num_peaks:
        return strategies[0][1]  # Use detected peaks strategy
    elif filtered_lit_peaks and detected_peaks:
        return strategies[2][1]  # Use hybrid strategy
    elif filtered_lit_peaks and len(filtered_lit_peaks) >= num_peaks:
        return strategies[1][1]  # Use literature peaks strategy
    else:
        return strategies[3][1]  # Use fallback strategy


# -------------------- Parameter Conversion --------------------

def convert_lmfit_result_to_popt(result, num_peaks, peak_shape: str = "lorentzian"):
    """Convert lmfit result / Parameters into the 4N+1 popt layout.

    Slot 4 is ``baseline`` for Lorentzian/Gaussian and ``fraction`` (η) for Voigt.
    """
    # Handle both result objects and Parameters objects
    params = result.params if hasattr(result, 'params') else result
    extra_name = _extra_param_name_for(peak_shape)

    popt = []
    for i in range(1, num_peaks + 1):
        prefix = f'p{i}_'
        extra_key = f'{prefix}{extra_name}'
        extra_val = params[extra_key].value if extra_key in params else 0.0
        popt.extend([
            params[f'{prefix}amplitude'].value,
            params[f'{prefix}center'].value,
            params[f'{prefix}sigma'].value,
            extra_val,
        ])

    if 'global_baseline' in params:
        popt.append(params['global_baseline'].value)
    else:
        popt.append(0.0)

    return np.array(popt)


def convert_popt_to_lmfit_params(popt, num_peaks, peak_shape: str = "lorentzian"):
    """Seed an lmfit Parameters object from a 4N+1 popt layout."""
    params = Parameters()
    expected_params = num_peaks * 4 + 1
    if len(popt) < expected_params:
        popt = np.pad(popt, (0, expected_params - len(popt)), 'constant')

    extra_name = _extra_param_name_for(peak_shape)
    is_voigt = extra_name == 'fraction'

    for i in range(1, num_peaks + 1):
        idx = (i - 1) * 4
        params.add(f'p{i}_amplitude', value=popt[idx], min=0)
        params.add(f'p{i}_center', value=popt[idx + 1], min=0)
        params.add(f'p{i}_sigma', value=popt[idx + 2], min=0.1, max=100)
        if is_voigt:
            frac = float(np.clip(popt[idx + 3], 0.0, 1.0))
            params.add(f'p{i}_fraction', value=frac, min=0.0, max=1.0)
        else:
            params.add(f'p{i}_baseline', value=popt[idx + 3], min=0)

    params.add('global_baseline', value=popt[-1], min=0)

    return params


# -------------------- Fit Quality Evaluation --------------------

def evaluate_fit_quality(fit_result, raman_shift, intensity, expected_peaks, num_peaks,
                         peak_shape: str = "lorentzian"):
    """Evaluate the quality of a fit based on statistical measures and expected peaks."""
    # Calculate predicted values
    popt = convert_lmfit_result_to_popt(fit_result, num_peaks, peak_shape=peak_shape)
    y_fit = multi_peak(raman_shift, peak_shape, *popt)

    # Calculate R-squared and RMSE
    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
    ss_residual = np.sum((intensity - y_fit) ** 2)
    r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
    rmse = np.sqrt(np.mean((intensity - y_fit) ** 2))

    # Calculate baseline score - penalize high baselines
    baseline_penalty = fit_result.params['global_baseline'].value / np.max(intensity) * 5

    # Extract peak parameters
    fitted_peaks = []
    for i in range(num_peaks):
        amp = fit_result.params[f'p{i + 1}_amplitude'].value
        pos = fit_result.params[f'p{i + 1}_center'].value
        width = fit_result.params[f'p{i + 1}_sigma'].value

        # Only consider significant peaks
        if amp > np.max(intensity) * 0.05:
            fitted_peaks.append({
                'position': pos,
                'amplitude': amp,
                'width': width
            })

    # Count missing expected peaks
    missing_peaks = 0
    for expected_peak in expected_peaks:
        if not any(abs(expected_peak['position'] - fitted_peak['position']) < 10.0
                   for fitted_peak in fitted_peaks):
            missing_peaks += 1

    # Calculate final score (lower is better)
    score = (fit_result.redchi + (1 - r_squared) * 10 +
             rmse / np.max(intensity) * 10 + missing_peaks * 5 + baseline_penalty)

    return score


# -------------------- Robust Multi-Peak Fitting --------------------

def robust_multi_peak_fit(raman_shift, intensity, initial_params=None, num_peaks=None,
                          max_iterations=5, use_rigid_constraints=False, rigid_constraints=None,
                          peak_shape: str = "lorentzian"):
    """
    Perform a robust multi-peak fit using multiple optimization strategies.

    This function attempts multiple fitting approaches to find the best fit:
    1. If initial_params are provided, it tries those first
    2. If that fails or no initial_params, it tries auto-detected peaks
    3. It attempts multiple optimization methods (leastsq, least_squares, trust-constr)
    4. It validates results against expected peaks to avoid getting stuck in local minima

    Args:
        raman_shift: Raman shift values (x-axis)
        intensity: Intensity values (y-axis)
        initial_params: Initial parameters (optional)
        num_peaks: Number of peaks to fit (derived from initial_params if not provided)
        max_iterations: Maximum number of optimization attempts
        use_rigid_constraints: Whether to apply rigid constraints
        rigid_constraints: Dictionary of constraints

    Returns:
        Tuple of (optimized parameters, fit information)
    """
    if LMFIT_AVAILABLE:
        # Use lmfit if available - it's more robust
        return robust_multi_peak_fit_lmfit(
            raman_shift, intensity, initial_params, num_peaks,
            max_iterations, use_rigid_constraints, rigid_constraints,
            peak_shape=peak_shape,
        )
    else:
        # Fall back to scipy curve_fit
        return fit_multi_peaks(
            raman_shift, intensity, initial_params, num_peaks,
            use_rigid_constraints, rigid_constraints,
            peak_shape=peak_shape,
        )


def robust_multi_peak_fit_lmfit(raman_shift, intensity, initial_params=None, num_peaks=None,
                                max_iterations=5, use_rigid_constraints=False, rigid_constraints=None,
                                peak_shape: str = "lorentzian"):
    """Robust multi-peak fitting using lmfit with advanced multiple optimization strategies
    and adaptive parameter adjustment."""
    try:
        # Calculate intensity statistics for better parameter estimation
        intensity_max = np.max(intensity)
        intensity_min = np.min(intensity)
        intensity_mean = np.mean(intensity)
        intensity_range = intensity_max - intensity_min

        # If no initial parameters are provided, detect peaks intelligently
        if initial_params is None or len(initial_params) == 0:
            if num_peaks is None:
                # Auto-detect the number of peaks with improved sensitivity
                detected_peaks = detect_peaks(raman_shift, intensity, adaptive=True, prominence=0.03)
                num_peaks = min(len(detected_peaks), 5) if detected_peaks else 1

        if num_peaks == 0:
            num_peaks = 1

        # Create model and parameters
        model, params = create_lmfit_model(num_peaks, peak_shape=peak_shape)
        extra_name = _extra_param_name_for(peak_shape)
        is_voigt = extra_name == "fraction"

        # Initialize parameters
        initial_lmfit_params = params.copy()

        # If we have initial_params (e.g. from manual input), use them
        if initial_params is not None and len(initial_params) > 0:
            # Convert popt array to lmfit parameters
            if isinstance(initial_params, (list, np.ndarray)):
                # Rescue boundary seeds for Voigt η (solver gets stuck at 0 or 1).
                ip_arr = np.asarray(initial_params, dtype=float).copy()
                if is_voigt:
                    for i in range(num_peaks):
                        slot = i * 4 + 3
                        if slot < len(ip_arr):
                            eta = float(ip_arr[slot])
                            if eta <= 1e-6 or eta >= 1 - 1e-6:
                                ip_arr[slot] = 0.5
                manual_params = convert_popt_to_lmfit_params(ip_arr, num_peaks, peak_shape=peak_shape)
                # Update our params with these manual values
                for name, param in manual_params.items():
                    if name in params:
                        params[name].value = param.value
                        # Set tighter bounds for manual parameters to prevent drifting too far
                        if 'center' in name:
                            params[name].min = param.value - 20
                            params[name].max = param.value + 20
            elif hasattr(initial_params, 'valuesdict'):
                # It's already a Parameters object
                params = initial_params.copy()
        else:
            # Only use smart initialization if we don't have manual parameters
            params = initialize_lmfit_params(params, raman_shift, intensity, peak_shape=peak_shape)

        # Enhanced parameter constraints for stability.
        # Normalize rigid_constraints keys (JSON sends strings, we look up ints).
        rigid_cons = _normalize_rigid_constraints(rigid_constraints)
        use_rigid = bool(use_rigid_constraints and rigid_cons)

        # Track lmfit parameter names that were set by the user's rigid
        # constraints so we NEVER loosen them in the fallback / relax step.
        rigid_param_names: set = set()

        for i in range(1, num_peaks + 1):
            prefix = f'p{i}_'
            peak_idx = i - 1  # 0-indexed for constraints dict
            peak_rigid = rigid_cons.get(peak_idx) if use_rigid else None

            # Amplitude constraints
            if f'{prefix}amplitude' in params:
                if peak_rigid and 'amplitude' in peak_rigid:
                    amp_min, amp_max = peak_rigid['amplitude']
                    params[f'{prefix}amplitude'].min = float(amp_min)
                    params[f'{prefix}amplitude'].max = float(amp_max)
                    rigid_param_names.add(f'{prefix}amplitude')
                else:
                    # Default constraints: must be positive and reasonable
                    params[f'{prefix}amplitude'].min = intensity_range * 0.001
                    params[f'{prefix}amplitude'].max = intensity_range * 5

                # Ensure initial value is within bounds
                current_val = params[f'{prefix}amplitude'].value
                params[f'{prefix}amplitude'].value = np.clip(
                    current_val,
                    params[f'{prefix}amplitude'].min,
                    params[f'{prefix}amplitude'].max
                )

            # Position constraints
            if f'{prefix}center' in params:
                if peak_rigid and 'position' in peak_rigid:
                    pos_min, pos_max = peak_rigid['position']
                    params[f'{prefix}center'].min = float(pos_min)
                    params[f'{prefix}center'].max = float(pos_max)
                    rigid_param_names.add(f'{prefix}center')
                else:
                    # Use initial position from sample spectrum to keep peaks near original positions
                    # This prevents peak swapping during optimization
                    current_center = params[f'{prefix}center'].value
                    position_tolerance = 50.0  # +/-50 cm^-1
                    params[f'{prefix}center'].min = current_center - position_tolerance
                    params[f'{prefix}center'].max = current_center + position_tolerance

            # Width constraints: physically reasonable (shape-aware)
            if f'{prefix}sigma' in params:
                if peak_rigid and 'width' in peak_rigid:
                    # Rigid constraints are given as FWHM; convert to the width
                    # parameter the shape actually fits (γ / σ / FWHM).
                    width_min_fwhm, width_max_fwhm = peak_rigid['width']
                    lo_s = width_seed_from_detected(peak_shape, width_min_fwhm)
                    hi_s = width_seed_from_detected(peak_shape, width_max_fwhm)
                    params[f'{prefix}sigma'].min = float(min(lo_s, hi_s))
                    params[f'{prefix}sigma'].max = float(max(lo_s, hi_s))
                    rigid_param_names.add(f'{prefix}sigma')
                else:
                    shift_span = float(np.max(raman_shift) - np.min(raman_shift))
                    lo_s, hi_s = width_bounds_for_shape(peak_shape, shift_span)
                    params[f'{prefix}sigma'].min = lo_s
                    params[f'{prefix}sigma'].max = hi_s

                # Ensure initial width is reasonable
                current_width = params[f'{prefix}sigma'].value
                params[f'{prefix}sigma'].value = np.clip(
                    current_width,
                    params[f'{prefix}sigma'].min,
                    params[f'{prefix}sigma'].max
                )

            if is_voigt and f'{prefix}fraction' in params:
                params[f'{prefix}fraction'].min = 0.0
                params[f'{prefix}fraction'].max = 1.0
            elif f'{prefix}baseline' in params:
                # Allow negative baseline (common after background subtraction)
                params[f'{prefix}baseline'].min = -intensity_range * 0.5
                params[f'{prefix}baseline'].max = intensity_mean * 0.5 + intensity_range * 0.2

        # Global baseline
        if 'global_baseline' in params:
            # Allow negative baseline especially for subtracted data
            params['global_baseline'].min = min(0, intensity_min - intensity_range * 0.1)
            params['global_baseline'].max = max(intensity_mean * 2, intensity_min + intensity_range)

        # Advanced optimization strategies with progressive relaxation
        optimization_configs = [
            {'method': 'leastsq', 'max_nfev': 5000, 'ftol': 1e-7, 'xtol': 1e-7},
            {'method': 'least_squares', 'max_nfev': 4000, 'ftol': 1e-6, 'xtol': 1e-6},
            {'method': 'powell', 'max_nfev': 3000, 'ftol': 1e-5, 'xtol': 1e-5},
            {'method': 'nelder', 'max_nfev': 3000},
            {'method': 'differential_evolution', 'max_nfev': 2000},
        ]

        best_result = None
        best_score = float('inf')

        # Detect peaks for validation
        expected_peaks = detect_peaks(raman_shift, intensity, prominence=0.03, adaptive=True)

        # Try different optimization methods.
        # Suppress lmfit's "keyword argument ftol/xtol does not match" warnings:
        # we pass ftol/xtol to control the underlying solver, but lmfit's Model
        # sees them as unknown kwargs and emits noisy UserWarnings on each call.
        import warnings as _warn
        for idx, config in enumerate(optimization_configs[:max_iterations]):
            try:
                method = config['method']
                fit_kws = {k: v for k, v in config.items() if k != 'method'}

                with _warn.catch_warnings():
                    _warn.filterwarnings("ignore", message=".*keyword argument.*does not match.*")
                    result = model.fit(intensity, params, x=raman_shift, method=method,
                                   nan_policy='omit', **fit_kws)

                if result.success or result.errorbars:
                    # Calculate comprehensive quality score
                    score = evaluate_fit_quality(
                        result, raman_shift, intensity, expected_peaks, num_peaks,
                        peak_shape=peak_shape,
                    )

                    # Additional validation: check for physical validity
                    valid_fit = True
                    for i in range(1, num_peaks + 1):
                        prefix = f'p{i}_'
                        amp = result.params[f'{prefix}amplitude'].value
                        pos = result.params[f'{prefix}center'].value
                        width = result.params[f'{prefix}sigma'].value

                        # Validate parameters
                        if amp <= 0 or amp > intensity_range * 10:
                            valid_fit = False
                            break
                        if pos < np.min(raman_shift) - 100 or pos > np.max(raman_shift) + 100:
                            valid_fit = False
                            break
                        if width < 0.1 or width > 200:
                            valid_fit = False
                            break

                    if valid_fit and score < best_score:
                        best_score = score
                        best_result = result

                        # If we have an excellent fit, stop early
                        if score < 1.5 and result.redchi < 2.0:
                            break

            except Exception as e:
                # Try next method
                continue

        # If all methods failed, try a simplified fit with relaxed constraints
        # — but NEVER loosen parameters that the user locked via rigid_constraints.
        if best_result is None:
            try:
                for i in range(1, num_peaks + 1):
                    prefix = f'p{i}_'
                    amp_key = f'{prefix}amplitude'
                    sig_key = f'{prefix}sigma'
                    if amp_key in params and amp_key not in rigid_param_names:
                        params[amp_key].min = 0
                        params[amp_key].max = intensity_range * 10
                    if sig_key in params and sig_key not in rigid_param_names:
                        params[sig_key].min = 0.1
                        params[sig_key].max = 100

                # Try one last fit with leastsq and relaxed settings
                result = model.fit(intensity, params, x=raman_shift, method='leastsq',
                                   nan_policy='omit', max_nfev=10000)

                if result.success or len(result.params) > 0:
                    best_result = result
            except Exception:
                pass

        # Helper: clamp a popt array into the lmfit param min/max — guarantees
        # rigid bounds are respected even on the error/fallback paths.
        def _clamp_popt_to_params(popt_arr):
            popt_arr = np.asarray(popt_arr, dtype=float).copy()
            for i in range(num_peaks):
                prefix = f'p{i + 1}_'
                for slot_off, pname in (
                    (0, f'{prefix}amplitude'),
                    (1, f'{prefix}center'),
                    (2, f'{prefix}sigma'),
                ):
                    idx = i * 4 + slot_off
                    if idx < len(popt_arr) and pname in params:
                        lo, hi = params[pname].min, params[pname].max
                        if lo is not None and hi is not None and lo < hi:
                            popt_arr[idx] = float(np.clip(popt_arr[idx], lo, hi))
                # 4th slot: only clamp for voigt η (which lives in [0,1])
                frac_key = f'{prefix}fraction'
                if frac_key in params and i * 4 + 3 < len(popt_arr):
                    popt_arr[i * 4 + 3] = float(np.clip(popt_arr[i * 4 + 3], 0.0, 1.0))
            return popt_arr

        # If still no result, return initial parameters (clamped into bounds)
        if best_result is None:
            expected_params = num_peaks * 4 + 1
            if initial_params is None or len(initial_params) < expected_params:
                init_array = []
                for i in range(num_peaks):
                    pos = (np.min(raman_shift) +
                           (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1))
                    init_array.extend([intensity_range * 0.5, pos, 5.0, 0.0])
                init_array.append(intensity_min)
                init_array = _clamp_popt_to_params(np.array(init_array))
                return init_array, {
                    'success': False,
                    'message': 'All fitting methods failed',
                    'r_squared': 0.0
                }
            else:
                return _clamp_popt_to_params(np.asarray(initial_params, dtype=float)), {
                    'success': False,
                    'message': 'All fitting methods failed',
                    'r_squared': 0.0
                }

        # Convert result back to popt format
        popt = convert_lmfit_result_to_popt(best_result, num_peaks, peak_shape=peak_shape)

        # Calculate R-squared for additional quality metric
        fit_intensity = multi_peak(raman_shift, peak_shape, *popt)
        ss_tot = np.sum((intensity - np.mean(intensity)) ** 2)
        ss_res = np.sum((intensity - fit_intensity) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Create comprehensive fit info
        fit_info = {
            'success': best_result.success,
            'redchi': best_result.redchi,
            'aic': best_result.aic,
            'bic': best_result.bic,
            'r_squared': r_squared,
            'peaks': [],
            'baseline': popt[-1],
            'stats': {
                'success': best_result.success,
                'redchi': best_result.redchi,
                'chisqr': best_result.chisqr,
                'aic': best_result.aic,
                'bic': best_result.bic,
                'nfev': best_result.nfev,
                'r_squared': r_squared
            }
        }

        # Extract peak parameters — each peak occupies 4 slots in popt (see module docstring)
        for i in range(num_peaks):
            c = float(popt[i * 4 + 2])
            d = float(popt[i * 4 + 3])
            fit_info['peaks'].append({
                'amplitude': float(popt[i * 4]),
                'position': float(popt[i * 4 + 1]),
                'width': abs(c),
                'fwhm': compute_fwhm(peak_shape, c, d),
                'eta': eta_for_shape(peak_shape, d),
            })

        fit_info['peak_shape'] = (peak_shape or 'lorentzian').lower()
        return popt, fit_info

    except Exception as e:
        # Generate reasonable fallback parameters
        n_pk = num_peaks if num_peaks else 1
        intensity_range = np.max(intensity) - np.min(intensity) if len(intensity) > 0 else 1
        intensity_min = np.min(intensity) if len(intensity) > 0 else 0

        fallback_params = []
        for i in range(n_pk):
            pos = (np.min(raman_shift) +
                   (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (n_pk + 1))
            fallback_params.extend([intensity_range * 0.3, pos, 5.0, 0.0])
        fallback_params.append(intensity_min)
        fallback_params = np.asarray(fallback_params, dtype=float)

        # Honor rigid constraints even on this error path — otherwise a user
        # who set hard bounds could end up looking at a result that ignores
        # them entirely when the solver throws.
        rigid_cons_err = _normalize_rigid_constraints(rigid_constraints)
        if use_rigid_constraints and rigid_cons_err:
            for i in range(n_pk):
                pr = rigid_cons_err.get(i)
                if not pr:
                    continue
                if 'amplitude' in pr:
                    lo, hi = pr['amplitude']
                    fallback_params[i * 4] = float(np.clip(fallback_params[i * 4], lo, hi))
                if 'position' in pr:
                    lo, hi = pr['position']
                    fallback_params[i * 4 + 1] = float(np.clip(fallback_params[i * 4 + 1], lo, hi))
                if 'width' in pr:
                    lo_fwhm, hi_fwhm = pr['width']
                    lo_s = width_seed_from_detected(peak_shape, lo_fwhm)
                    hi_s = width_seed_from_detected(peak_shape, hi_fwhm)
                    lo_s, hi_s = min(lo_s, hi_s), max(lo_s, hi_s)
                    fallback_params[i * 4 + 2] = float(np.clip(fallback_params[i * 4 + 2], lo_s, hi_s))

        return fallback_params, {
            'success': False,
            'message': str(e),
            'r_squared': 0.0
        }


# -------------------- scipy curve_fit Based Fitting --------------------

def fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks,
                    use_rigid_constraints=False, rigid_constraints=None,
                    peak_shape: str = "lorentzian"):
    """Fit multiple peaks (Lorentzian / Gaussian / pseudo-Voigt) to a spectrum
    via scipy.optimize.curve_fit with multi-strategy optimization."""
    # Calculate expected parameters (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1

    # Apply light smoothing to reduce noise for better peak detection and fitting
    # Use Savitzky-Golay filter which preserves peak shapes better than moving average
    try:
        # Window length should be odd and smaller than data length
        window_length = min(11, len(intensity) // 3)
        if window_length % 2 == 0:
            window_length += 1
        if window_length >= 5:  # Need at least 5 points for savgol
            intensity_smoothed = savgol_filter(intensity, window_length, 3)  # 3rd order polynomial
            # Use smoothed data for peak detection, original for fitting
        else:
            intensity_smoothed = intensity.copy()
    except:
        intensity_smoothed = intensity.copy()

    # Calculate intensity statistics for better bounds (use original intensity)
    intensity_max = np.max(intensity)
    intensity_min = np.min(intensity)
    intensity_mean = np.mean(intensity)
    intensity_std = np.std(intensity)
    intensity_range = intensity_max - intensity_min

    # Determine reasonable upper bound for amplitude based on data statistics
    max_reasonable_amplitude = min(intensity_range * 3, intensity_mean + 10 * intensity_std)

    # ALWAYS try to detect peaks for THIS specific spectrum using SMOOTHED data
    # Even if we have initial_params, detecting peaks for each spectrum is crucial
    # Store in variable accessible throughout function
    detected_peaks_for_spectrum = detect_peaks(
        raman_shift, intensity_smoothed, prominence=0.03, adaptive=True
    )
    detected_peaks = detected_peaks_for_spectrum  # For backwards compatibility

    # Extra-slot default: 0 for Lorentzian/Gaussian (vestigial baseline), 0.5 for Voigt (eta).
    is_voigt = _extra_param_name_for(peak_shape) == "fraction"
    extra_default = 0.5 if is_voigt else 0.0

    # Respect user-provided initial_params when they're valid. Only fall back to
    # auto-detected peaks when the caller didn't supply seeds.
    has_user_seeds = (
        initial_params is not None
        and len(initial_params) >= expected_params
    )

    if has_user_seeds:
        initial_params = np.asarray(initial_params, dtype=float)
        # For Voigt, rescue seeds that sit exactly on a boundary — the solver
        # has trouble escaping η=0 or η=1 for peaks that are genuinely mixed.
        if is_voigt:
            initial_params = initial_params.copy()
            for i in range(num_peaks):
                slot = i * 4 + 3
                if slot < len(initial_params):
                    eta = float(initial_params[slot])
                    if eta <= 1e-6 or eta >= 1 - 1e-6:
                        initial_params[slot] = 0.5
    else:
        # No user seeds — prefer auto-detected peaks, else space evenly.
        if detected_peaks and len(detected_peaks) >= num_peaks:
            initial_params = []
            for i in range(num_peaks):
                peak = detected_peaks[i]
                initial_params.extend([
                    peak['height'],
                    peak['position'],
                    width_seed_from_detected(peak_shape, peak.get('width', 5.0)),
                    extra_default,
                ])
            initial_params.append(intensity_min)
        else:
            padded_params = np.zeros(expected_params)
            for i in range(num_peaks):
                pos = (np.min(raman_shift) +
                       (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1))
                pos_idx = np.argmin(np.abs(raman_shift - pos))
                local_intensity = intensity[max(0, pos_idx - 5):min(len(intensity), pos_idx + 5)]
                amp = (np.max(local_intensity) - intensity_min
                       if len(local_intensity) > 0 else intensity_range * 0.5)
                fwhm_guess = (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks * 10)
                fwhm_guess = float(np.clip(fwhm_guess, 1.0, 40.0))
                idx = i * 4
                padded_params[idx] = amp
                padded_params[idx + 1] = pos
                padded_params[idx + 2] = width_seed_from_detected(peak_shape, fwhm_guess)
                padded_params[idx + 3] = extra_default
            padded_params[-1] = intensity_min
            initial_params = padded_params

    # Ensure proper parameter array length
    if len(initial_params) > expected_params:
        initial_params = initial_params[:expected_params]
    elif len(initial_params) < expected_params:
        temp = np.zeros(expected_params)
        temp[:len(initial_params)] = initial_params
        temp[-1] = intensity_min if temp[-1] == 0 else temp[-1]
        initial_params = temp

    # Adaptive bounds - tighter when we have detected peaks, wider otherwise
    bounds_low = []
    bounds_high = []

    # Check if we have good detected peaks to constrain the fit
    has_good_peaks = (detected_peaks_for_spectrum and
                      len(detected_peaks_for_spectrum) >= num_peaks)

    # Normalize rigid_constraints keys (JSON sends strings, we look up ints).
    rigid_cons = _normalize_rigid_constraints(rigid_constraints)
    use_rigid = bool(use_rigid_constraints and rigid_cons)

    # Track which indices in bounds_low / bounds_high are LOCKED by a user
    # rigid constraint. These must NEVER be relaxed by the multi-tier solver
    # nor violated by any fallback path.
    rigid_bound_indices: set = set()

    for i in range(num_peaks):
        # Check if rigid constraints apply for this peak
        peak_idx = i  # 0-indexed
        peak_rigid = rigid_cons.get(peak_idx) if use_rigid else None

        # Amplitude
        if peak_rigid and 'amplitude' in peak_rigid:
            amp_min, amp_max = peak_rigid['amplitude']
            bounds_low.append(float(amp_min))
            bounds_high.append(float(amp_max))
            rigid_bound_indices.add(i * 4)
        else:
            # Amplitude: must be positive, but allow very wide range
            bounds_low.append(0)  # Amplitude is physically positive
            bounds_high.append(max(intensity_range * 20, intensity_max * 5))  # Very permissive upper bound

        # Position
        if peak_rigid and 'position' in peak_rigid:
            pos_min, pos_max = peak_rigid['position']
            bounds_low.append(float(pos_min))
            bounds_high.append(float(pos_max))
            rigid_bound_indices.add(i * 4 + 1)
        else:
            # Position bounds - Use INITIAL PARAMS from sample spectrum to keep peaks near
            # original positions. This prevents peak swapping during optimization.
            if initial_params is not None and len(initial_params) > i * 4 + 1:
                # Get the initial position for this peak from sample spectrum fit
                initial_pos = initial_params[i * 4 + 1]
                # Allow only +/-50 cm^-1 deviation from initial sample position
                position_tolerance = 50.0
                bounds_low.append(initial_pos - position_tolerance)
                bounds_high.append(initial_pos + position_tolerance)
            elif has_good_peaks and i < len(detected_peaks_for_spectrum):
                # Fallback: use detected peaks if no initial params
                detected_pos = detected_peaks_for_spectrum[i]['position']
                position_tolerance = 50.0
                bounds_low.append(detected_pos - position_tolerance)
                bounds_high.append(detected_pos + position_tolerance)
            else:
                # No guidance - allow wide exploration
                margin = (np.max(raman_shift) - np.min(raman_shift)) * 0.1  # 10% margin
                bounds_low.append(np.min(raman_shift) - margin)
                bounds_high.append(np.max(raman_shift) + margin)

        # Width (shape-aware)
        if peak_rigid and 'width' in peak_rigid:
            # Rigid constraints are given in FWHM — convert to the shape's width space.
            fwhm_min, fwhm_max = peak_rigid['width']
            lo_s = width_seed_from_detected(peak_shape, fwhm_min)
            hi_s = width_seed_from_detected(peak_shape, fwhm_max)
            bounds_low.append(float(min(lo_s, hi_s)))
            bounds_high.append(float(max(lo_s, hi_s)))
            rigid_bound_indices.add(i * 4 + 2)
        else:
            shift_span = float(np.max(raman_shift) - np.min(raman_shift))
            if has_good_peaks and i < len(detected_peaks_for_spectrum):
                det_c = width_seed_from_detected(peak_shape,
                                                 detected_peaks_for_spectrum[i].get('width', 10.0))
                lo_s, hi_s = width_bounds_for_shape(peak_shape, shift_span, detected_c=det_c)
            else:
                lo_s, hi_s = width_bounds_for_shape(peak_shape, shift_span)
            bounds_low.append(lo_s)
            bounds_high.append(hi_s)

        # 4th slot: fraction η ∈ [0,1] for Voigt, else individual baseline (signed)
        if is_voigt:
            bounds_low.append(0.0)
            bounds_high.append(1.0)
        else:
            bounds_low.append(min(-intensity_range, intensity_min - intensity_range * 0.5))
            bounds_high.append(max(intensity_mean * 2, intensity_max))

    # Global baseline: very permissive
    bounds_low.append(min(intensity_min - intensity_range, -intensity_range))  # Allow significant negative values
    bounds_high.append(max(intensity_mean * 5, intensity_max * 2))

    # Intelligent multi-strategy optimization with adaptive complexity
    # Fast strategies first, then progressively more robust (and slower) methods

    # TIER 1: Fast strategies (try first, ~0.5-1s per spectrum)
    fast_strategies = [
        {'method': 'trf', 'ftol': 1e-7, 'xtol': 1e-7, 'gtol': 1e-7, 'maxfev': 20000},
        {'method': 'dogbox', 'ftol': 1e-7, 'xtol': 1e-7, 'gtol': 1e-7, 'maxfev': 15000},
    ]

    # TIER 2: Medium strategies with perturbation (if fast fails, ~1-2s per spectrum)
    medium_strategies = [
        {'method': 'trf', 'ftol': 1e-7, 'xtol': 1e-7, 'gtol': 1e-7, 'maxfev': 25000, 'perturb': 0.1},
        {'method': 'dogbox', 'ftol': 1e-7, 'xtol': 1e-7, 'gtol': 1e-7, 'maxfev': 20000, 'perturb': 0.15},
        {'method': 'trf', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 20000,
         'multi_start': 3},  # Try 3 starting points
    ]

    # TIER 3: Robust strategies for difficult cases (only if needed, ~2-4s per spectrum)
    robust_strategies = [
        {'method': 'trf', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 30000,
         'relax_bounds': 1.5, 'multi_start': 5},
        {'method': 'dogbox', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 25000,
         'relax_bounds': 1.5, 'multi_start': 5},
    ]

    # curve_fit needs a shape-bound callable (positional *params)
    def _model_fn(x, *params):
        return multi_peak(x, peak_shape, *params)

    best_popt = None
    best_r_squared = -np.inf
    best_residual = np.inf

    # Thresholds for early stopping and strategy progression
    EXCELLENT_FIT = 0.95   # R^2 > 0.95 = excellent, stop immediately
    GOOD_FIT = 0.85        # R^2 > 0.85 = good, try 1-2 more then stop
    ACCEPTABLE_FIT = 0.7   # R^2 > 0.7 = acceptable, continue to medium strategies

    # Try strategies in tiers
    optimization_strategies = fast_strategies.copy()
    current_tier = 1

    strategy_index = 0
    while strategy_index < len(optimization_strategies):
        strategy = optimization_strategies[strategy_index]
        strategy_index += 1

        try:
            # Extract method and special options from strategy
            strategy_copy = strategy.copy()
            method = strategy_copy.pop('method')
            perturb_factor = strategy_copy.pop('perturb', 0.0)
            relax_bounds_factor = strategy_copy.pop('relax_bounds', 1.0)
            num_starts = strategy_copy.pop('multi_start', 1)  # Number of random starting points

            # Multi-start optimization: try multiple starting points
            for start_attempt in range(num_starts):
                # Prepare initial parameters (with optional perturbation)
                p0 = initial_params.copy()

                # For multi-start: always perturb except first attempt
                effective_perturb = (perturb_factor if start_attempt == 0
                                     else max(perturb_factor, 0.15))

                if effective_perturb > 0 and (start_attempt > 0 or perturb_factor > 0):
                    # Add random perturbation to escape local minima
                    for i in range(num_peaks):
                        # Perturb amplitude (+/-10-20%)
                        p0[i * 4] *= (1 + np.random.uniform(-effective_perturb, effective_perturb))
                        # Perturb position slightly
                        shift_range_val = np.max(raman_shift) - np.min(raman_shift)
                        p0[i * 4 + 1] += np.random.uniform(
                            -effective_perturb * shift_range_val * 0.02,
                            effective_perturb * shift_range_val * 0.02
                        )
                    # Ensure perturbed params stay in bounds
                    p0 = np.clip(p0, bounds_low, bounds_high)

                # Prepare bounds (with optional relaxation for wider exploration).
                # NEVER relax indices locked by the user's rigid_constraints.
                current_bounds_low = bounds_low.copy()
                current_bounds_high = bounds_high.copy()
                if relax_bounds_factor > 1.0:
                    for i in range(len(current_bounds_low)):
                        if i in rigid_bound_indices:
                            continue  # user-locked — keep the tight bound
                        if current_bounds_low[i] < 0:
                            current_bounds_low[i] *= relax_bounds_factor
                        else:
                            current_bounds_low[i] /= relax_bounds_factor
                        current_bounds_high[i] *= relax_bounds_factor

                # Perform curve fitting
                popt, pcov = curve_fit(
                    _model_fn,
                    raman_shift,
                    intensity,
                    p0=p0,
                    bounds=(current_bounds_low, current_bounds_high),
                    method=method,
                    **strategy_copy
                )

                # Calculate fit quality for this attempt
                fit_intensity = multi_peak(raman_shift, peak_shape, *popt)
                ss_tot = np.sum((intensity - np.mean(intensity)) ** 2)
                ss_res = np.sum((intensity - fit_intensity) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                # Check if this is the best fit so far
                if r_squared > best_r_squared or (r_squared == best_r_squared and
                                                   ss_res < best_residual):
                    # Validate fit: check for physical impossibilities AND missing peaks
                    valid_fit = True

                    # Check 1: Basic physical constraints
                    for i in range(num_peaks):
                        amp = popt[i * 4]
                        pos = popt[i * 4 + 1]
                        width = popt[i * 4 + 2]

                        if amp < 0 or width <= 0:
                            valid_fit = False
                            break
                        if pos < np.min(raman_shift) - 500 or pos > np.max(raman_shift) + 500:
                            valid_fit = False
                            break
                        if amp < intensity_max * 0.01:  # Very small amplitude
                            valid_fit = False
                            break

                    # Check 2: If we detected multiple strong peaks, ensure fit captures them
                    if (valid_fit and has_good_peaks and
                            len(detected_peaks_for_spectrum) >= num_peaks):
                        for detected_peak in detected_peaks_for_spectrum[:num_peaks]:
                            detected_pos = detected_peak['position']
                            detected_height = detected_peak['height']

                            has_matching_peak = False
                            for i in range(num_peaks):
                                fitted_pos = popt[i * 4 + 1]
                                fitted_amp = popt[i * 4]

                                if (abs(fitted_pos - detected_pos) < 100 and
                                        fitted_amp >= detected_height * 0.2):
                                    has_matching_peak = True
                                    break

                            if not has_matching_peak and detected_height > intensity_max * 0.3:
                                valid_fit = False
                                break

                    # Accept the fit if it passes all validation
                    if valid_fit:
                        best_popt = popt
                        best_r_squared = r_squared
                        best_residual = ss_res

                # Early stopping within multi-start: if excellent fit, no need for more starts
                if best_r_squared >= EXCELLENT_FIT:
                    break  # Exit multi-start loop

        except Exception as fit_error:
            # Continue to next starting point or strategy
            continue

        # Adaptive tier progression: decide if we need more robust strategies
        # Check after finishing all strategies in current tier
        if strategy_index >= len(optimization_strategies):
            if best_r_squared >= EXCELLENT_FIT:
                # Excellent fit - we're done!
                break
            elif best_r_squared >= GOOD_FIT and current_tier >= 2:
                # Good fit and already tried medium strategies - accept it
                break
            elif best_r_squared >= ACCEPTABLE_FIT and current_tier >= 3:
                # Acceptable fit and tried all tiers - accept it
                break
            elif current_tier == 1 and best_r_squared < GOOD_FIT:
                # Fast strategies didn't get good fit - try medium strategies
                optimization_strategies.extend(medium_strategies)
                current_tier = 2
            elif current_tier == 2 and best_r_squared < ACCEPTABLE_FIT:
                # Medium strategies didn't get acceptable fit - try robust strategies
                optimization_strategies.extend(robust_strategies)
                current_tier = 3

    # Helper: clamp a popt array into bounds_low / bounds_high. On ANY fallback
    # path this guarantees rigid constraints are honored — the user's locked
    # bounds cannot be violated even when all solver strategies fail.
    def _clamp_popt_to_bounds(arr):
        arr = np.asarray(arr, dtype=float).copy()
        limit = min(len(arr), len(bounds_low))
        for k in range(limit):
            lo = bounds_low[k]
            hi = bounds_high[k]
            if lo is not None and hi is not None and lo <= hi:
                arr[k] = float(np.clip(arr[k], lo, hi))
        return arr

    # If all strategies failed to produce ANY result, use detected peaks or initial parameters
    # But mark with low R^2 so user knows it's not a good fit
    if best_popt is None:
        # Try to use detected peaks from THIS spectrum first (better than generic initial params)
        if detected_peaks_for_spectrum and len(detected_peaks_for_spectrum) >= num_peaks:
            # Build parameters from detected peaks
            fallback_params = []
            for i in range(num_peaks):
                peak = detected_peaks_for_spectrum[i]
                amp = peak['height']
                pos = peak['position']
                c_val = width_seed_from_detected(peak_shape, peak.get('width', 5.0))
                d_val = extra_default
                fallback_params.extend([amp, pos, c_val, d_val])
            fallback_params.append(intensity_min)
            fallback_params = _clamp_popt_to_bounds(np.array(fallback_params))

            peaks = []
            for i in range(num_peaks):
                c_val = float(fallback_params[i * 4 + 2])
                d_val = float(fallback_params[i * 4 + 3])
                peaks.append({
                    'amplitude': float(fallback_params[i * 4]),
                    'position': float(fallback_params[i * 4 + 1]),
                    'width': abs(c_val),
                    'fwhm': compute_fwhm(peak_shape, c_val, d_val),
                    'eta': eta_for_shape(peak_shape, d_val),
                })

            # Calculate actual R^2 for the fallback parameters
            try:
                fallback_fit = multi_peak(raman_shift, peak_shape, *fallback_params)
                ss_tot_fb = np.sum((intensity - np.mean(intensity)) ** 2)
                ss_res_fb = np.sum((intensity - fallback_fit) ** 2)
                fallback_r_squared = 1 - (ss_res_fb / ss_tot_fb) if ss_tot_fb > 0 else 0
            except Exception:
                fallback_r_squared = 0.0

            return fallback_params, {
                'success': False,
                'error': 'Using detected peaks (optimization failed)',
                'r_squared': fallback_r_squared,
                'peaks': peaks,
                'baseline': intensity_min,
                'residual': float('inf'),
                'peak_shape': (peak_shape or 'lorentzian').lower(),
            }
        elif initial_params is not None and len(initial_params) >= expected_params:
            # Fall back to initial params as last resort (clamped into bounds).
            initial_params = _clamp_popt_to_bounds(np.asarray(initial_params, dtype=float))
            peaks = []
            for i in range(num_peaks):
                c = float(initial_params[i * 4 + 2]) if i * 4 + 2 < len(initial_params) else 1.0
                d = float(initial_params[i * 4 + 3]) if i * 4 + 3 < len(initial_params) else 0.0
                peaks.append({
                    'amplitude': float(initial_params[i * 4]) if i * 4 < len(initial_params) else 0.0,
                    'position': float(initial_params[i * 4 + 1]) if i * 4 + 1 < len(initial_params) else 0.0,
                    'width': abs(c),
                    'fwhm': compute_fwhm(peak_shape, c, d),
                    'eta': eta_for_shape(peak_shape, d),
                })

            # Calculate actual R^2 for the initial parameters
            try:
                init_fit = multi_peak(raman_shift, peak_shape, *initial_params)
                ss_tot_init = np.sum((intensity - np.mean(intensity)) ** 2)
                ss_res_init = np.sum((intensity - init_fit) ** 2)
                init_r_squared = 1 - (ss_res_init / ss_tot_init) if ss_tot_init > 0 else 0
            except Exception:
                init_r_squared = 0.0

            return initial_params, {
                'success': False,
                'error': 'Using initial parameters (optimization failed)',
                'r_squared': init_r_squared,
                'peaks': peaks,
                'baseline': initial_params[-1] if len(initial_params) > 0 else 0,
                'residual': float('inf'),
                'peak_shape': (peak_shape or 'lorentzian').lower(),
            }
        else:
            # Truly nothing to work with — still clamp to rigid bounds if set.
            clamped = (_clamp_popt_to_bounds(np.asarray(initial_params, dtype=float))
                       if initial_params is not None else initial_params)
            return clamped, {
                'success': False,
                'error': 'All optimization strategies failed',
                'r_squared': 0.0,
                'peaks': [],
                'baseline': float(clamped[-1]) if clamped is not None and len(clamped) > 0 else 0.0,
                'peak_shape': (peak_shape or 'lorentzian').lower(),
            }

    # Final safety net: if the solver drifted beyond any rigid bound (can
    # happen under numerical noise in relaxed tier-3 retries), clamp into
    # the ORIGINAL bounds_low / bounds_high before returning.
    if use_rigid:
        best_popt = _clamp_popt_to_bounds(best_popt)

    # Extract peak information from best fit
    peaks = []
    for i in range(num_peaks):
        amplitude = float(best_popt[i * 4])
        position = float(best_popt[i * 4 + 1])
        c = float(best_popt[i * 4 + 2])
        d = float(best_popt[i * 4 + 3])
        peaks.append({
            'amplitude': amplitude,
            'position': position,
            'width': abs(c),
            'fwhm': compute_fwhm(peak_shape, c, d),
            'eta': eta_for_shape(peak_shape, d),
        })

    baseline = float(best_popt[-1])

    return best_popt, {
        'success': True,
        'peaks': peaks,
        'baseline': baseline,
        'r_squared': best_r_squared,
        'residual': best_residual,
        'peak_shape': (peak_shape or 'lorentzian').lower(),
    }


# -------------------- Method Comparison --------------------

def compare_fitting_methods(raman_shift, intensity, initial_params, num_peaks,
                            peak_shape: str = "lorentzian"):
    """Compare curve_fit and lmfit performance for the same spectrum."""

    start_time_curve_fit = time.time()
    curve_fit_popt, curve_fit_info = fit_multi_peaks(
        raman_shift, intensity, initial_params, num_peaks,
        peak_shape=peak_shape,
    )
    curve_fit_time = time.time() - start_time_curve_fit

    start_time_lmfit = time.time()
    lmfit_popt, lmfit_info = robust_multi_peak_fit_lmfit(
        raman_shift, intensity, initial_params, num_peaks, max_iterations=5,
        peak_shape=peak_shape,
    )
    lmfit_time = time.time() - start_time_lmfit

    # Calculate fit quality metrics for curve_fit result
    y_curve_fit = multi_peak(raman_shift, peak_shape, *curve_fit_popt)
    residuals_curve_fit = intensity - y_curve_fit
    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
    ss_residual_curve_fit = np.sum(residuals_curve_fit ** 2)
    r_squared_curve_fit = 1 - (ss_residual_curve_fit / ss_total)
    rmse_curve_fit = np.sqrt(np.mean(residuals_curve_fit ** 2))

    # Calculate metrics for lmfit result
    y_lmfit = multi_peak(raman_shift, peak_shape, *lmfit_popt)
    residuals_lmfit = intensity - y_lmfit
    ss_residual_lmfit = np.sum(residuals_lmfit ** 2)
    r_squared_lmfit = 1 - (ss_residual_lmfit / ss_total)
    rmse_lmfit = np.sqrt(np.mean(residuals_lmfit ** 2))

    return {
        'curve_fit': {
            'time': curve_fit_time,
            'popt': curve_fit_popt,
            'info': curve_fit_info,
            'r_squared': r_squared_curve_fit,
            'rmse': rmse_curve_fit
        },
        'lmfit': {
            'time': lmfit_time,
            'popt': lmfit_popt,
            'info': lmfit_info,
            'r_squared': r_squared_lmfit,
            'rmse': rmse_lmfit,
            'stats': lmfit_info.get('stats', {})
        }
    }


# -------------------- Initial Parameter Guessing --------------------

def guess_initial_parameters(raman_shift, intensity, literature_peaks, shift_range=None):
    """Guess initial parameters for peak fitting based on literature data."""
    # First detect peaks in the actual spectrum
    detected_peaks = detect_peaks(raman_shift, intensity)

    # Filter literature peaks based on the available spectrum range
    if shift_range:
        min_shift, max_shift = shift_range
        filtered_lit_peaks = [
            peak for peak in literature_peaks
            if min_shift <= peak['position'] <= max_shift
        ]
    else:
        min_shift, max_shift = np.min(raman_shift), np.max(raman_shift)
        filtered_lit_peaks = [
            peak for peak in literature_peaks
            if min_shift <= peak['position'] <= max_shift
        ]

    # If no literature peaks in range, use detected peaks
    if not filtered_lit_peaks:
        params = []
        for peak in detected_peaks:
            # Add parameters for this peak (amplitude, position, width, individual baseline)
            params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
        # Add global baseline
        params.append(np.min(intensity))
        return params, len(detected_peaks)

    # If we have literature peaks, try to match them with detected peaks
    matched_peaks = match_literature_peaks(detected_peaks, filtered_lit_peaks)

    # If matches were found, use them
    if matched_peaks:
        params = []
        for peak in matched_peaks:
            # Add parameters for this peak (amplitude, position, width, individual baseline)
            params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
        # Add global baseline
        params.append(np.min(intensity))
        return params, len(matched_peaks)

    # If no matches, use literature peaks directly with estimated amplitudes
    baseline = np.min(intensity)
    max_intensity = np.max(intensity) - baseline

    params = []
    for peak in filtered_lit_peaks:
        # Estimate amplitude based on intensity descriptor
        if peak.get('intensity'):
            intensity_factor = {
                'strong': 0.8,
                'medium': 0.5,
                'weak': 0.3,
                'intense': 1.0,
                'sharp': 0.7,
                'broad': 0.4
            }.get(peak['intensity'].lower(), 0.5)
        else:
            intensity_factor = 0.5

        amplitude = max_intensity * intensity_factor
        width = 5.0  # Default width

        # Add parameters for this peak (amplitude, position, width, individual baseline)
        params.extend([amplitude, peak['position'], width, 0])

    # Add global baseline
    params.append(baseline)

    return params, len(filtered_lit_peaks)
