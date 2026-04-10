"""
Fitting functions for Raman spectroscopy peak deconvolution.

Provides Lorentzian peak fitting using both scipy curve_fit and lmfit,
with multiple optimization strategies and robust parameter handling.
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


# -------------------- Basic Lorentzian Functions --------------------

def lorentzian(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Lorentzian function for peak fitting."""
    return a / (1 + ((x - b) / c) ** 2) + d


def multi_lorentzian(x: np.ndarray, *params) -> np.ndarray:
    """Multiple Lorentzian peaks for deconvolution.

    Parameters:
        x: The x-values (Raman shift)
        params: Parameters in groups of 4 (amplitude, position, width, baseline)
                for each peak, plus a global baseline at the end

    Returns:
        Combined intensity from all peaks
    """
    num_peaks = (len(params) - 1) // 4
    baseline = params[-1]
    result = np.zeros_like(x) + baseline

    for i in range(num_peaks):
        a = params[i * 4]       # amplitude
        b = params[i * 4 + 1]   # position
        c = params[i * 4 + 2]   # width
        d = params[i * 4 + 3]   # individual baseline (can be 0)
        result += a / (1 + ((x - b) / c) ** 2) + d

    return result


# -------------------- lmfit Integration --------------------

def lmfit_lorentzian(x, amplitude, center, sigma, baseline=0):
    """Lorentzian function for peak fitting with lmfit."""
    return amplitude / (1 + ((x - center) / sigma) ** 2) + baseline


def create_lmfit_model(num_peaks):
    """Create an lmfit model for fitting multiple Lorentzian peaks with better defaults."""
    # Create a base model for a single peak
    single_model = Model(lmfit_lorentzian, prefix='p1_')

    # Create initial parameters for the first peak
    params = Parameters()
    params.add('p1_amplitude', value=100.0, min=0)   # Higher default amplitude
    params.add('p1_center', value=1000, min=0)
    params.add('p1_sigma', value=5.0, min=0.1, max=100)
    params.add('p1_baseline', value=0, min=0)

    # If only one peak, return the single model
    if num_peaks == 1:
        # Add global baseline
        params.add('global_baseline', value=0, min=0)
        return single_model, params

    # For multiple peaks, create a composite model
    model = single_model

    # Add additional peaks
    for i in range(2, num_peaks + 1):
        prefix = f'p{i}_'
        peak_model = Model(lmfit_lorentzian, prefix=prefix)

        # Add parameters for this peak with well-spaced positions
        params.add(f'{prefix}amplitude', value=100.0, min=0)  # Higher default amplitude
        params.add(f'{prefix}center', value=1000 + (i - 1) * 100, min=0)  # More spacing between peaks
        params.add(f'{prefix}sigma', value=5.0, min=0.1, max=100)
        params.add(f'{prefix}baseline', value=0, min=0)

        # Add this peak to the composite model
        model = model + peak_model

    # Add a global baseline parameter
    params.add('global_baseline', value=0, min=0)

    return model, params


def initialize_lmfit_params(params, raman_shift, intensity, literature_peaks=None,
                            shift_range=None, peak_sensitivity=0.05):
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
            strategy1[f'p{i}_sigma'].value = peak['width'] / 2
            strategy1[f'p{i}_baseline'].value = 0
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
            strategy2[f'p{i}_sigma'].value = 5.0
            strategy2[f'p{i}_baseline'].value = 0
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
                    strategy3[f'p{i}_sigma'].value = closest_peak['width'] / 2
                    strategy3[f'p{i}_baseline'].value = 0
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
                    strategy3[f'p{i}_sigma'].value = 5.0
                    strategy3[f'p{i}_baseline'].value = 0
            elif i - 1 < len(detected_peaks):
                # Use remaining detected peaks if we have more than literature peaks
                dp = detected_peaks[i - 1]
                strategy3[f'p{i}_amplitude'].value = dp['height']
                strategy3[f'p{i}_center'].value = dp['position']
                strategy3[f'p{i}_sigma'].value = dp['width'] / 2
                strategy3[f'p{i}_baseline'].value = 0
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
        strategy4[f'p{i}_sigma'].value = (max_shift - min_shift) / (num_peaks * 5)
        strategy4[f'p{i}_baseline'].value = 0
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

def convert_lmfit_result_to_popt(result, num_peaks):
    """Convert lmfit result or Parameters object to popt array format for compatibility with existing code."""
    popt = []

    # Handle both result objects and Parameters objects
    if hasattr(result, 'params'):
        # It's a result object
        params = result.params
    else:
        # It's already a Parameters object
        params = result

    # Extract parameters for each peak
    for i in range(1, num_peaks + 1):
        prefix = f'p{i}_'
        popt.extend([
            params[f'{prefix}amplitude'].value,
            params[f'{prefix}center'].value,
            params[f'{prefix}sigma'].value,
            params[f'{prefix}baseline'].value
        ])

    # Add global baseline
    if 'global_baseline' in params:
        popt.append(params['global_baseline'].value)
    else:
        # Add a default baseline of 0 if not present
        popt.append(0.0)

    return np.array(popt)


def convert_popt_to_lmfit_params(popt, num_peaks):
    """Convert popt array to lmfit Parameters for compatibility with existing code."""
    # Create a Parameters object
    params = Parameters()

    # Calculate expected parameter count (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1

    # If popt is shorter than expected, pad with zeros
    if len(popt) < expected_params:
        popt = np.pad(popt, (0, expected_params - len(popt)), 'constant')

    # Add parameters for each peak
    for i in range(1, num_peaks + 1):
        idx = (i - 1) * 4
        params.add(f'p{i}_amplitude', value=popt[idx], min=0)
        params.add(f'p{i}_center', value=popt[idx + 1], min=0)
        params.add(f'p{i}_sigma', value=popt[idx + 2], min=0.1, max=100)
        params.add(f'p{i}_baseline', value=popt[idx + 3], min=0)

    # Add global baseline
    params.add('global_baseline', value=popt[-1], min=0)

    return params


# -------------------- Fit Quality Evaluation --------------------

def evaluate_fit_quality(fit_result, raman_shift, intensity, expected_peaks, num_peaks):
    """Evaluate the quality of a fit based on statistical measures and expected peaks."""
    # Calculate predicted values
    popt = convert_lmfit_result_to_popt(fit_result, num_peaks)
    y_fit = multi_lorentzian(raman_shift, *popt)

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
                          max_iterations=5, use_rigid_constraints=False, rigid_constraints=None):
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
            max_iterations, use_rigid_constraints, rigid_constraints
        )
    else:
        # Fall back to scipy curve_fit
        return fit_multi_peaks(
            raman_shift, intensity, initial_params, num_peaks,
            use_rigid_constraints, rigid_constraints
        )


def robust_multi_peak_fit_lmfit(raman_shift, intensity, initial_params=None, num_peaks=None,
                                max_iterations=5, use_rigid_constraints=False, rigid_constraints=None):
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
        model, params = create_lmfit_model(num_peaks)

        # Initialize parameters
        initial_lmfit_params = params.copy()

        # If we have initial_params (e.g. from manual input), use them
        if initial_params is not None and len(initial_params) > 0:
            # Convert popt array to lmfit parameters
            if isinstance(initial_params, (list, np.ndarray)):
                manual_params = convert_popt_to_lmfit_params(initial_params, num_peaks)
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
            params = initialize_lmfit_params(params, raman_shift, intensity)

        # Enhanced parameter constraints for stability
        # Use passed arguments directly; no session state fallback
        if rigid_constraints is None:
            use_rigid = False
            rigid_cons = {}
        else:
            use_rigid = use_rigid_constraints
            rigid_cons = rigid_constraints

        for i in range(1, num_peaks + 1):
            prefix = f'p{i}_'
            peak_idx = i - 1  # 0-indexed for constraints dict

            # Amplitude constraints
            if f'{prefix}amplitude' in params:
                if use_rigid and peak_idx in rigid_cons:
                    # Apply rigid constraints
                    amp_min, amp_max = rigid_cons[peak_idx]['amplitude']
                    params[f'{prefix}amplitude'].min = amp_min
                    params[f'{prefix}amplitude'].max = amp_max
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
                if use_rigid and peak_idx in rigid_constraints:
                    # Apply rigid constraints
                    pos_min, pos_max = rigid_constraints[peak_idx]['position']
                    params[f'{prefix}center'].min = pos_min
                    params[f'{prefix}center'].max = pos_max
                else:
                    # Use initial position from sample spectrum to keep peaks near original positions
                    # This prevents peak swapping during optimization
                    current_center = params[f'{prefix}center'].value
                    position_tolerance = 50.0  # +/-50 cm^-1
                    params[f'{prefix}center'].min = current_center - position_tolerance
                    params[f'{prefix}center'].max = current_center + position_tolerance

            # Width constraints: physically reasonable
            if f'{prefix}sigma' in params:
                if use_rigid and peak_idx in rigid_constraints:
                    # Apply rigid constraints
                    width_min, width_max = rigid_constraints[peak_idx]['width']
                    params[f'{prefix}sigma'].min = width_min
                    params[f'{prefix}sigma'].max = width_max
                else:
                    params[f'{prefix}sigma'].min = 0.2
                    params[f'{prefix}sigma'].max = min(
                        50, (np.max(raman_shift) - np.min(raman_shift)) / 3
                    )

                # Ensure initial width is reasonable
                current_width = params[f'{prefix}sigma'].value
                params[f'{prefix}sigma'].value = np.clip(
                    current_width,
                    params[f'{prefix}sigma'].min,
                    params[f'{prefix}sigma'].max
                )

            # Baseline constraints
            if f'{prefix}baseline' in params:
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

        # Try different optimization methods
        for idx, config in enumerate(optimization_configs[:max_iterations]):
            try:
                method = config['method']
                fit_kws = {k: v for k, v in config.items() if k != 'method'}

                result = model.fit(intensity, params, x=raman_shift, method=method,
                                   nan_policy='omit', **fit_kws)

                if result.success or result.errorbars:
                    # Calculate comprehensive quality score
                    score = evaluate_fit_quality(
                        result, raman_shift, intensity, expected_peaks, num_peaks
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
        if best_result is None:
            try:
                # Relax constraints significantly
                for i in range(1, num_peaks + 1):
                    prefix = f'p{i}_'
                    if f'{prefix}amplitude' in params:
                        params[f'{prefix}amplitude'].min = 0
                        params[f'{prefix}amplitude'].max = intensity_range * 10
                    if f'{prefix}sigma' in params:
                        params[f'{prefix}sigma'].min = 0.1
                        params[f'{prefix}sigma'].max = 100

                # Try one last fit with leastsq and very relaxed settings
                result = model.fit(intensity, params, x=raman_shift, method='leastsq',
                                   nan_policy='omit', max_nfev=10000)

                if result.success or len(result.params) > 0:
                    best_result = result
            except:
                pass

        # If still no result, return initial parameters
        if best_result is None:
            # Construct reasonable return values from initial params
            expected_params = num_peaks * 4 + 1
            if initial_params is None or len(initial_params) < expected_params:
                # Generate default parameters
                init_array = []
                for i in range(num_peaks):
                    pos = (np.min(raman_shift) +
                           (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1))
                    init_array.extend([intensity_range * 0.5, pos, 5.0, 0.0])
                init_array.append(intensity_min)
                return np.array(init_array), {
                    'success': False,
                    'message': 'All fitting methods failed',
                    'r_squared': 0.0
                }
            else:
                return initial_params, {
                    'success': False,
                    'message': 'All fitting methods failed',
                    'r_squared': 0.0
                }

        # Convert result back to popt format
        popt = convert_lmfit_result_to_popt(best_result, num_peaks)

        # Calculate R-squared for additional quality metric
        fit_intensity = multi_lorentzian(raman_shift, *popt)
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

        # Extract peak parameters
        for i in range(num_peaks):
            fit_info['peaks'].append({
                'amplitude': best_result.params[f'p{i + 1}_amplitude'].value,
                'position': best_result.params[f'p{i + 1}_center'].value,
                'width': best_result.params[f'p{i + 1}_sigma'].value,
                'fwhm': 2 * best_result.params[f'p{i + 1}_sigma'].value
            })

        return popt, fit_info

    except Exception as e:
        # Generate reasonable fallback parameters
        expected_params = num_peaks * 4 + 1 if num_peaks else 5
        intensity_range = np.max(intensity) - np.min(intensity) if len(intensity) > 0 else 1
        intensity_min = np.min(intensity) if len(intensity) > 0 else 0

        fallback_params = []
        for i in range(num_peaks if num_peaks else 1):
            pos = (np.min(raman_shift) +
                   (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) /
                   ((num_peaks if num_peaks else 1) + 1))
            fallback_params.extend([intensity_range * 0.3, pos, 5.0, 0.0])
        fallback_params.append(intensity_min)

        return np.array(fallback_params), {
            'success': False,
            'message': str(e),
            'r_squared': 0.0
        }


# -------------------- scipy curve_fit Based Fitting --------------------

def fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks,
                    use_rigid_constraints=False, rigid_constraints=None):
    """Fit multiple Lorentzian peaks to a spectrum with advanced robust parameter handling
    and multi-strategy optimization."""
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

    # Improved initial parameter estimation
    if initial_params is None or len(initial_params) < expected_params or detected_peaks:
        # Prefer detected peaks if we found enough
        if detected_peaks and len(detected_peaks) >= num_peaks:
            # Use detected peaks for initialization
            initial_params = []
            for i in range(num_peaks):
                peak = detected_peaks[i]
                initial_params.extend([
                    peak['height'],
                    peak['position'],
                    peak.get('width', 5.0) / 2,
                    0.0
                ])
            initial_params.append(intensity_min)
        else:
            # Fallback: equally space peaks across spectrum
            padded_params = np.zeros(expected_params)
            if initial_params is not None and len(initial_params) > 0:
                padded_params[:len(initial_params)] = initial_params

            for i in range(max(0, (len(initial_params) if initial_params is not None else 0) // 4),
                           num_peaks):
                # Use intelligent peak spacing
                pos = (np.min(raman_shift) +
                       (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1))

                # Find local intensity at this position
                pos_idx = np.argmin(np.abs(raman_shift - pos))
                local_intensity = intensity[max(0, pos_idx - 5):min(len(intensity), pos_idx + 5)]
                amp = (np.max(local_intensity) - intensity_min
                       if len(local_intensity) > 0 else intensity_range * 0.5)

                width = (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks * 10)
                width = np.clip(width, 0.5, 20.0)

                idx = i * 4
                if idx + 3 < expected_params:
                    padded_params[idx] = amp
                    padded_params[idx + 1] = pos
                    padded_params[idx + 2] = width
                    padded_params[idx + 3] = 0.0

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

    # Use passed arguments directly; no session state fallback
    if rigid_constraints is None:
        use_rigid = False
        rigid_cons = {}
    else:
        use_rigid = use_rigid_constraints
        rigid_cons = rigid_constraints

    for i in range(num_peaks):
        # Check if rigid constraints apply for this peak
        peak_idx = i  # 0-indexed

        # Amplitude
        if use_rigid and peak_idx in rigid_cons and 'amplitude' in rigid_cons[peak_idx]:
            amp_min, amp_max = rigid_cons[peak_idx]['amplitude']
            bounds_low.append(amp_min)
            bounds_high.append(amp_max)
        else:
            # Amplitude: must be positive, but allow very wide range
            bounds_low.append(0)  # Amplitude is physically positive
            bounds_high.append(max(intensity_range * 20, intensity_max * 5))  # Very permissive upper bound

        # Position
        if use_rigid and peak_idx in rigid_cons and 'position' in rigid_cons[peak_idx]:
            pos_min, pos_max = rigid_cons[peak_idx]['position']
            bounds_low.append(pos_min)
            bounds_high.append(pos_max)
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

        # Width
        if use_rigid and peak_idx in rigid_cons and 'width' in rigid_cons[peak_idx]:
            width_min, width_max = rigid_cons[peak_idx]['width']
            bounds_low.append(width_min / 2.0)
            bounds_high.append(width_max / 2.0)
        else:
            # Width: reasonable range based on typical Raman peaks
            if has_good_peaks and i < len(detected_peaks_for_spectrum):
                # Constrain width around detected width
                detected_width = detected_peaks_for_spectrum[i].get('width', 10.0) / 2
                bounds_low.append(max(0.1, detected_width * 0.2))  # 20% of detected width
                bounds_high.append(min(100, detected_width * 5))    # 5x detected width
            else:
                # Wide range
                bounds_low.append(0.05)
                bounds_high.append(min(200, (np.max(raman_shift) - np.min(raman_shift))))

        # Individual baseline: allow negative (for baseline-corrected data)
        # Use a more generous negative bound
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
                    # Ensure perturbed params stay reasonable
                    p0 = np.clip(p0, 0, None)

                # Prepare bounds (with optional relaxation for wider exploration)
                current_bounds_low = bounds_low.copy()
                current_bounds_high = bounds_high.copy()
                if relax_bounds_factor > 1.0:
                    # Expand bounds for more exploration
                    for i in range(len(current_bounds_low)):
                        if current_bounds_low[i] < 0:
                            current_bounds_low[i] *= relax_bounds_factor
                        else:
                            current_bounds_low[i] /= relax_bounds_factor
                        current_bounds_high[i] *= relax_bounds_factor

                # Perform curve fitting
                popt, pcov = curve_fit(
                    multi_lorentzian,
                    raman_shift,
                    intensity,
                    p0=p0,
                    bounds=(current_bounds_low, current_bounds_high),
                    method=method,
                    **strategy_copy
                )

                # Calculate fit quality for this attempt
                fit_intensity = multi_lorentzian(raman_shift, *popt)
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

    # If all strategies failed to produce ANY result, use detected peaks or initial parameters
    # But mark with low R^2 so user knows it's not a good fit
    if best_popt is None:
        # Try to use detected peaks from THIS spectrum first (better than generic initial params)
        if detected_peaks_for_spectrum and len(detected_peaks_for_spectrum) >= num_peaks:
            # Build parameters from detected peaks
            fallback_params = []
            peaks = []
            for i in range(num_peaks):
                peak = detected_peaks_for_spectrum[i]
                amp = peak['height']
                pos = peak['position']
                width = peak.get('width', 5.0) / 2

                fallback_params.extend([amp, pos, width, 0.0])
                peaks.append({
                    'amplitude': amp,
                    'position': pos,
                    'width': width,
                    'fwhm': 2 * abs(width)
                })
            fallback_params.append(intensity_min)

            # Calculate actual R^2 for the fallback parameters
            try:
                fallback_fit = multi_lorentzian(raman_shift, *fallback_params)
                ss_tot_fb = np.sum((intensity - np.mean(intensity)) ** 2)
                ss_res_fb = np.sum((intensity - fallback_fit) ** 2)
                fallback_r_squared = 1 - (ss_res_fb / ss_tot_fb) if ss_tot_fb > 0 else 0
            except Exception:
                fallback_r_squared = 0.0

            return np.array(fallback_params), {
                'success': False,
                'error': 'Using detected peaks (optimization failed)',
                'r_squared': fallback_r_squared,
                'peaks': peaks,
                'baseline': intensity_min,
                'residual': float('inf')
            }
        elif initial_params is not None and len(initial_params) >= expected_params:
            # Fall back to initial params as last resort
            peaks = []
            for i in range(num_peaks):
                peaks.append({
                    'amplitude': initial_params[i * 4] if i * 4 < len(initial_params) else 0,
                    'position': initial_params[i * 4 + 1] if i * 4 + 1 < len(initial_params) else 0,
                    'width': initial_params[i * 4 + 2] if i * 4 + 2 < len(initial_params) else 1,
                    'fwhm': (2 * abs(initial_params[i * 4 + 2])
                             if i * 4 + 2 < len(initial_params) else 2)
                })

            # Calculate actual R^2 for the initial parameters
            try:
                init_fit = multi_lorentzian(raman_shift, *initial_params)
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
                'residual': float('inf')
            }
        else:
            # Truly nothing to work with
            return initial_params, {
                'success': False,
                'error': 'All optimization strategies failed',
                'r_squared': 0.0,
                'peaks': [],
                'baseline': initial_params[-1] if initial_params is not None and len(initial_params) > 0 else 0
            }

    # Extract peak information from best fit
    peaks = []
    for i in range(num_peaks):
        amplitude = best_popt[i * 4]
        position = best_popt[i * 4 + 1]
        width = best_popt[i * 4 + 2]
        fwhm = 2 * abs(width)

        peaks.append({
            'amplitude': amplitude,
            'position': position,
            'width': width,
            'fwhm': fwhm
        })

    baseline = best_popt[-1]

    return best_popt, {
        'success': True,
        'peaks': peaks,
        'baseline': baseline,
        'r_squared': best_r_squared,
        'residual': best_residual
    }


# -------------------- Method Comparison --------------------

def compare_fitting_methods(raman_shift, intensity, initial_params, num_peaks):
    """Compare curve_fit and lmfit performance for the same spectrum."""

    start_time_curve_fit = time.time()
    curve_fit_popt, curve_fit_info = fit_multi_peaks(
        raman_shift, intensity, initial_params, num_peaks
    )
    curve_fit_time = time.time() - start_time_curve_fit

    start_time_lmfit = time.time()
    lmfit_popt, lmfit_info = robust_multi_peak_fit_lmfit(
        raman_shift, intensity, initial_params, num_peaks, max_iterations=5
    )
    lmfit_time = time.time() - start_time_lmfit

    # Calculate fit quality metrics for curve_fit result
    y_curve_fit = multi_lorentzian(raman_shift, *curve_fit_popt)
    residuals_curve_fit = intensity - y_curve_fit
    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
    ss_residual_curve_fit = np.sum(residuals_curve_fit ** 2)
    r_squared_curve_fit = 1 - (ss_residual_curve_fit / ss_total)
    rmse_curve_fit = np.sqrt(np.mean(residuals_curve_fit ** 2))

    # Calculate metrics for lmfit result
    y_lmfit = multi_lorentzian(raman_shift, *lmfit_popt)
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
