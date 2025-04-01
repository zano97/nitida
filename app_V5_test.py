import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths, savgol_filter
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import tempfile
from typing import Tuple, Dict, List, Any, Optional, Union
import json
import os
import requests
import re
import time
from io import BytesIO, StringIO
import base64
import urllib.parse
import multiprocessing as mp
from functools import partial
import threading
import gc

# Inline Cython implementation - all Cython code must be inside this triple-quoted string
CYTHON_CODE = """# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# distutils: language=c++

import numpy as np
cimport numpy as np
from libc.math cimport isnan
from cython.parallel import prange

ctypedef np.float64_t DTYPE_t

def cy_multi_lorentzian(np.ndarray[DTYPE_t, ndim=1] x, np.ndarray[DTYPE_t, ndim=1] params):
    '''Multiple Lorentzian peaks for deconvolution implemented in Cython for speed.
    
    Parameters:
        x: The x-values (Raman shift)
        params: Parameters in groups of 4 (amplitude, position, width, baseline)
                for each peak, plus a global baseline at the end
    
    Returns:
        Combined intensity from all peaks
    '''
    cdef int num_peaks = (len(params) - 1) // 4
    cdef DTYPE_t baseline = params[len(params)-1]
    cdef np.ndarray[DTYPE_t, ndim=1] result = np.zeros(x.shape[0], dtype=np.float64)
    
    cdef int i, j
    cdef DTYPE_t a, b, c, d, x_val, denom
    
    # Initialize result with baseline
    for i in range(x.shape[0]):
        result[i] = baseline
    
    # Add contribution from each peak
    for j in range(num_peaks):
        a = params[j*4]     # amplitude
        b = params[j*4+1]   # position
        c = params[j*4+2]   # width
        d = params[j*4+3]   # individual baseline
        
        for i in range(x.shape[0]):
            x_val = x[i]
            denom = 1.0 + ((x_val - b) / c) ** 2
            if denom > 0:  # Avoid division by zero
                result[i] += a / denom + d
    
    return result

def cy_remove_cosmic_rays(np.ndarray[DTYPE_t, ndim=1] raman_shift, 
                          np.ndarray[DTYPE_t, ndim=1] intensity, 
                          DTYPE_t threshold=5.0):
    '''Remove cosmic rays from Raman spectrum using Cython for speed.'''
    cdef int i, j
    cdef int n = intensity.shape[0]
    cdef DTYPE_t median = np.median(intensity)
    cdef np.ndarray[DTYPE_t, ndim=1] diff = np.abs(intensity - median)
    cdef DTYPE_t mad = np.median(diff)
    
    # Avoid division by zero
    if mad == 0:
        mad = 1.0
    
    cdef np.ndarray[DTYPE_t, ndim=1] modified_z_score = 0.6745 * diff / mad
    cdef np.ndarray[np.uint8_t, ndim=1] mask = modified_z_score < threshold
    
    # Count valid points
    cdef int valid_count = 0
    for i in range(n):
        if mask[i]:
            valid_count += 1
    
    # Create output arrays
    cdef np.ndarray[DTYPE_t, ndim=1] filtered_raman_shift = np.zeros(valid_count, dtype=np.float64)
    cdef np.ndarray[DTYPE_t, ndim=1] filtered_intensity = np.zeros(valid_count, dtype=np.float64)
    
    # Fill output arrays
    j = 0
    for i in range(n):
        if mask[i]:
            filtered_raman_shift[j] = raman_shift[i]
            filtered_intensity[j] = intensity[i]
            j += 1
    
    return filtered_raman_shift, filtered_intensity

def cy_enhanced_peak_detection(np.ndarray[DTYPE_t, ndim=1] raman_shift,
                               np.ndarray[DTYPE_t, ndim=1] intensity,
                               np.ndarray[DTYPE_t, ndim=1] background=None,
                               DTYPE_t prominence_factor=0.05,
                               int min_width=3,
                               int max_width=-1,
                               DTYPE_t min_distance_factor=0.01,
                               DTYPE_t snr_threshold=2.0):
    '''Enhanced peak detection optimized with Cython.'''
    # This function will call back to Python for scipy.signal.find_peaks
    # but will do the pre/post processing in Cython for speed
    
    cdef int i, j
    cdef int n = intensity.shape[0]
    cdef np.ndarray[DTYPE_t, ndim=1] processed_intensity
    cdef DTYPE_t min_val, max_val, intensity_range
    cdef DTYPE_t x_range, min_distance_cm, points_per_cm
    cdef int min_distance
    cdef np.ndarray[DTYPE_t, ndim=1] norm_intensity
    cdef np.ndarray[DTYPE_t, ndim=1] diff_array
    cdef DTYPE_t noise_level, min_prominence
    
    # Declare variables needed for peak processing 
    cdef int idx, local_start, local_end
    cdef DTYPE_t pos, height, prominence, local_baseline, local_noise, snr, width_idx, width_cm
    cdef np.ndarray[DTYPE_t, ndim=1] local_region
    cdef np.ndarray[DTYPE_t, ndim=1] noise_diff
    
    # Subtract background if provided
    if background is not None:
        processed_intensity = np.zeros(n, dtype=np.float64)
        for i in range(n):
            processed_intensity[i] = intensity[i] - background[i]
    else:
        processed_intensity = intensity.copy()
    
    # Scale to 0-1 for consistent prominence calculation
    min_val = np.min(processed_intensity)
    max_val = np.max(processed_intensity)
    intensity_range = max_val - min_val
    
    # Check for flat spectrum
    if intensity_range == 0:
        return []
    
    norm_intensity = np.zeros(n, dtype=np.float64)
    for i in range(n):
        norm_intensity[i] = (processed_intensity[i] - min_val) / intensity_range
    
    # Calculate min_distance in data points
    x_range = np.max(raman_shift) - np.min(raman_shift)
    min_distance_cm = x_range * min_distance_factor
    points_per_cm = n / x_range
    min_distance = int(np.ceil(min_distance_cm * points_per_cm))
    
    # Set max_width if not provided
    if max_width <= 0:
        max_width = n // 5  # 20% of spectrum
    
    # Set minimum prominence based on noise level and factor
    diff_array = np.diff(norm_intensity)
    noise_level = np.std(diff_array)
    min_prominence = max(prominence_factor, noise_level * snr_threshold)
    
    # Pass back to Python for peak finding (this is the bottleneck we can't avoid)
    from scipy.signal import find_peaks
    
    # Use Python's find_peaks function
    peak_indices, properties = find_peaks(norm_intensity, 
                                         prominence=min_prominence,
                                         width=(min_width, max_width),
                                         distance=min_distance)
    
    # Process peaks in Cython
    peaks = []
    for i in range(len(peak_indices)):
        idx = peak_indices[i]
        pos = raman_shift[idx]
        height = intensity[idx]
        
        # Get the prominence in the original units
        prominence = properties['prominences'][i] * intensity_range
        
        # Calculate signal-to-noise using local region
        local_start = max(0, idx - 10)
        local_end = min(len(norm_intensity), idx + 10)
        
        # Use pre-declared arrays for the local region
        local_region = norm_intensity[local_start:local_end]
        local_baseline = np.percentile(local_region, 25)  # 25th percentile as baseline
        
        # Use pre-declared array for noise calculation
        noise_diff = np.zeros(local_end - local_start, dtype=np.float64)
        for j in range(local_end - local_start):
            noise_diff[j] = local_region[j] - local_baseline
            
        local_noise = np.std(noise_diff)
        snr = 0.0
        
        if local_noise > 0:
            snr = (norm_intensity[idx] - local_baseline) / local_noise
        
        # Estimate width in cm-1 using Python's peak_widths function
        from scipy.signal import peak_widths
        width_idx = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
        width_cm = width_idx / points_per_cm
        
        # Ensure reasonable width
        if width_cm < 1.0:  # Typically Raman peaks are at least 1 cm-1 wide
            width_cm = 5.0  # Default to reasonable value
            
        # Add peak to results
        peaks.append({
            'position': float(pos),
            'height': float(height),
            'width': float(width_cm),
            'prominence': float(prominence),
            'snr': float(snr)
        })
    
    # Sort by prominence (most significant first)
    peaks.sort(key=lambda p: p['prominence'], reverse=True)
    
    return peaks

def cy_process_spectrum(np.ndarray[DTYPE_t, ndim=1] raman_shift,
                        np.ndarray[DTYPE_t, ndim=1] intensity,
                        np.ndarray[DTYPE_t, ndim=1] peak_params,
                        int num_peaks):
    '''Process a single spectrum optimized with Cython.'''
    # Declare variables at the beginning 
    cdef np.ndarray[DTYPE_t, ndim=1] clean_shift, clean_intensity
    cdef int expected_params, i
    cdef np.ndarray[DTYPE_t, ndim=1] current_params
    cdef list bounds_low, bounds_high
    cdef DTYPE_t min_shift, max_shift, intensity_range
    cdef np.ndarray[DTYPE_t, ndim=1] yfit
    cdef np.ndarray[DTYPE_t, ndim=1] residuals
    cdef DTYPE_t ss_total, ss_residual, r_squared, rmse
    cdef bint fit_success
    cdef DTYPE_t amplitude, position, width, fwhm, baseline
    
    # Remove cosmic rays first
    clean_shift, clean_intensity = cy_remove_cosmic_rays(raman_shift, intensity)
    
    # Call back to Python for the fitting function since curve_fit is in Python
    from scipy.optimize import curve_fit
    import numpy as np
    
    # Calculate expected parameters (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1
    
    # Ensure we have the right number of parameters
    if len(peak_params) < expected_params:
        # Pad the parameters with reasonable defaults
        current_params = np.zeros(expected_params, dtype=np.float64)
        for i in range(min(len(peak_params), expected_params)):
            current_params[i] = peak_params[i]
    else:
        current_params = peak_params.copy()
    
    # Set bounds to prevent negative amplitudes and unreasonable widths
    bounds_low = []
    bounds_high = []
    
    # Get spectrum range for reasonable bounds
    min_shift = np.min(clean_shift)
    max_shift = np.max(clean_shift)
    intensity_range = np.max(clean_intensity) - np.min(clean_intensity)
    
    for i in range(num_peaks):
        # Amplitude: non-negative up to twice the max intensity range
        bounds_low.append(0)
        bounds_high.append(intensity_range * 2)
        
        # Position: within spectrum range with a small buffer
        bounds_low.append(min_shift - 5)  # Allow slightly beyond range for edge peaks
        bounds_high.append(max_shift + 5)  # Allow slightly beyond range for edge peaks
        
        # Width: between 0.1 and 100 cm-1 (typical Raman peak width range)
        bounds_low.append(0.1)
        bounds_high.append(100)
        
        # Individual baseline: can be 0 to half the intensity range
        bounds_low.append(0)
        bounds_high.append(intensity_range * 0.5)
    
    # Global baseline: from zero to min intensity + 20% of range
    bounds_low.append(0)
    bounds_high.append(np.min(clean_intensity) + intensity_range * 0.2)
    
    # Define wrapper function for curve_fit that accepts our cy_multi_lorentzian
    def multi_lorentzian_wrapper(x, *params):
        return cy_multi_lorentzian(x, np.array(params))
    
    # Perform the fit
    try:
        popt, pcov = curve_fit(
            multi_lorentzian_wrapper, 
            clean_shift, 
            clean_intensity, 
            p0=current_params,
            bounds=(bounds_low, bounds_high),
            maxfev=50000,
            ftol=1e-7,
            xtol=1e-7,
            method='trf'
        )
        
        # Calculate fit quality
        yfit = cy_multi_lorentzian(clean_shift, popt)
        residuals = clean_intensity - yfit
        ss_total = np.sum((clean_intensity - np.mean(clean_intensity)) ** 2)
        ss_residual = np.sum(residuals ** 2)
        r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        fit_success = True
        
    except Exception:
        # If fitting fails, return reasonable defaults
        popt = current_params
        r_squared = 0
        rmse = np.std(clean_intensity)
        fit_success = False
    
    # Extract peak information
    peaks = []
    for i in range(num_peaks):
        amplitude = popt[i*4]
        position = popt[i*4+1]
        width = popt[i*4+2]
        fwhm = 2 * abs(width)
        
        peaks.append({
            'amplitude': float(amplitude),
            'position': float(position),
            'width': float(width),
            'fwhm': float(fwhm)
        })
    
    baseline = float(popt[-1])
    
    # Return fit information
    stats = {
        'r_squared': float(r_squared),
        'rmse': float(rmse),
        'success': fit_success
    }
    
    return popt, {'peaks': peaks, 'baseline': baseline, 'stats': stats}

def cy_process_point_batch(list points_batch, 
                          np.ndarray[DTYPE_t, ndim=1] peak_params, 
                          int num_peaks):
    '''Process a batch of points optimized with Cython.'''
    cdef list results = []
    cdef int j, idx
    cdef float x, y
    cdef np.ndarray[DTYPE_t, ndim=1] raman_shift, intensity, popt
    cdef dict fit_info, peak_info, result_dict, peak_data
    cdef float amplitude, position, width, fwhm, j_amp, k_amp
    cdef object group, point_data
    cdef str ratio_key
    
    for point in points_batch:
        try:
            x, y, group = point
            
            # Get spectrum at this point
            point_data = group.sort_values('Raman_shift')
            raman_shift = np.array(point_data['Raman_shift'].values, dtype=np.float64)
            intensity = np.array(point_data['Intensity'].values, dtype=np.float64)
            
            # Process spectrum with optimized functions
            popt, fit_info = cy_process_spectrum(raman_shift, intensity, peak_params, num_peaks)
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                if 'peaks' in fit_info and j < len(fit_info['peaks']):
                    peak_data = fit_info['peaks'][j]
                    peak_info[f'peak{j+1}_pos'] = peak_data['position']
                    peak_info[f'peak{j+1}_amp'] = peak_data['amplitude']
                    peak_info[f'peak{j+1}_fwhm'] = peak_data['fwhm']
                else:
                    # Use values from popt if peaks info not available
                    idx = j * 4
                    if idx + 2 < len(popt):
                        amplitude = popt[idx]
                        position = popt[idx + 1]
                        width = popt[idx + 2]
                        fwhm = 2 * abs(width)
                        
                        peak_info[f'peak{j+1}_pos'] = float(position)
                        peak_info[f'peak{j+1}_amp'] = float(amplitude)
                        peak_info[f'peak{j+1}_fwhm'] = float(fwhm)
                    else:
                        peak_info[f'peak{j+1}_pos'] = np.nan
                        peak_info[f'peak{j+1}_amp'] = np.nan
                        peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            # Add position information
            result_dict = {'x': x, 'y': y}
            for key, value in peak_info.items():
                result_dict[key] = value
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_amp = peak_info.get(f'peak{j+1}_amp', np.nan)
                        k_amp = peak_info.get(f'peak{k+1}_amp', np.nan)
                        
                        if not np.isnan(j_amp) and not np.isnan(k_amp) and k_amp != 0:
                            ratio_key = f'ratio_p{j+1}_p{k+1}'
                            result_dict[ratio_key] = float(j_amp / k_amp)  # amplitude ratio
                        else:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
            
            # Add fit quality metrics
            if 'stats' in fit_info:
                result_dict['fit_r2'] = fit_info['stats']['r_squared']
                result_dict['fit_rmse'] = fit_info['stats']['rmse']
            else:
                result_dict['fit_r2'] = np.nan
                result_dict['fit_rmse'] = np.nan
            
            results.append(result_dict)
                
        except Exception:
            # Add NaN values for failed fits
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = np.nan
                peak_info[f'peak{j+1}_amp'] = np.nan
                peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            result_dict = {'x': x, 'y': y}
            for key, value in peak_info.items():
                result_dict[key] = value
                
            result_dict['fit_r2'] = np.nan
            result_dict['fit_rmse'] = np.nan
            
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
                        
            results.append(result_dict)
    
    return results"""



# Try to compile and use embedded Cython code
# try:
import pyximport
import sys
from importlib import util
import tempfile

    # Function to dynamically load Cython code as a module
    # Replace the current Cython loading function with this improved version

# Try the test with proper indentation - the compiler directive should not be indented

def load_cython_code(code, module_name):
    """Dynamically load Cython code as a module with improved error handling."""
    with tempfile.NamedTemporaryFile(suffix='.pyx', delete=False) as f:
        f.write(code.encode('utf-8'))
        temp_path = f.name
    
    try:
        # Initialize pyximport with more robust settings
        pyximport.install(
            language_level=3,
            setup_args={'include_dirs': [np.get_include()]},  # Include NumPy headers
            reload_support=True
        )
        
        # First verify the file exists
        if not os.path.exists(temp_path):
            print(f"Error: Temporary Cython file not found at {temp_path}")
            return None
        
        # Try to import using a simpler method
        sys.path.insert(0, os.path.dirname(temp_path))
        module_base_name = os.path.splitext(os.path.basename(temp_path))[0]
        
        try:
            # Use importlib directly without spec - simpler approach
            module = importlib.import_module(module_base_name)
            sys.path.pop(0)  # Restore path
            
            # Remove temporary file after successful import
            try:
                os.unlink(temp_path)
            except Exception as unlink_err:
                print(f"Warning: Could not remove temp file: {unlink_err}")
                
            return module
            
        except Exception as import_err:
            print(f"Simple import failed: {import_err}")
            sys.path.pop(0)  # Restore path even on failure
            
            # Try the spec-based approach but with more checks
            try:
                spec = util.spec_from_file_location(module_name, temp_path)
                if spec is None:
                    print(f"Error: Failed to create module spec for {temp_path}")
                    return None
                    
                if spec.loader is None:
                    print(f"Error: Module spec has no loader for {temp_path}")
                    return None
                    
                module = util.module_from_spec(spec)
                sys.modules[module_name] = module
                
                try:
                    spec.loader.exec_module(module)
                except Exception as exec_err:
                    print(f"Error executing module: {exec_err}")
                    if module_name in sys.modules:
                        del sys.modules[module_name]
                    return None
                
                # Remove temporary file
                try:
                    os.unlink(temp_path)
                except Exception as unlink_err:
                    print(f"Warning: Could not remove temp file: {unlink_err}")
                    
                return module
                
            except Exception as spec_err:
                print(f"Spec-based import failed: {spec_err}")
                return None
    
    except Exception as e:
        print(f"Error during Cython module loading: {e}")
        import traceback
        traceback.print_exc()
        
        # Clean up
        try:
            os.unlink(temp_path)
        except Exception:
            pass
            
        return None

# Replace the try/except block that attempts to compile Cython code with this more robust version
try:
    import pyximport
    import numpy as np
    import importlib
    
    # First, test if Cython compilation works in this environment
    # Note the correct indentation - no indentation for the compiler directive
    test_cython_code = """# cython: language_level=3

def test_function():
    '''This is a test function.'''
    return 42
"""
    
    print("Testing if Cython compilation is supported in this environment...")
    test_module = load_cython_code(test_cython_code, "test_cython_module")
    
    if test_module and hasattr(test_module, 'test_function'):
        print("Cython test successful, proceeding with main module compilation")
        
        # Now try to compile the actual Cython code
        # Make sure the CYTHON_CODE also has proper indentation for compiler directives
        # The compiler directives in CYTHON_CODE should be at column 0 (no indentation)
        cython_module = load_cython_code(CYTHON_CODE, "embedded_cython")
        
        if cython_module:
            # Extract functions from the module
            function_names = [
                'cy_multi_lorentzian', 
                'cy_remove_cosmic_rays',
                'cy_enhanced_peak_detection', 
                'cy_process_spectrum',
                'cy_process_point_batch'
            ]
            
            # Check if all required functions exist in the module
            all_functions_available = True
            for func_name in function_names:
                if not hasattr(cython_module, func_name):
                    print(f"Error: Required function {func_name} not found in compiled module")
                    all_functions_available = False
                    break
            
            if all_functions_available:
                # Extract functions
                cy_multi_lorentzian = cython_module.cy_multi_lorentzian
                cy_remove_cosmic_rays = cython_module.cy_remove_cosmic_rays
                cy_enhanced_peak_detection = cython_module.cy_enhanced_peak_detection
                cy_process_spectrum = cython_module.cy_process_spectrum
                cy_process_point_batch = cython_module.cy_process_point_batch
                
                CYTHON_AVAILABLE = True
                CYTHON_MAP_AVAILABLE = True
                print("Embedded Cython optimization is available and will be used for faster processing.")
            else:
                CYTHON_AVAILABLE = False
                CYTHON_MAP_AVAILABLE = False
                print("Compiled Cython module doesn't contain all required functions")
        else:
            CYTHON_AVAILABLE = False
            CYTHON_MAP_AVAILABLE = False
            print("Failed to compile embedded Cython code. Using standard Python functions.")
    else:
        CYTHON_AVAILABLE = False
        CYTHON_MAP_AVAILABLE = False
        print("Cython compilation test failed. This environment may not support Cython compilation.")

except Exception as e:
    CYTHON_AVAILABLE = False
    CYTHON_MAP_AVAILABLE = False
    print(f"Error setting up Cython optimization: {e}. Using standard Python functions.")



# Import libraries needed for the LLM functionality - we'll handle missing imports gracefully
try:
    from scholarly import scholarly
    from PyPDF2 import PdfReader
    from bs4 import BeautifulSoup
    from anthropic import Anthropic
    LLM_IMPORTS_AVAILABLE = True
except ImportError:
    LLM_IMPORTS_AVAILABLE = False

# Set page configuration for wide layout
st.set_page_config(page_title="Enhanced Raman Spectra Analysis", layout="wide")

# -------------------- Utility Functions --------------------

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
    # Use Cython version if available for better performance
    if CYTHON_AVAILABLE:
        return cy_multi_lorentzian(x, np.array(params, dtype=np.float64))
    
    # Fallback to standard Python implementation    
    num_peaks = (len(params) - 1) // 4
    baseline = params[-1]
    result = np.zeros_like(x) + baseline
    
    for i in range(num_peaks):
        a = params[i*4]     # amplitude
        b = params[i*4+1]   # position
        c = params[i*4+2]   # width
        d = params[i*4+3]   # individual baseline (can be 0)
        result += a / (1 + ((x - b) / c) ** 2) + d
    
    return result

def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray, threshold: float = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from Raman spectrum."""
    if CYTHON_MAP_AVAILABLE:
        return cy_remove_cosmic_rays(raman_shift, intensity, threshold)
    
    # Fall back to Python implementation
    median = np.median(intensity)
    diff = np.abs(intensity - median)
    mad = np.median(diff) if np.median(diff) != 0 else 1.0
    modified_z_score = 0.6745 * diff / mad
    mask = modified_z_score < threshold
    return raman_shift[mask], intensity[mask]

def detect_peaks(raman_shift: np.ndarray, intensity: np.ndarray, 
                prominence: float = 0.1, width: int = 3) -> List[Dict[str, float]]:
    """Detect peaks in a Raman spectrum.
    
    Args:
        raman_shift: Raman shift values
        intensity: Intensity values
        prominence: Minimum peak prominence (0-1 scale)
        width: Minimum peak width in data points
        
    Returns:
        List of peaks with position, height, and width
    """
    # Normalize intensity to 0-1 scale for prominence calculation
    intensity_range = np.max(intensity) - np.min(intensity)
    if intensity_range == 0:
        return []
    
    norm_intensity = (intensity - np.min(intensity)) / intensity_range
    
    # Find peaks
    peak_indices, properties = find_peaks(norm_intensity, prominence=prominence, width=width)
    
    # Get peak information
    peaks = []
    for i, idx in enumerate(peak_indices):
        pos = raman_shift[idx]
        height = intensity[idx]
        
        # Estimate width (in cm-1)
        width_val = 5.0  # Default width
        try:
            # Get width in indices
            width_indices = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
            # Convert to cm-1 (approximate)
            points_per_cm = len(raman_shift) / (raman_shift[-1] - raman_shift[0])
            width_val = width_indices / points_per_cm
        except:
            pass
        
        peaks.append({
            'position': pos,
            'height': height,
            'width': width_val
        })
    
    return peaks

def enhanced_peak_detection(raman_shift: np.ndarray, intensity: np.ndarray, background=None, prominence_factor=0.05, 
                          min_width=3, max_width=None, min_distance_factor=0.01,
                          snr_threshold=2.0):
    """
    Enhanced peak detection for Raman spectra with more controls.
    
    Parameters:
        raman_shift: x-values
        intensity: y-values
        background: pre-computed background (optional)
        prominence_factor: minimum prominence as fraction of max intensity
        min_width: minimum peak width in data points
        max_width: maximum peak width in data points (optional)
        min_distance_factor: minimum distance between peaks as fraction of x-range
        snr_threshold: minimum signal-to-noise ratio for peaks
        
    Returns:
        peaks: List of detected peaks with properties
    """
    if CYTHON_MAP_AVAILABLE:
        return cy_enhanced_peak_detection(
            raman_shift, intensity, background, prominence_factor, 
            min_width, -1 if max_width is None else max_width, 
            min_distance_factor, snr_threshold
        )
    
    # Fall back to Python implementation
    # Subtract background if provided
    if background is not None:
        processed_intensity = intensity - background
    else:
        processed_intensity = intensity
    
    # Scale to 0-1 for consistent prominence calculation
    intensity_range = np.max(processed_intensity) - np.min(processed_intensity)
    if intensity_range == 0:
        return []
    
    norm_intensity = (processed_intensity - np.min(processed_intensity)) / intensity_range
    
    # Calculate min_distance in data points
    x_range = np.max(raman_shift) - np.min(raman_shift)
    min_distance_cm = x_range * min_distance_factor
    points_per_cm = len(raman_shift) / x_range
    min_distance = int(np.ceil(min_distance_cm * points_per_cm))
    
    # Set max_width if not provided
    if max_width is None:
        max_width = len(raman_shift) // 5  # 20% of spectrum
    
    # Set minimum prominence based on noise level and factor
    noise_level = np.std(np.diff(norm_intensity))
    min_prominence = max(prominence_factor, noise_level * snr_threshold)
    
    # Find peaks with enhanced parameters
    peak_indices, properties = find_peaks(norm_intensity, 
                                        prominence=min_prominence,
                                        width=(min_width, max_width),
                                        distance=min_distance)
    
    # Get peak information
    peaks = []
    for i, idx in enumerate(peak_indices):
        pos = raman_shift[idx]
        height = intensity[idx]
        
        # Get the prominence in the original units
        prominence = properties['prominences'][i] * intensity_range
        
        # Calculate signal-to-noise using local region
        local_start = max(0, idx - 10)
        local_end = min(len(norm_intensity), idx + 10)
        local_region = norm_intensity[local_start:local_end]
        local_baseline = np.percentile(local_region, 25)  # 25th percentile as baseline
        local_noise = np.std(local_region - local_baseline)
        snr = (norm_intensity[idx] - local_baseline) / local_noise if local_noise > 0 else 0
        
        # Estimate width in cm-1
        width_idx = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
        width_cm = width_idx / points_per_cm
        
        # Ensure reasonable width
        if width_cm < 1.0:  # Typically Raman peaks are at least 1 cm-1 wide
            width_cm = 5.0  # Default to reasonable value
            
        peaks.append({
            'position': pos,
            'height': height,
            'width': width_cm,
            'prominence': prominence,
            'snr': snr
        })
    
    # Sort by prominence (most significant first)
    peaks = sorted(peaks, key=lambda p: p['prominence'], reverse=True)
    
    return peaks

def match_literature_peaks(detected_peaks: List[Dict[str, float]], 
                          literature_peaks: List[Dict[str, Any]], 
                          tolerance: float = 15.0) -> List[Dict[str, Any]]:
    """Match detected peaks with literature peaks.
    
    Args:
        detected_peaks: Peaks detected in the actual spectrum
        literature_peaks: Peaks reported in literature
        tolerance: Maximum difference in position (cm-1) for a match
        
    Returns:
        List of matched peaks with literature information
    """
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

def get_spectrum_from_point(data: pd.DataFrame, x: int, y: int) -> pd.DataFrame:
    """Get spectrum data for a specific point in the map."""
    point_data = data[(data['x'] == x) & (data['y'] == y)].sort_values('Raman_shift')
    return point_data

def get_spectrum_range(data: pd.DataFrame) -> Tuple[float, float]:
    """Get the range of Raman shifts in the data."""
    min_shift = data['Raman_shift'].min()
    max_shift = data['Raman_shift'].max()
    return min_shift, max_shift

def estimate_background(raman_shift, intensity, method='polynomial', polynomial_order=2, 
                       window_size=None, percentile=10):
    """Estimate the baseline/background of a spectrum using various methods.
    
    Parameters:
        raman_shift: x-values
        intensity: y-values 
        method: 'polynomial', 'rolling_minimum', or 'arPLS'
        polynomial_order: Order of polynomial for 'polynomial' method
        window_size: Window size for 'rolling_minimum', defaults to 10% of data length
        percentile: Percentile to use for 'rolling_minimum' method
        
    Returns:
        background: Estimated background values
    """
    # Default window size is 10% of the data length
    if window_size is None:
        window_size = max(len(raman_shift) // 10, 3)
    
    # Apply light smoothing to reduce noise influence on background estimation
    window_length = min(15, len(raman_shift) // 3 * 2 + 1)  # Must be odd and <= len(data)
    if window_length % 2 == 0:
        window_length -= 1
    if window_length >= 5:  # Minimum window size for savgol
        smooth_intensity = savgol_filter(intensity, window_length, 2)
    else:
        smooth_intensity = intensity
    
    if method == 'polynomial':
        # Determine a reasonably spaced set of points for fitting
        num_points = min(20, len(raman_shift) // 2)
        indices = np.linspace(0, len(raman_shift)-1, num_points, dtype=int)
        x_points = raman_shift[indices]
        
        # Use percentile of local windows to estimate baseline points
        y_points = []
        
        for idx in indices:
            # Get local window centered on the point
            start = max(0, idx - window_size // 2)
            end = min(len(smooth_intensity), idx + window_size // 2)
            local_window = smooth_intensity[start:end]
            
            # Use percentile to estimate baseline
            y_points.append(np.percentile(local_window, percentile))
        
        # Fit polynomial to these baseline points
        poly_coeffs = np.polyfit(x_points, y_points, polynomial_order)
        background = np.polyval(poly_coeffs, raman_shift)
        
    elif method == 'rolling_minimum':
        # Use a rolling minimum with window to estimate baseline
        background = np.zeros_like(intensity)
        
        for i in range(len(raman_shift)):
            # Define the local window
            start = max(0, i - window_size // 2)
            end = min(len(smooth_intensity), i + window_size // 2)
            local_window = smooth_intensity[start:end]
            
            # Use percentile to be more robust than minimum
            background[i] = np.percentile(local_window, percentile)
            
    elif method == 'arPLS':
        # Asymmetric Reweighted Penalized Least Squares (arPLS)
        # This is more advanced and works well for Raman
        try:
            background = arPLS_baseline(intensity)
        except:
            # Fall back to polynomial if arPLS fails
            background = estimate_background(raman_shift, intensity, 
                                          method='polynomial', 
                                          polynomial_order=polynomial_order)
    else:
        # Default to polynomial if method not recognized
        background = estimate_background(raman_shift, intensity, 
                                       method='polynomial', 
                                       polynomial_order=polynomial_order)
    
    return background

def arPLS_baseline(y, lambda_=1e4, ratio=0.05, itermax=100):
    """
    Baseline correction using asymmetric reweighted penalized least squares 
    smoothing. Works well for Raman spectra.
    
    Parameters:
        y: input spectrum (1D array)
        lambda_: smoothing parameter (generally 1e4 to 1e7)
        ratio: weighting parameter
        itermax: maximum number of iterations
    
    Returns:
        background: estimated background spectrum
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    
    N = len(y)
    D = sparse.diags([1,-2,1],[0,-1,-2], shape=(N,N-2))
    D = lambda_ * D.dot(D.transpose())  # Precompute this term
    w = np.ones(N)
    W = sparse.spdiags(w, 0, N, N)
    
    for i in range(itermax):
        W.setdiag(w)  # Update weights
        Z = W + D
        z = spsolve(Z, w*y)  # Solve the equation
        
        w_new = 1 / (1 + np.exp((y-z)/(ratio*np.abs(y).max())))
        
        # Check if weights have converged
        if np.linalg.norm(w_new - w) / np.linalg.norm(w) < 1e-4:
            break
            
        w = w_new
    
    return z  # Return the fitted baseline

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

def enhanced_fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks):
    """Enhanced fitting of multiple Lorentzian peaks to a spectrum with robust parameter handling."""
    # Use Cython version if available for better performance
    if CYTHON_MAP_AVAILABLE:
        return cy_process_spectrum(
            np.array(raman_shift, dtype=np.float64),
            np.array(intensity, dtype=np.float64),
            np.array(initial_params, dtype=np.float64) if len(initial_params) > 0 else np.zeros(num_peaks * 4 + 1, dtype=np.float64),
            num_peaks
        )
    
    try:
        # Calculate expected parameters (4 per peak + 1 global baseline)
        expected_params = num_peaks * 4 + 1
        
        # Ensure we have the right number of parameters
        if len(initial_params) < expected_params:
            # Pad the parameters with reasonable defaults
            padded_params = np.zeros(expected_params)
            padded_params[:len(initial_params)] = initial_params
            
            # If we're missing parameters for entire peaks, initialize them
            for i in range((len(initial_params) // 4), num_peaks):
                # Estimate a position for this peak based on spectrum range
                pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1)
                
                # Estimate an amplitude (half of max intensity)
                amp = np.max(intensity) * 0.5
                
                # Set reasonable defaults for width and individual baseline
                width = 5.0
                ind_baseline = 0.0
                
                # Add these parameters (if there's room)
                idx = i * 4
                if idx + 3 < expected_params:
                    padded_params[idx] = amp
                    padded_params[idx + 1] = pos
                    padded_params[idx + 2] = width
                    padded_params[idx + 3] = ind_baseline
            
            # Ensure global baseline is set
            if padded_params[-1] == 0:
                padded_params[-1] = np.min(intensity)
                
            initial_params = padded_params
        
        # Set bounds to prevent negative amplitudes and unreasonable widths
        bounds_low = []
        bounds_high = []
        
        # Get spectrum range for reasonable bounds
        min_shift = np.min(raman_shift)
        max_shift = np.max(raman_shift)
        intensity_range = np.max(intensity) - np.min(intensity)
        
        for i in range(num_peaks):
            # Amplitude: non-negative up to twice the max intensity range
            bounds_low.append(0)
            bounds_high.append(intensity_range * 2)
            
            # Position: within spectrum range with a small buffer
            bounds_low.append(min_shift - 5)  # Allow slightly beyond range for edge peaks
            bounds_high.append(max_shift + 5)  # Allow slightly beyond range for edge peaks
            
            # Width: between 0.1 and 100 cm-1 (typical Raman peak width range)
            bounds_low.append(0.1)
            bounds_high.append(100)
            
            # Individual baseline: can be 0 to half the intensity range
            bounds_low.append(0)
            bounds_high.append(intensity_range * 0.5)
        
        # Global baseline: from zero to min intensity + 20% of range
        bounds_low.append(0)
        bounds_high.append(np.min(intensity) + intensity_range * 0.2)
        
        # Add some noise to initial parameters to avoid local minima
        noise_params = initial_params.copy()
        for i in range(num_peaks):
            # Add small random variations to position and width
            pos_idx = i*4 + 1
            width_idx = i*4 + 2
            noise_params[pos_idx] += np.random.uniform(-2, 2)  # +/- 2 cm-1
            noise_params[width_idx] *= np.random.uniform(0.8, 1.2)  # +/- 20%
        
        # Perform the fit with increased max iterations and better tolerances
        try:
            popt, pcov = curve_fit(
                multi_lorentzian, 
                raman_shift, 
                intensity, 
                p0=noise_params,
                bounds=(bounds_low, bounds_high),
                maxfev=50000,    # Increased from original
                ftol=1e-7,       # Tighter tolerance
                xtol=1e-7,       # Tighter tolerance
                method='trf'     # Trust Region Reflective - good for bounded problems
            )
            
            # Calculate fit quality
            yfit = multi_lorentzian(raman_shift, *popt)
            residuals = intensity - yfit
            ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
            ss_residual = np.sum(residuals ** 2)
            r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
            rmse = np.sqrt(np.mean(residuals ** 2))
            
            fit_success = True
            
        except Exception as e:
            # If the first attempt fails, try again with different initial conditions
            try:
                # Try with original parameters but more relaxed bounds
                relaxed_bounds_low = bounds_low.copy()
                relaxed_bounds_high = bounds_high.copy()
                
                # Relax amplitude bounds more
                for i in range(num_peaks):
                    amp_idx = i*4
                    relaxed_bounds_high[amp_idx] = intensity_range * 5
                
                popt, pcov = curve_fit(
                    multi_lorentzian, 
                    raman_shift, 
                    intensity, 
                    p0=initial_params,  # Use original params
                    bounds=(relaxed_bounds_low, relaxed_bounds_high),
                    maxfev=100000,      # Even more iterations
                    ftol=1e-6,          # Slightly more relaxed tolerance
                    xtol=1e-6,          # Slightly more relaxed tolerance
                    method='trf'
                )
                
                # Calculate fit quality
                yfit = multi_lorentzian(raman_shift, *popt)
                residuals = intensity - yfit
                ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
                ss_residual = np.sum(residuals ** 2)
                r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
                rmse = np.sqrt(np.mean(residuals ** 2))
                
                fit_success = True
                
            except Exception as e2:
                # Last resort: Try with minimal bounds
                try:
                    # Create very basic bounds just to prevent negative amplitudes and widths
                    minimal_bounds_low = []
                    minimal_bounds_high = []
                    
                    for i in range(num_peaks):
                        # Amplitude: just non-negative
                        minimal_bounds_low.append(0)
                        minimal_bounds_high.append(np.inf)
                        
                        # Position: anywhere reasonable
                        minimal_bounds_low.append(-np.inf)
                        minimal_bounds_high.append(np.inf)
                        
                        # Width: just positive
                        minimal_bounds_low.append(0.01)
                        minimal_bounds_high.append(np.inf)
                        
                        # Individual baseline: non-negative
                        minimal_bounds_low.append(0)
                        minimal_bounds_high.append(np.inf)
                    
                    # Global baseline: non-negative
                    minimal_bounds_low.append(0)
                    minimal_bounds_high.append(np.inf)
                    
                    popt, pcov = curve_fit(
                        multi_lorentzian, 
                        raman_shift, 
                        intensity, 
                        p0=initial_params,
                        bounds=(minimal_bounds_low, minimal_bounds_high),
                        maxfev=150000,  # Last attempt with many iterations
                        method='trf'
                    )
                    
                    # Calculate fit quality
                    yfit = multi_lorentzian(raman_shift, *popt)
                    residuals = intensity - yfit
                    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
                    ss_residual = np.sum(residuals ** 2)
                    r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
                    rmse = np.sqrt(np.mean(residuals ** 2))
                    
                    fit_success = True
                    
                except Exception as e3:
                    # All fitting attempts failed, create a fallback solution
                    st.warning(f"Peak fitting failed after multiple attempts: {str(e3)}")
                    
                    # Create a sensible fallback
                    popt = np.zeros(expected_params)
                    
                    # Initialize with simple peaks across the spectrum range
                    for i in range(num_peaks):
                        # Position evenly distributed across spectrum
                        pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1)
                        
                        # Find the nearest point in the spectrum to this position
                        idx = np.abs(raman_shift - pos).argmin()
                        local_max = intensity[idx]
                        
                        # Set a reasonable amplitude
                        amp = max(local_max - np.min(intensity), np.max(intensity) * 0.2)
                        
                        # Default width and individual baseline
                        width = 5.0
                        ind_baseline = 0.0
                        
                        idx = i * 4
                        popt[idx] = amp
                        popt[idx + 1] = pos
                        popt[idx + 2] = width
                        popt[idx + 3] = ind_baseline
                    
                    # Set global baseline
                    popt[-1] = np.min(intensity)
                    
                    # Calculate approximate fit quality
                    yfit = multi_lorentzian(raman_shift, *popt)
                    residuals = intensity - yfit
                    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
                    ss_residual = np.sum(residuals ** 2)
                    r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
                    rmse = np.sqrt(np.mean(residuals ** 2))
                    
                    fit_success = False
        
        # Extract peak information
        peaks = []
        for i in range(num_peaks):
            amplitude = popt[i*4]
            position = popt[i*4+1]
            width = popt[i*4+2]
            fwhm = 2 * abs(width)
            
            peaks.append({
                'amplitude': amplitude,
                'position': position,
                'width': width,
                'fwhm': fwhm
            })
        
        baseline = popt[-1]
        
        # Calculate more fit statistics
        stats = {
            'r_squared': r_squared,
            'rmse': rmse,
            'success': fit_success
        }
        
        return popt, {'peaks': peaks, 'baseline': baseline, 'stats': stats}
    
    except Exception as e:
        st.warning(f"General error during enhanced curve_fit: {e}")
        
        # Create a sensible fallback if the fit fails completely
        expected_params = num_peaks * 4 + 1
        fallback_popt = np.zeros(expected_params)
        
        # Initialize with simple peaks across the spectrum range
        for i in range(num_peaks):
            # Position evenly distributed across spectrum
            pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1)
            
            # Set a small amplitude
            amp = np.max(intensity) * 0.2
            
            # Default width and individual baseline
            width = 5.0
            ind_baseline = 0.0
            
            idx = i * 4
            fallback_popt[idx] = amp
            fallback_popt[idx + 1] = pos
            fallback_popt[idx + 2] = width
            fallback_popt[idx + 3] = ind_baseline
        
        # Set global baseline
        fallback_popt[-1] = np.min(intensity)
        
        # Create basic fit stats
        stats = {
            'r_squared': 0.0,
            'rmse': np.std(intensity),
            'success': False
        }
        
        return fallback_popt, {'peaks': [], 'baseline': np.min(intensity), 'stats': stats}

# -------------------- Multiprocessing Functions --------------------

def process_point_batch(points_batch, peak_params, num_peaks, literature_peaks=None):
    """Process a batch of points for multiprocessing."""
    if CYTHON_MAP_AVAILABLE:
        # Convert peak_params to ndarray if needed
        if not isinstance(peak_params, np.ndarray):
            peak_params = np.array(peak_params, dtype=np.float64)
        return cy_process_point_batch(points_batch, peak_params, num_peaks)
    
    # Fall back to Python implementation
    results = []
    
    for x, y, group in points_batch:
        try:
            # Get spectrum at this point
            point_data = group.sort_values('Raman_shift')
            raman_shift = point_data['Raman_shift'].values
            intensity = point_data['Intensity'].values
            
            # Process spectrum
            # Remove cosmic rays
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            # Call the enhanced fitting function
            popt, fit_info = enhanced_fit_multi_peaks(
                raman_shift, 
                intensity, 
                peak_params.copy(), 
                num_peaks
            )
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                if 'peaks' in fit_info and j < len(fit_info['peaks']):
                    peak_data = fit_info['peaks'][j]
                    peak_info[f'peak{j+1}_pos'] = peak_data['position']
                    peak_info[f'peak{j+1}_amp'] = peak_data['amplitude']
                    peak_info[f'peak{j+1}_fwhm'] = peak_data['fwhm']
                else:
                    # Use values from popt if peaks info not available
                    idx = j * 4
                    if idx + 2 < len(popt):
                        amplitude = popt[idx]
                        position = popt[idx + 1]
                        width = popt[idx + 2]
                        fwhm = 2 * abs(width)
                        
                        peak_info[f'peak{j+1}_pos'] = position
                        peak_info[f'peak{j+1}_amp'] = amplitude
                        peak_info[f'peak{j+1}_fwhm'] = fwhm
                    else:
                        peak_info[f'peak{j+1}_pos'] = np.nan
                        peak_info[f'peak{j+1}_amp'] = np.nan
                        peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            # Add position and ratio information
            result_dict = {'x': x, 'y': y, **peak_info}
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_amp = peak_info.get(f'peak{j+1}_amp', np.nan)
                        k_amp = peak_info.get(f'peak{k+1}_amp', np.nan)
                        
                        if not np.isnan(j_amp) and not np.isnan(k_amp) and k_amp != 0:
                            ratio_key = f'ratio_p{j+1}_p{k+1}'
                            result_dict[ratio_key] = j_amp / k_amp  # amplitude ratio
                        else:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
            
            # Add fit quality metrics
            if 'stats' in fit_info:
                result_dict['fit_r2'] = fit_info['stats'].get('r_squared', np.nan)
                result_dict['fit_rmse'] = fit_info['stats'].get('rmse', np.nan)
            else:
                result_dict['fit_r2'] = np.nan
                result_dict['fit_rmse'] = np.nan
            
            results.append(result_dict)
                
        except Exception as e:
            # Add NaN values for failed fits
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = np.nan
                peak_info[f'peak{j+1}_amp'] = np.nan
                peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            result_dict = {'x': x, 'y': y, **peak_info, 'fit_r2': np.nan, 'fit_rmse': np.nan}
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
                        
            results.append(result_dict)
    
    return results

def analyze_multi_peak_map_parallel(data, peak_params, num_peaks, _progress_callback=None, 
                                    literature_peaks=None, n_processes=None):
    """Analyze a map using multi-peak fitting with parallel processing."""
    # Get number of processes to use (default: number of CPU cores)
    if n_processes is None:
        n_processes = mp.cpu_count()
    
    # Make sure we have the right number of parameters in peak_params
    expected_params = num_peaks * 4 + 1  # 4 per peak + global baseline
    if len(peak_params) < expected_params:
        # Pad the initial parameters if needed
        peak_params = np.pad(peak_params, 
                             (0, expected_params - len(peak_params)), 
                             'constant', 
                             constant_values=(0,))
    elif len(peak_params) > expected_params:
        # Trim excess parameters
        peak_params = peak_params[:expected_params]
    
    # Convert to numpy array if needed for Cython optimization
    if CYTHON_MAP_AVAILABLE and not isinstance(peak_params, np.ndarray):
        peak_params = np.array(peak_params, dtype=np.float64)
    
    # Get all points in x,y order for processing
    all_points = []
    for (x, y), group in data.groupby(['x', 'y']):
        all_points.append((x, y, group))
    
    total_points = len(all_points)
    
    # Divide points into chunks for each process
    # Optimization: Use fewer, larger chunks for better performance
    chunk_size = max(8, total_points // (n_processes * 2))  # Aim for 2 chunks per process
    point_chunks = [all_points[i:i + chunk_size] for i in range(0, len(all_points), chunk_size)]
    
    # Create a pool of worker processes
    with mp.Pool(processes=n_processes) as pool:
        # Create a partial function with fixed parameters
        process_func = partial(process_point_batch, peak_params=peak_params, num_peaks=num_peaks, 
                              literature_peaks=literature_peaks)
        
        # Process chunks in parallel with progress reporting
        results_lists = []
        for i, result in enumerate(pool.imap_unordered(process_func, point_chunks)):
            results_lists.append(result)
            if _progress_callback:
                _progress_callback((i + 1) / len(point_chunks))
    
    # Flatten the results
    results_list = [item for sublist in results_lists for item in sublist]
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Create pivot tables for each measurement
    pivot_tables = {}
    for col in results_df.columns:
        if col not in ['x', 'y']:
            pivot_tables[col] = results_df.pivot(index='y', columns='x', values=col)
    
    return pivot_tables

def analyze_peak_map_parallel(data, peak_params, num_peaks, progress_bar=None, 
                            literature_peaks=None, n_processes=None):
    """Wrapper function for parallel map analysis that shows a progress bar."""
    def update_progress(progress):
        if progress_bar:
            progress_bar.progress(progress)
    
    with st.spinner("Processing Raman map with parallel processing..."):
        if progress_bar:
            progress_bar.progress(0)
        
        # Use parallel analysis function
        results = analyze_multi_peak_map_parallel(
            data, peak_params, num_peaks, 
            _progress_callback=update_progress,
            literature_peaks=literature_peaks,
            n_processes=n_processes
        )
        
        if progress_bar:
            progress_bar.progress(1.0)
        
        return results

def analyze_multi_peak_map_enhanced(data, peak_params, num_peaks, _progress_callback=None, 
                                   literature_peaks=None, use_spatial_continuity=True):
    """Analyze a map using multi-peak fitting with improved parameter initialization and spatial continuity."""
    results_list = []
    total_points = len(data.groupby(['x', 'y']))
    
    # Make sure we have the right number of parameters in peak_params
    expected_params = num_peaks * 4 + 1  # 4 per peak + global baseline
    if len(peak_params) < expected_params:
        # Pad the initial parameters if needed
        peak_params = np.pad(peak_params, 
                             (0, expected_params - len(peak_params)), 
                             'constant', 
                             constant_values=(0,))
    elif len(peak_params) > expected_params:
        # Trim excess parameters
        peak_params = peak_params[:expected_params]
    
    # Convert to numpy array for Cython optimization
    if CYTHON_MAP_AVAILABLE and not isinstance(peak_params, np.ndarray):
        peak_params = np.array(peak_params, dtype=np.float64)
    
    # Get all points in x,y order for sequential processing
    all_points = []
    for (x, y), group in data.groupby(['x', 'y']):
        all_points.append((x, y, group))
    
    # Sort points by x,y coordinates to ensure spatial continuity
    all_points.sort(key=lambda p: (p[0], p[1]))
    
    # Initialize dictionary to store previous successful fit results for neighboring points
    if use_spatial_continuity:
        neighbor_fits = {}
    
    # Process each point
    for i, (x, y, group) in enumerate(all_points):
        try:
            # Get spectrum at this point
            point_data = group.sort_values('Raman_shift')
            raman_shift = point_data['Raman_shift'].values
            intensity = point_data['Intensity'].values
            
            # Get current point parameters
            current_params = peak_params.copy()
            
            # Check if we should use spatial continuity
            if use_spatial_continuity:
                # Get neighboring points that have already been processed
                neighbors = []
                for dx, dy in [(-1, 0), (0, -1), (-1, -1), (1, -1)]:  # Left, above, diagonal left-up, diagonal right-up
                    neighbor_key = (x + dx, y + dy)
                    if neighbor_key in neighbor_fits:
                        neighbors.append(neighbor_fits[neighbor_key])
                
                # Use the best neighboring fit as starting point if available
                if neighbors:
                    best_r2 = -1
                    best_neighbor_params = None
                    
                    for n_params, n_stats in neighbors:
                        if n_stats.get('r_squared', -1) > best_r2:
                            best_r2 = n_stats.get('r_squared', -1)
                            best_neighbor_params = n_params
                    
                    if best_neighbor_params is not None and best_r2 > 0.5:
                        current_params = best_neighbor_params
            
            # Process spectrum with optimized Cython function if available
            if CYTHON_MAP_AVAILABLE:
                popt, fit_info = cy_process_spectrum(raman_shift, intensity, current_params, num_peaks)
            else:
                # Remove cosmic rays
                raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
                
                # Call the enhanced fitting function
                popt, fit_info = enhanced_fit_multi_peaks(
                    raman_shift, 
                    intensity, 
                    current_params, 
                    num_peaks
                )
            
            # Store successful fit for neighbors to use if it's good enough
            if use_spatial_continuity and fit_info['stats'].get('success', False) and fit_info['stats'].get('r_squared', 0) > 0.7:
                neighbor_fits[(x, y)] = (popt, fit_info['stats'])
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                if 'peaks' in fit_info and j < len(fit_info['peaks']):
                    peak_data = fit_info['peaks'][j]
                    peak_info[f'peak{j+1}_pos'] = peak_data['position']
                    peak_info[f'peak{j+1}_amp'] = peak_data['amplitude']
                    peak_info[f'peak{j+1}_fwhm'] = peak_data['fwhm']
                else:
                    # Use values from popt if peaks info not available
                    idx = j * 4
                    if idx + 2 < len(popt):
                        amplitude = popt[idx]
                        position = popt[idx + 1]
                        width = popt[idx + 2]
                        fwhm = 2 * abs(width)
                        
                        peak_info[f'peak{j+1}_pos'] = position
                        peak_info[f'peak{j+1}_amp'] = amplitude
                        peak_info[f'peak{j+1}_fwhm'] = fwhm
                    else:
                        peak_info[f'peak{j+1}_pos'] = np.nan
                        peak_info[f'peak{j+1}_amp'] = np.nan
                        peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            # Add position and ratio information
            result_dict = {'x': x, 'y': y, **peak_info}
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_amp = peak_info.get(f'peak{j+1}_amp', np.nan)
                        k_amp = peak_info.get(f'peak{k+1}_amp', np.nan)
                        
                        if not np.isnan(j_amp) and not np.isnan(k_amp) and k_amp != 0:
                            ratio_key = f'ratio_p{j+1}_p{k+1}'
                            result_dict[ratio_key] = j_amp / k_amp  # amplitude ratio
                        else:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
            
            # Add fit quality metrics
            if 'stats' in fit_info:
                result_dict['fit_r2'] = fit_info['stats'].get('r_squared', np.nan)
                result_dict['fit_rmse'] = fit_info['stats'].get('rmse', np.nan)
            else:
                result_dict['fit_r2'] = np.nan
                result_dict['fit_rmse'] = np.nan
            
            results_list.append(result_dict)
                
        except Exception as e:
            # Add NaN values for failed fits
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = np.nan
                peak_info[f'peak{j+1}_amp'] = np.nan
                peak_info[f'peak{j+1}_fwhm'] = np.nan
            
            result_dict = {'x': x, 'y': y, **peak_info, 'fit_r2': np.nan, 'fit_rmse': np.nan}
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
                        
            results_list.append(result_dict)
        
        # Update progress
        if _progress_callback and i % max(1, total_points // 20) == 0:
            _progress_callback(i / total_points)
            
            # Force garbage collection to manage memory
            if i % max(1, total_points // 5) == 0:
                gc.collect()
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Create pivot tables for each measurement
    pivot_tables = {}
    for col in results_df.columns:
        if col not in ['x', 'y']:
            pivot_tables[col] = results_df.pivot(index='y', columns='x', values=col)
    
    return pivot_tables

def analyze_peak_map_enhanced(data, peak_params, num_peaks, progress_bar=None, 
                           literature_peaks=None, use_spatial_continuity=True):
    """Wrapper function for map analysis that shows a progress bar."""
    def update_progress(progress):
        if progress_bar:
            progress_bar.progress(progress)
    
    with st.spinner("Processing Raman map..."):
        if progress_bar:
            progress_bar.progress(0)
        
        # Use enhanced analysis function
        results = analyze_multi_peak_map_enhanced(
            data, peak_params, num_peaks, 
            _progress_callback=update_progress,
            literature_peaks=literature_peaks,
            use_spatial_continuity=use_spatial_continuity
        )
        
        if progress_bar:
            progress_bar.progress(1.0)
        
        return results

def generate_peak_components(raman_shift, popt, num_peaks):
    """Generate individual peak components for visualization with robust parameter handling."""
    # Calculate the expected number of parameters (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1
    
    # If we don't have enough parameters, pad the array
    if len(popt) < expected_params:
        # Create a padded version with zeros
        padded_popt = np.zeros(expected_params)
        # Copy existing parameters
        padded_popt[:len(popt)] = popt
        popt = padded_popt
    
    # If we have too many parameters, trim the array
    elif len(popt) > expected_params:
        popt = popt[:expected_params]
    
    baseline = popt[-1]
    components = []
    
    # Generate each peak component
    for i in range(num_peaks):
        # Extract parameters for this peak with bounds checking
        if i*4+3 < len(popt):
            a = max(0, popt[i*4])      # amplitude (ensure non-negative)
            b = popt[i*4+1]            # position
            c = max(0.1, popt[i*4+2])  # width (ensure positive)
            d = max(0, popt[i*4+3])    # individual baseline (ensure non-negative)
            
            # Generate this peak's contribution
            y = a / (1 + ((raman_shift - b) / c) ** 2) + d
            components.append({
                'x': raman_shift,
                'y': y,
                'amplitude': a,
                'position': b,
                'width': c,
                'fwhm': 2 * abs(c),
                'baseline': d
            })
        else:
            # If parameters are missing, create a zero-amplitude peak
            components.append({
                'x': raman_shift,
                'y': np.zeros_like(raman_shift),
                'amplitude': 0,
                'position': 0,
                'width': 1.0,
                'fwhm': 2.0,
                'baseline': 0
            })
    
    # Add the global baseline
    components.append({
        'x': raman_shift,
        'y': np.ones_like(raman_shift) * baseline,
        'baseline': baseline
    })
    
    return components

def show_fit_plot(point_data, popt, num_peaks, peak_assignments=None):
    """Show fitting results for a specific point with deconvolution and better error handling."""
    raman_shift = point_data['Raman_shift'].values
    intensity = point_data['Intensity'].values
    
    # Calculate the fit curve with error handling
    try:
        y_fit = multi_lorentzian(raman_shift, *popt)
    except Exception as e:
        st.error(f"Error calculating fit curve: {e}")
        y_fit = np.zeros_like(raman_shift)
    
    # Get individual peak components with our improved function
    components = generate_peak_components(raman_shift, popt, num_peaks)
    
    # Create the plot
    fig = go.Figure()
    
    # Add original data
    fig.add_trace(go.Scatter(
        x=raman_shift, 
        y=intensity, 
        mode='markers', 
        name='Data',
        marker=dict(size=4, color='black')
    ))
    
    # Add total fit
    fig.add_trace(go.Scatter(
        x=raman_shift, 
        y=y_fit, 
        mode='lines', 
        name='Total Fit',
        line=dict(color='red', width=2)
    ))
    
    # Add individual peak components
    colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
    for i, component in enumerate(components[:-1]):  # Exclude the baseline
        peak_name = f"Peak {i+1}"
        if peak_assignments and i < len(peak_assignments):
            peak_name = f"Peak {i+1}: {peak_assignments[i]}"
            
        # Check if this is a valid peak with non-zero amplitude
        if component['amplitude'] > 0:
            fig.add_trace(go.Scatter(
                x=component['x'], 
                y=component['y'], 
                mode='lines', 
                name=peak_name,
                line=dict(color=colors[i % len(colors)], width=1, dash='dash')
            ))
    
    # Add baseline
    if len(components) > 0:
        fig.add_trace(go.Scatter(
            x=components[-1]['x'], 
            y=components[-1]['y'], 
            mode='lines', 
            name='Baseline',
            line=dict(color='gray', width=1, dash='dot')
        ))
    
    # Update layout
    fig.update_layout(
        title="Peak Deconvolution",
        xaxis_title="Raman Shift (cm⁻¹)",
        yaxis_title="Intensity",
        height=400,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Calculate fit quality metrics
    try:
        ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
        ss_residual = np.sum((intensity - y_fit) ** 2)
        r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
        rmse = np.sqrt(np.mean((intensity - y_fit) ** 2))
        
        # Add fit quality text to the plot
        fig.add_annotation(
            x=0.02, y=0.98,
            xref="paper", yref="paper",
            text=f"R² = {r_squared:.4f}, RMSE = {rmse:.2f}",
            showarrow=False,
            font=dict(size=12),
            align="left"
        )
    except Exception as e:
        st.warning(f"Error calculating fit metrics: {e}")
    
    return fig, components

def adaptive_multi_peak_fit(raman_shift, intensity, num_peaks=None, max_peaks=None, 
                           min_r_squared=0.95, background_method='polynomial',
                           background_order=2, literature_peaks=None):
    """
    Automatically determine the optimal number of peaks and fit them.
    
    Parameters:
        raman_shift: x-values
        intensity: y-values
        num_peaks: Fixed number of peaks (if None, will determine automatically)
        max_peaks: Maximum number of peaks to try (default 10)
        min_r_squared: Minimum R² to consider a fit good enough
        background_method: Method for background estimation
        background_order: Order of polynomial background
        literature_peaks: Optional literature data for guidance
        
    Returns:
        popt: Optimized parameters
        info: Dictionary with detailed fit information
    """
    # Set default max_peaks if not provided
    if max_peaks is None:
        max_peaks = 10
    
    # If num_peaks is specified, just do a single fit with that many peaks
    if num_peaks is not None:
        return enhanced_fit_multi_peaks(raman_shift, intensity, [], num_peaks)
    
    # Estimate background
    background = estimate_background(raman_shift, intensity, 
                                  method=background_method,
                                  polynomial_order=background_order)
    
    # Detect peaks in background-subtracted data
    intensity_nobg = intensity - background
    detected_peaks = enhanced_peak_detection(raman_shift, intensity_nobg)
    
    # Determine a reasonable number of peaks to try based on detection
    if not detected_peaks:
        start_peaks = 1  # At least try 1 peak
    else:
        start_peaks = min(len(detected_peaks), max_peaks)
    
    # Try different numbers of peaks
    best_fit = None
    best_r_squared = -np.inf
    best_num_peaks = 0
    
    for n_peaks in range(1, start_peaks + 1):
        # Fit with this number of peaks
        popt, info = enhanced_fit_multi_peaks(raman_shift, intensity, [], n_peaks)
        
        # Check if this is a better fit
        if 'stats' in info and 'r_squared' in info['stats']:
            r_squared = info['stats']['r_squared']
            
            # Penalize for number of peaks to avoid overfitting
            score = r_squared - (n_peaks / 20)  # Small penalty for additional peaks
            
            if score > best_r_squared:
                best_r_squared = score
                best_fit = (popt, info)
                best_num_peaks = n_peaks
            
            # If we reached a good enough fit, stop
            if r_squared > min_r_squared:
                break
    
    # If we found a reasonable fit, return it
    if best_fit is not None:
        return best_fit
    
    # If we didn't find a good fit, use the maximum number of peaks
    return enhanced_fit_multi_peaks(raman_shift, intensity, [], max_peaks)

def integrate_literature_peaks_with_fitting(data, material_name, literature_peaks=None):
    """Integrate literature peak data with fitting parameters."""
    if not literature_peaks:
        st.warning("No literature peaks available. Proceeding with automatic peak detection.")
        return None
    
    st.info(f"Integrating {len(literature_peaks)} literature peaks for {material_name}")
    
    # Filter literature peaks based on the available spectrum range
    min_shift, max_shift = get_spectrum_range(data)
    filtered_lit_peaks = [
        peak for peak in literature_peaks 
        if min_shift <= peak['position'] <= max_shift
    ]
    
    if not filtered_lit_peaks:
        st.warning("No literature peaks fall within the spectrum range.")
        return None
    
    st.success(f"Found {len(filtered_lit_peaks)} literature peaks within spectrum range ({min_shift:.1f} - {max_shift:.1f} cm⁻¹)")
    
    # Create a display table of the filtered peaks
    peak_table = []
    for peak in filtered_lit_peaks:
        peak_table.append({
            'Position (cm⁻¹)': f"{peak['position']:.1f}",
            'Assignment': peak.get('assignment', 'Unknown'),
            'Intensity': peak.get('intensity', 'Unknown'),
            'Source': peak.get('source', 'N/A')
        })
    
    st.write("Literature peaks within spectrum range:")
    st.table(pd.DataFrame(peak_table))
    
    return filtered_lit_peaks

# -------------------- Data Processing Functions --------------------

@st.cache_data
def process_standard_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process standard format data from string content.
    
    Args:
        file_content: String content of the file
        max_lines: Maximum number of lines to process (for very large files)
    """
    # Faster processing with StringIO
    try:
        # Try using pandas' direct CSV reading
        lines = file_content.split('\n')
        if max_lines and len(lines) > max_lines:
            lines = lines[:max_lines]
            
        file_content = '\n'.join(lines)
        
        # Create a StringIO object to use with pandas
        string_io = StringIO(file_content)
        
        # Try to read as CSV
        data = pd.read_csv(string_io, sep='\t', header=None, names=['x', 'y', 'Raman_shift', 'Intensity'],
                         usecols=[0, 1, 2, 3], dtype={'x': float, 'y': float, 'Raman_shift': float, 'Intensity': float},
                         engine='c', error_bad_lines=False, warn_bad_lines=False)
        
        # Drop rows with NaN values
        data = data.dropna()
        
        # Return the clean dataframe
        return data
        
    except Exception as e:
        # Fall back to line-by-line processing if direct reading fails
        data = []
        lines = file_content.split('\n')
        
        # Apply max_lines limit if provided
        if max_lines and len(lines) > max_lines:
            lines = lines[:max_lines]
        
        for line in lines:
            if line.strip():
                try:
                    values = line.strip().split('\t')
                    if len(values) == 4:
                        data.append([float(val) for val in values])
                except ValueError:
                    continue
        
        if not data:
            raise ValueError("No valid data could be parsed from the file. Check the file format.")
        
        return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])

@st.cache_data
def process_leuven_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process Leuven format data from string content.
    
    Args:
        file_content: String content of the file
        max_lines: Maximum number of lines to process (for very large files)
    """
    data = []
    current_position = None
    
    # If max_lines is set, limit the number of lines to process
    if max_lines:
        lines = file_content.split('\n')[:max_lines]
    else:
        lines = file_content.split('\n')
    
    for line in lines:
        if "Frame" in line:
            position_str = line.split("Position")[1]
            parts = position_str.replace(":", "").replace(" ", "").replace("(","").replace(")","").strip().split(';')
            if len(parts) >= 2:
                try:
                    x = int(round(float(parts[0])))
                    y = int(round(float(parts[1])))
                    current_position = (x, y)
                except ValueError:
                    current_position = None
        elif line.strip() and current_position:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    wavelength = float(parts[0])
                    intensity = float(parts[1])
                    data.append([current_position[0], current_position[1], wavelength, intensity])
                except ValueError:
                    continue
    
    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])

def show_initial_spectrum(data: pd.DataFrame):
    """Show a sample spectrum from the middle of the map."""
    unique_x = data['x'].unique()
    unique_y = data['y'].unique()
    mid_x = unique_x[len(unique_x) // 2]
    mid_y = unique_y[len(unique_y) // 2]
    
    mid_spectrum = data[(data['x'] == mid_x) & (data['y'] == mid_y)].sort_values('Raman_shift')
    
    if not mid_spectrum.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=mid_spectrum['Raman_shift'],
            y=mid_spectrum['Intensity'],
            mode='lines',
            name='Sample Spectrum'
        ))
        fig.update_layout(
            title=f'Sample Spectrum at (x={mid_x}, y={mid_y})',
            xaxis_title='Raman Shift (cm^-1)',
            yaxis_title='Intensity',
            height=400
        )
        return mid_spectrum, fig
    
    return None, None

# -------------------- LLM Integration Functions --------------------

def search_brave_search(query, brave_api_key, count=5):
    """Use Brave Search API to find relevant PDFs"""
    if not brave_api_key:
        return []
        
    encoded_query = urllib.parse.quote(query + " filetype:pdf Raman spectroscopy")
    url = f"https://api.search.brave.com/res/v1/web/search?q={encoded_query}&count={count}"
    
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": brave_api_key
    }
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        
        results = []
        for item in data.get("web", {}).get("results", []):
            if item.get("url", "").endswith(".pdf"):
                # Try to extract a DOI from the URL
                doi = None
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', item.get("url", ""))
                if doi_match:
                    doi = doi_match.group(1)
                
                results.append({
                    'title': item.get("title", "Unknown Title"),
                    'url': item.get("url"),
                    'doi': doi,
                    'description': item.get("description", "No description available"),
                    'citation': f"{item.get('title', 'Unknown Title')}, Retrieved from {item.get('url')}"
                })
        
        return results
    
    except Exception as e:
        st.warning(f"Error searching Brave: {e}")
        return []

def download_from_scihub(doi, sci_hub_mirrors):
    """Download a paper from Sci-Hub using its DOI."""
    # Clean the DOI - remove any trailing punctuation or spaces
    doi = doi.strip().rstrip('.,;')
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://scholar.google.com/"
    }
    
    # Try each Sci-Hub mirror
    for sci_hub_url in sci_hub_mirrors:
        try:
            # Construct the Sci-Hub URL for the DOI
            request_url = f"{sci_hub_url}/{doi}"
            st.info(f"Trying Sci-Hub mirror: {request_url}")

            # Send GET request with redirect following
            session = requests.Session()
            response = session.get(request_url, headers=headers, allow_redirects=True, timeout=30)
            
            # If we get an error status, try next mirror
            if response.status_code != 200:
                continue

            # Check if the response is already a PDF
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return response.content
            else:
                # Parse HTML for PDF link
                soup = BeautifulSoup(response.text, "html.parser")
                
                # Try multiple methods to find PDF
                pdf_url = None
                
                # Try iframe (most common in Sci-Hub)
                pdf_iframe = soup.select_one("iframe#pdf")
                if pdf_iframe and "src" in pdf_iframe.attrs:
                    pdf_url = pdf_iframe["src"]
                
                # Try embed
                elif soup.select_one("embed") and "src" in soup.select_one("embed").attrs:
                    pdf_url = soup.select_one("embed")["src"]
                
                # Try object
                elif soup.select_one("object") and "data" in soup.select_one("object").attrs:
                    pdf_url = soup.select_one("object")["data"]
                
                # If we found a PDF URL
                if pdf_url:
                    # Ensure PDF URL is absolute
                    if not pdf_url.startswith("http"):
                        pdf_url = f"https:{pdf_url}" if pdf_url.startswith("//") else f"{sci_hub_url}{pdf_url.lstrip('/')}"
                    
                    # Download the PDF
                    pdf_response = session.get(pdf_url, headers=headers, timeout=30)
                    
                    if pdf_response.status_code == 200:
                        # Check if it's actually a PDF
                        if pdf_response.headers.get("Content-Type", "").lower() == "application/pdf" or pdf_url.endswith(".pdf"):
                            return pdf_response.content
        except Exception:
            continue
    
    # If all mirrors failed
    return None

def extract_text_from_pdf(pdf_content):
    """Extract text from PDF content"""
    try:
        # Create a PDF reader object
        pdf_file = BytesIO(pdf_content)
        pdf_reader = PdfReader(pdf_file)
        
        # Extract text from each page
        text = ""
        for page_num in range(len(pdf_reader.pages)):
            text += pdf_reader.pages[page_num].extract_text() + "\n"
        
        # Limit text length to avoid token limits
        if len(text) > 50000:
            text = text[:50000] + "...[text truncated due to length]"
        
        return text
    except Exception as e:
        st.warning(f"Error extracting text from PDF: {e}")
        return ""

def download_and_extract_pdf(url, doi=None, sci_hub_mirrors=None):
    """Download a PDF from a URL or DOI and extract its text content"""
    if sci_hub_mirrors is None:
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box"
        ]
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Referer": "https://scholar.google.com/"
    }
    
    # First, if we have a DOI, try Sci-Hub
    if doi:
        st.info(f"Attempting to download paper with DOI: {doi} via Sci-Hub")
        pdf_content = download_from_scihub(doi, sci_hub_mirrors)
        if pdf_content:
            return extract_text_from_pdf(pdf_content)
    
    # If no DOI or Sci-Hub failed, try direct download
    try:
        st.info(f"Downloading PDF from direct URL: {url}...")
        
        # For academic sites that may require session cookies
        session = requests.Session()
        response = session.get(url, headers=headers, timeout=30, allow_redirects=True)
        
        # Check if response is successful
        if response.status_code == 200:
            # Check if the response is actually a PDF
            if "application/pdf" in response.headers.get("Content-Type", ""):
                return extract_text_from_pdf(response.content)
            else:
                # Try to extract text from HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                text = soup.get_text(separator='\n', strip=True)
                return text[:50000] if len(text) > 50000 else text
                
    except Exception as e:
        st.warning(f"Error downloading or processing document: {e}")
        
    return ""

def analyze_text_with_claude(material_name, extracted_texts, publications, claude_api_key):
    """Use Claude API to analyze extracted texts and find Raman peak information"""
    if not extracted_texts:
        return "No text could be extracted from the publications.", []
    
    # Create citations list
    citations = "\n".join([f"{i+1}. {pub['citation']}" for i, pub in enumerate(publications)])
    
    # Create a prompt for Claude
    prompt = f"""
You are a materials science research assistant specializing in Raman spectroscopy.

TASK: Analyze the following scientific texts and extract information about Raman peaks for {material_name}.

INSTRUCTIONS:
1. Identify all mentions of Raman peaks, bands, or modes associated with {material_name}
2. For each peak, extract:
   - Wavenumber (cm⁻¹)
   - Peak assignment (what molecular vibration or phonon mode it represents)
   - Intensity information (if available)
3. Compare data across different sources and note any consistencies or discrepancies
4. Present the information in a well-structured format
5. Cite the specific source number for each piece of information

SOURCES:
{citations}

TEXT CONTENT FROM SOURCES:

"""
    
    # Add the extracted texts, labeling each with its source number
    for i, text in enumerate(extracted_texts):
        if text.strip():  # Only add non-empty texts
            # Add a truncated version of the text to stay within token limits
            truncated_text = text[:10000] if len(text) > 10000 else text
            prompt += f"\n\nSOURCE {i+1}:\n{truncated_text}\n"
    
    prompt += f"""
OUTPUT FORMAT:
1. Begin with a brief overview of {material_name} and its Raman spectroscopy characteristics
2. List all identified Raman peaks in a structured format with their assignments and citations
3. Note any variations or discrepancies found in the literature
4. Conclude with a summary of the most reliable/consistent peak assignments

IMPORTANT: 
- Only include information that is directly supported by the provided texts. Cite source numbers for all information.
- MOST IMPORTANT: After your analysis, provide a structured JSON list of all identified Raman peaks in the following format:
```json
[
  {{
    "position": 1350.0,
    "assignment": "D band (defect-induced mode)",
    "source": 1,
    "intensity": "medium" 
  }},
  {{
    "position": 1580.0,
    "assignment": "G band (graphitic mode)",
    "source": 2,
    "intensity": "strong"
  }}
]
```
Include this JSON at the end of your response under the heading "PEAK_DATA_JSON".
"""
    
    try:
        # Call Claude API
        st.info("Analyzing texts with Claude API...")
        
        # Available Claude models to try in order of preference
        claude_models = [
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022", 
            "claude-3-haiku-20240307"
        ]
        
        anthropic_client = Anthropic(api_key=claude_api_key)
        
        response = None
        last_error = None
        
        # Try each model until one works
        for model in claude_models:
            try:
                response = anthropic_client.messages.create(
                    model=model,
                    max_tokens=4000,
                    temperature=0.0,
                    system="You are a materials science expert specializing in spectroscopy data analysis.",
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                # If successful, break the loop
                if response:
                    st.success(f"Successfully used model: {model}")
                    break
            except Exception as e:
                st.warning(f"Error with model {model}: {e}")
                last_error = e
        
        # If we got a response, return it
        if response:
            analysis_text = response.content[0].text
            
            # Try to extract the JSON data
            json_match = re.search(r"PEAK_DATA_JSON\s*```json\s*(.*?)\s*```", analysis_text, re.DOTALL)
            
            if json_match:
                try:
                    peaks_data = json.loads(json_match.group(1))
                    return analysis_text, peaks_data
                except json.JSONDecodeError:
                    # Fallback to manual extraction
                    peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                    return analysis_text, peaks_data
            else:
                # Manual extraction as fallback
                peaks_data = extract_raman_peaks_from_analysis(analysis_text)
                return analysis_text, peaks_data
        else:
            raise Exception(f"All models failed. Last error: {last_error}")
    
    except Exception as e:
        st.error(f"Error calling Claude API: {e}")
        # Try manual extraction as last resort
        peaks_data = extract_raman_peaks_from_analysis(analysis_text if 'analysis_text' in locals() else "")
        return f"Error analyzing texts: {str(e)}", peaks_data

def extract_raman_peaks_from_analysis(analysis_text):
    """Extract Raman peak information from the analysis text."""
    # Look for potential peak information in the text
    peak_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-−]?1'
    assignment_pattern = r'(\d{2,4}(?:\.\d+)?)\s*cm[-−]?1\s*[:\-–]?\s*([^\.;,\n]+)'
    
    # First try to find peaks with assignments
    peaks = []
    for match in re.finditer(assignment_pattern, analysis_text):
        position = float(match.group(1))
        assignment = match.group(2).strip()
        
        # Look for source references
        source_match = re.search(r'Source[s]?:?\s*(\d+)', assignment)
        source = int(source_match.group(1)) if source_match else None
        
        # Look for intensity descriptions
        intensity_keywords = ['strong', 'medium', 'weak', 'intense', 'broad', 'sharp']
        intensity = next((kw for kw in intensity_keywords if kw in assignment.lower()), None)
        
        peaks.append({
            'position': position,
            'assignment': assignment,
            'source': source,
            'intensity': intensity
        })
    
    # If no peaks with assignments were found, try to just find numbers that look like Raman shifts
    if not peaks:
        for match in re.finditer(peak_pattern, analysis_text):
            position = float(match.group(1))
            peaks.append({
                'position': position,
                'assignment': 'Unknown',
                'source': None,
                'intensity': None
            })
    
    return peaks

def run_literature_analysis(material_name, claude_api_key, brave_api_key=None):
    """Run the complete literature analysis workflow."""
    search_query = f"{material_name} Raman spectroscopy peaks"
    
    with st.spinner("Searching for scientific literature..."):
        # Search for publications
        publications = search_google_scholar(search_query)
        
        # If Scholar search fails or returns too few results, try Brave Search
        if len(publications) < 3 and brave_api_key:
            st.info("Limited results from Google Scholar, trying Brave Search...")
            brave_results = search_brave_search(search_query, brave_api_key)
            publications.extend(brave_results)
        
        if not publications:
            st.error("No publications found. Please try a different material or search term.")
            return None, [], []
        
        st.success(f"Found {len(publications)} relevant publications.")
    
    with st.spinner("Downloading and analyzing papers..."):
        # Extract text from publications
        extracted_texts = []
        successful_publications = []
        
        # Sci-Hub mirrors
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box"
        ]
        
        # Process each publication
        progress_bar = st.progress(0)
        for i, pub in enumerate(publications):
            if pub.get('doi'):
                # If we have a DOI, prioritize using it with Sci-Hub
                text = download_and_extract_pdf(pub.get('url', ''), pub.get('doi'), sci_hub_mirrors)
            elif pub.get('url'):
                # Otherwise use the URL
                text = download_and_extract_pdf(pub.get('url', ''))
            else:
                text = ""
                
            if text:
                extracted_texts.append(text)
                successful_publications.append(pub)
                st.info(f"Successfully extracted text from: {pub['title']}")
            else:
                st.warning(f"Could not extract text from: {pub['title']}")
            
            # Update progress
            progress_bar.progress((i + 1) / len(publications))
        
        if not extracted_texts:
            st.error("Could not extract text from any publications. Please try again.")
            return None, [], []
    
    with st.spinner("Analyzing extracted text with Claude API..."):
        # Analyze with Claude
        analysis, peaks = analyze_text_with_claude(material_name, extracted_texts, successful_publications, claude_api_key)
        
        return analysis, peaks, successful_publications

def search_google_scholar(query, num_results=5):
    """Search Google Scholar for a specific query and return publication information."""
    st.info(f"Searching Google Scholar for: {query}...")
    
    search_query = scholarly.search_pubs(query)
    results = []
    
    for i in range(min(num_results, 10)):  # Limit to max 10 to avoid rate limiting
        try:
            pub = next(search_query)
            
            # Extract relevant information
            pub_info = {
                'title': pub.get('bib', {}).get('title', 'No title'),
                'authors': pub.get('bib', {}).get('author', 'Unknown authors'),
                'year': pub.get('bib', {}).get('pub_year', 'Unknown year'),
                'url': pub.get('pub_url', None),
                'citation': f"{pub.get('bib', {}).get('author', 'Unknown')}, {pub.get('bib', {}).get('title', 'No title')}, {pub.get('bib', {}).get('pub_year', 'Unknown year')}"
            }
            
            # Try to extract DOI
            doi = None
            
            # Check if there's a DOI in the URL
            if pub_info['url']:
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', pub_info['url'])
                if doi_match:
                    doi = doi_match.group(1)
            
            # Check if there's a DOI in the publication info
            if not doi and 'pub_url' in pub:
                doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/\S+)', pub.get('pub_url', ''))
                if doi_match:
                    doi = doi_match.group(1)
            
            # Add DOI to publication info
            pub_info['doi'] = doi
            
            # Add to results if we have a URL or DOI (we can work with either)
            if pub_info['url'] or pub_info['doi']:
                results.append(pub_info)
            
        except StopIteration:
            break
        except Exception as e:
            st.warning(f"Error retrieving publication: {e}")
            continue
    
    return results

# -------------------- Main Application --------------------

def main():
    st.title("Enhanced Raman Spectra Analysis")
    
    # Initialize session states
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'literature_analysis' not in st.session_state:
        st.session_state.literature_analysis = None
    if 'literature_peaks' not in st.session_state:
        st.session_state.literature_peaks = []
    if 'filtered_literature_peaks' not in st.session_state:
        st.session_state.filtered_literature_peaks = None
    if 'publications' not in st.session_state:
        st.session_state.publications = []
    if 'fit_params' not in st.session_state:
        st.session_state.fit_params = None
    if 'num_peaks' not in st.session_state:
        st.session_state.num_peaks = 0
    if 'map_results' not in st.session_state:
        st.session_state.map_results = None
    if 'api_keys_set' not in st.session_state:
        st.session_state.api_keys_set = False
    
    # Display warning about file size limitations
    st.info("""
    ℹ️ **Note on large files**: 
    - For files larger than 200MB, use the 'Use file path' option instead of uploading
    - You can downsample large maps to improve performance
    - The application will process files in chunks to manage memory usage
    """)
    
    # Add example file path format info based on OS
    if os.name == 'nt':  # Windows
        st.caption("Windows file path example: C:\\Users\\username\\Documents\\raman_data.txt")
    else:  # Unix-like
        st.caption("Unix file path example: /home/username/raman_data.txt")
    
    # Sidebar for settings and API keys
    with st.sidebar:
        st.header("Settings")
        
        use_llm = st.checkbox("Use AI Literature Search", value=True)
        
        if use_llm:
            st.subheader("API Keys")
            
            # Store API keys in session state
            if 'claude_api_key' not in st.session_state:
                st.session_state.claude_api_key = ""
            if 'brave_api_key' not in st.session_state:
                st.session_state.brave_api_key = ""
            
            # Input fields for API keys
            claude_api_key = st.text_input("Claude API Key", 
                                         value=st.session_state.claude_api_key,
                                         type="password")
            brave_api_key = st.text_input("Brave Search API Key (optional)", 
                                        value=st.session_state.brave_api_key,
                                        type="password")
            
            if st.button("Save API Keys"):
                st.session_state.claude_api_key = claude_api_key
                st.session_state.brave_api_key = brave_api_key
                st.session_state.api_keys_set = True
                st.success("API keys saved successfully!")
            
            # Check if required libraries are installed
            if not LLM_IMPORTS_AVAILABLE:
                st.error("""
                Required libraries for AI integration are not installed. Please install:
                
                ```
                pip install anthropic requests scholarly PyPDF2 beautifulsoup4
                ```
                """)
        
        st.subheader("File Format")
        data_format = st.selectbox("Select data format", ["Standard", "Leuven"])
        
        st.subheader("Visualization")
        st.write("Show sample spectrum at coordinates:")
        viz_col1, viz_col2 = st.columns(2)
        with viz_col1:
            x_pos = st.number_input("X Position", min_value=0, step=1, key="viz_x")
        with viz_col2:
            y_pos = st.number_input("Y Position", min_value=0, step=1, key="viz_y")
            
        if st.button("Show Spectrum") and st.session_state.data is not None:
            point_data = get_spectrum_from_point(st.session_state.data, x_pos, y_pos)
            if not point_data.empty:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=point_data['Raman_shift'],
                    y=point_data['Intensity'],
                    mode='lines',
                    name='Spectrum'
                ))
                fig.update_layout(
                    title=f"Spectrum at (x={x_pos}, y={y_pos})",
                    xaxis_title="Raman Shift (cm^-1)",
                    yaxis_title="Intensity",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No data found at selected position")
    
    # Main panel - File input options (upload or path) and material input
    file_input_container = st.container()
    
    with file_input_container:
        st.subheader("Data Input")
        input_method = st.radio("Select input method:", ["Upload file (max 200MB)", "Use file path (for larger files)"])
        
        col1, col2 = st.columns([3, 1])
        
        if input_method == "Upload file (max 200MB)":
            with col1:
                uploaded_file = st.file_uploader("Upload Raman spectra file", type=["txt", "csv", "dat"])
                file_path = None
        else:
            with col1:
                file_path = st.text_input("Enter full path to Raman spectra file")
                uploaded_file = None
                
                # Add a checkbox for file validation
                validate_file = st.checkbox("Validate file existence", value=True)
                if validate_file and file_path:
                    if not os.path.exists(file_path):
                        st.error(f"File not found: {file_path}")
                    elif os.path.getsize(file_path) > 1024*1024*1000:  # 1GB warning
                        st.warning(f"File is very large ({os.path.getsize(file_path)/1024/1024:.1f} MB). Processing may take a long time.")
                    else:
                        st.success(f"File found: {os.path.getsize(file_path)/1024/1024:.1f} MB")
        
        with col2:
            material_name = st.text_input("Material name (for literature search)")
    
    # Define a function to safely read large files in chunks
    def read_large_file(file_path):
        # Read in chunks to handle large files
        try:
            with open(file_path, 'r') as f:
                chunk_size = 1024 * 1024  # 1MB chunks
                content = ""
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    content += chunk
                return content
        except UnicodeDecodeError:
            # Try with different encoding if UTF-8 fails
            with open(file_path, 'r', encoding='latin-1') as f:
                chunk_size = 1024 * 1024  # 1MB chunks
                content = ""
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    content += chunk
                return content
    
    # Add options for very large files
    if input_method == "Use file path (for larger files)":
        with st.expander("Advanced Options for Large Files"):
            downsample = st.checkbox("Downsample map for faster processing", value=False)
            if downsample:
                downsample_factor = st.slider("Downsample factor", min_value=2, max_value=10, value=2, 
                                             help="Higher values reduce file size more but lose detail")
            
            limit_points = st.checkbox("Limit number of points to process", value=False)
            if limit_points:
                max_points = st.number_input("Maximum number of points (thousands)", 
                                           min_value=10, max_value=1000, value=100) * 1000
    
    # Process the file (uploaded or from path)
    if uploaded_file is not None or (file_path and os.path.exists(file_path)):
        with st.spinner("Processing file..."):
            try:
                # Read file content - from upload or file path
                if uploaded_file is not None:
                    file_content = uploaded_file.getvalue().decode('utf-8')
                else:  # file_path
                    st.info(f"Reading file from: {file_path}")
                    file_content = read_large_file(file_path)
                
                # Apply downsampling for large files if selected
                if input_method == "Use file path (for larger files)" and downsample and 'downsample_factor' in locals():
                    st.info(f"Downsampling data with factor {downsample_factor}")
                    file_content_lines = file_content.split('\n')
                    # Keep header lines (detect them based on format)
                    if data_format == "Leuven":
                        # Keep lines that include "Frame" and downsample the rest
                        header_lines = [line for line in file_content_lines if "Frame" in line]
                        data_lines = [line for line in file_content_lines if "Frame" not in line]
                        # Downsample data lines
                        downsampled_data_lines = data_lines[::downsample_factor]
                        # Reconstruct file content
                        file_content = '\n'.join(header_lines + downsampled_data_lines)
                    else:  # Standard format
                        file_content = '\n'.join(file_content_lines[::downsample_factor])
                
                # Process based on selected format
                if data_format == "Leuven":
                    data = process_leuven_format(file_content)
                else:
                    data = process_standard_format(file_content)
                
                # Apply point limit if selected
                if input_method == "Use file path (for larger files)" and limit_points and 'max_points' in locals():
                    if len(data) > max_points:
                        st.warning(f"Limiting data from {len(data)} to {max_points} points")
                        data = data.sample(max_points, random_state=42)
                
                # Store in session state
                st.session_state.data = data
                
                # Print data stats
                st.info(f"Loaded data with {len(data)} points, {len(data['x'].unique())} x {len(data['y'].unique())} map size, " + 
                        f"Raman shift range: {data['Raman_shift'].min():.1f} - {data['Raman_shift'].max():.1f} cm⁻¹")
                
                # Display initial spectrum
                sample_spectrum, sample_fig = show_initial_spectrum(data)
                if sample_spectrum is not None:
                    st.plotly_chart(sample_fig, use_container_width=True)
                    
                    # Get the range of the spectrum
                    min_shift, max_shift = get_spectrum_range(data)
                    st.info(f"Spectrum range: {min_shift:.1f} - {max_shift:.1f} cm⁻¹")
                    
                    # If we have literature data, show it and integrate with fitting
                    if st.session_state.literature_analysis:
                        with st.expander("Literature Analysis Results", expanded=True):
                            st.markdown(st.session_state.literature_analysis)
                            
                            st.subheader("Detected Peaks from Literature")
                            if st.session_state.literature_peaks:
                                peaks_df = pd.DataFrame(st.session_state.literature_peaks)
                                st.dataframe(peaks_df)
                            
                                # Add integration with fitting
                                if st.button("Integrate Literature with Fitting"):
                                    filtered_lit_peaks = integrate_literature_peaks_with_fitting(
                                        data, material_name, st.session_state.literature_peaks
                                    )
                                    if filtered_lit_peaks:
                                        st.session_state.filtered_literature_peaks = filtered_lit_peaks
                            
                            st.subheader("Sources")
                            for i, pub in enumerate(st.session_state.publications):
                                st.write(f"{i+1}. {pub['citation']}")
                    
                    # Run literature analysis if AI is enabled and material name is provided
                    elif use_llm and material_name and st.session_state.api_keys_set:
                        if st.button("Run Literature Analysis"):
                            analysis, peaks, publications = run_literature_analysis(
                                material_name,
                                st.session_state.claude_api_key,
                                st.session_state.brave_api_key
                            )
                            
                            if analysis:
                                st.session_state.literature_analysis = analysis
                                st.session_state.literature_peaks = peaks
                                st.session_state.publications = publications
                
                # Create tabs for different analyses
                tab1, tab2, tab3 = st.tabs(["Peak Fitting", "Map Analysis", "Advanced Visualization"])
                
                # Tab 1: Peak Fitting
                with tab1:
                    st.subheader("Peak Fitting and Deconvolution")
                    
                    st.info("""
                    This application uses an enhanced version of the standard curve_fit approach for more reliable fitting.
                    Key improvements include:
                    - Better parameter initialization
                    - Robust error handling
                    - Improved peak detection
                    - Multiple fitting attempts for difficult spectra
                    """)
                                        
                    # Initialize peak fitting
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        manual_mode = st.checkbox("Manual Peak Selection", value=False)
                        
                        if manual_mode:
                            # Manual peak selection
                            num_peaks = st.number_input("Number of Peaks", min_value=1, max_value=10, value=2)
                            
                            # Initialize parameters for each peak
                            peak_params = []
                            for i in range(num_peaks):
                                st.write(f"Peak {i+1}")
                                amp = st.number_input(f"Amplitude {i+1}", value=float(np.max(sample_spectrum['Intensity']) * 0.8), key=f"amp_{i}")
                                pos = st.number_input(f"Position {i+1}", value=float(min_shift + (max_shift-min_shift)/(num_peaks+1)*(i+1)), key=f"pos_{i}")
                                width = st.number_input(f"Width {i+1}", value=5.0, key=f"width_{i}")
                                
                                # Add parameters for this peak
                                peak_params.extend([amp, pos, width, 0])
                            
                            # Add global baseline
                            baseline = st.number_input("Baseline", value=float(np.min(sample_spectrum['Intensity'])))
                            peak_params.append(baseline)
                            
                        else:
                            # Check if we have filtered literature peaks
                            if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                # Automatic peak detection based on filtered literature peaks
                                filtered_peaks = st.session_state.filtered_literature_peaks
                                st.write(f"Using {len(filtered_peaks)} literature peaks that match spectrum range")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(filtered_peaks):
                                    if st.checkbox(f"{peak['position']} cm⁻¹: {peak.get('assignment', 'Unknown')}", 
                                                value=True, key=f"lit_peak_{i}"):
                                        selected_peaks.append(peak)
                                
                                num_peaks = len(selected_peaks)
                                if num_peaks > 0:
                                    # Get initial parameters
                                    peak_params, _ = guess_initial_parameters(
                                        sample_spectrum['Raman_shift'].values,
                                        sample_spectrum['Intensity'].values,
                                        selected_peaks
                                    )
                            
                            # If no filtered literature peaks, try using all literature peaks
                            elif st.session_state.literature_peaks:
                                # Filter literature peaks based on spectrum range
                                filtered_peaks = [p for p in st.session_state.literature_peaks 
                                               if min_shift <= p['position'] <= max_shift]
                                
                                st.write(f"Found {len(filtered_peaks)} peaks in literature within spectrum range")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(filtered_peaks):
                                    if st.checkbox(f"{peak['position']} cm⁻¹: {peak.get('assignment', 'Unknown')}", 
                                                value=True, key=f"lit_peak_{i}"):
                                        selected_peaks.append(peak)
                                
                                num_peaks = len(selected_peaks)
                                if num_peaks > 0:
                                    # Get initial parameters
                                    peak_params, _ = guess_initial_parameters(
                                        sample_spectrum['Raman_shift'].values,
                                        sample_spectrum['Intensity'].values,
                                        selected_peaks
                                    )
                            else:
                                # Automatic peak detection from spectrum
                                detected_peaks = detect_peaks(
                                    sample_spectrum['Raman_shift'].values,
                                    sample_spectrum['Intensity'].values
                                )
                                
                                st.write(f"Detected {len(detected_peaks)} peaks in spectrum")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(detected_peaks):
                                    if st.checkbox(f"{peak['position']:.1f} cm⁻¹", value=True, key=f"det_peak_{i}"):
                                        selected_peaks.append(peak)
                                
                                num_peaks = len(selected_peaks)
                                if num_peaks > 0:
                                    # Generate parameters
                                    peak_params = []
                                    for peak in selected_peaks:
                                        peak_params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
                                    peak_params.append(np.min(sample_spectrum['Intensity']))
                        
                        if 'auto_fit' not in st.session_state:
                            st.session_state.auto_fit = False

                        with st.expander("Advanced Fitting Options", expanded=False):
                            # Auto-fitting option
                            auto_fit = st.checkbox("Try automatic peak detection", value=st.session_state.auto_fit,
                                                help="Automatically determine the optimal number of peaks and fit them")
                            
                            if auto_fit:
                                max_peaks = st.slider("Maximum number of peaks", min_value=1, max_value=10, value=5)
                                min_r_squared = st.slider("Target fit quality (R²)", min_value=0.80, max_value=0.99, value=0.95)
                                
                                if st.button("Run Auto-Fit"):
                                    with st.spinner("Performing automatic peak detection and fitting..."):
                                        # Get literature peaks if available
                                        literature_peaks_for_fit = None
                                        if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                            literature_peaks_for_fit = st.session_state.filtered_literature_peaks
                                        elif st.session_state.literature_peaks:
                                            literature_peaks_for_fit = [p for p in st.session_state.literature_peaks 
                                                                      if min_shift <= p['position'] <= max_shift]
                                        
                                        # Run the adaptive fitting
                                        popt, fit_info = adaptive_multi_peak_fit(
                                            sample_spectrum['Raman_shift'].values,
                                            sample_spectrum['Intensity'].values,
                                            max_peaks=max_peaks,
                                            min_r_squared=min_r_squared,
                                            literature_peaks=literature_peaks_for_fit
                                        )
                                        
                                        # Determine how many peaks were fit
                                        num_peaks_fit = (len(popt) - 1) // 4
                                        st.success(f"Auto-fit completed with {num_peaks_fit} peaks!")
                                        
                                        # Display fit statistics
                                        if 'stats' in fit_info and 'r_squared' in fit_info['stats']:
                                            r_squared = fit_info['stats']['r_squared']
                                            rmse = fit_info['stats'].get('rmse', 0)
                                            st.info(f"Fit quality: R² = {r_squared:.4f}, RMSE = {rmse:.2f}")
                                        
                                        # Store the results
                                        st.session_state.fit_params = popt
                                        st.session_state.num_peaks = num_peaks_fit
                                        
                                        # Try to get peak assignments if available
                                        peak_assignments = None
                                        if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                            peak_assignments = [
                                                p.get('assignment', 'Unknown') 
                                                for p in st.session_state.filtered_literature_peaks[:num_peaks_fit]
                                            ]
                                        elif st.session_state.literature_peaks:
                                            filtered_lit = [p for p in st.session_state.literature_peaks 
                                                          if min_shift <= p['position'] <= max_shift]
                                            if filtered_lit:
                                                peak_assignments = [
                                                    p.get('assignment', 'Unknown') 
                                                    for p in filtered_lit[:num_peaks_fit]
                                                ]
                                        
                                        # Show the fit plot immediately
                                        fit_fig, components = show_fit_plot(
                                            sample_spectrum, 
                                            popt, 
                                            num_peaks_fit,
                                            peak_assignments
                                        )
                                        st.plotly_chart(fit_fig, use_container_width=True)
                            
                            st.session_state.auto_fit = auto_fit
                        
                        if num_peaks > 0 and st.button("Fit Peaks"):
                            # Use enhanced fitting function
                            popt, fit_info = enhanced_fit_multi_peaks(
                                sample_spectrum['Raman_shift'].values,
                                sample_spectrum['Intensity'].values,
                                peak_params,
                                num_peaks
                            )
                            
                            # Display fit statistics
                            if 'stats' in fit_info and 'r_squared' in fit_info['stats']:
                                r_squared = fit_info['stats']['r_squared']
                                rmse = fit_info['stats']['rmse']
                                success = fit_info['stats']['success']
                                
                                if success:
                                    st.success(f"Fit completed successfully (R² = {r_squared:.4f}, RMSE = {rmse:.2f})")
                                else:
                                    st.warning(f"Fit may be suboptimal (R² = {r_squared:.4f}, RMSE = {rmse:.2f})")
                                    
                                with st.expander("Fit Statistics"):
                                    st.write(f"- R²: {r_squared:.4f}")
                                    st.write(f"- RMSE: {rmse:.2f}")
                                    st.write(f"- Success: {success}")
                            else:
                                st.info("Fit completed")
                            
                            # Store the parameters
                            st.session_state.fit_params = popt
                            st.session_state.num_peaks = num_peaks
                    
                    with col2:
                        # Show fit results
                        if st.session_state.fit_params is not None and st.session_state.num_peaks > 0:
                            # Get peak assignments if available
                            peak_assignments = None
                            
                            # First try to use filtered literature peaks if available
                            if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                peak_assignments = [
                                    p.get('assignment', 'Unknown') 
                                    for p in st.session_state.filtered_literature_peaks[:st.session_state.num_peaks]
                                ]
                            # Fall back to all literature peaks if needed
                            elif st.session_state.literature_peaks and not manual_mode:
                                filtered_lit_peaks = [p for p in st.session_state.literature_peaks 
                                                  if min_shift <= p['position'] <= max_shift]
                                if filtered_lit_peaks:
                                    peak_assignments = [
                                        p.get('assignment', 'Unknown') 
                                        for p in filtered_lit_peaks[:st.session_state.num_peaks]
                                    ]
                            
                            # Show the fit plot
                            fit_fig, components = show_fit_plot(
                                sample_spectrum, 
                                st.session_state.fit_params, 
                                st.session_state.num_peaks,
                                peak_assignments
                            )
                            
                            st.plotly_chart(fit_fig, use_container_width=True)
                            
                            # Show fit parameters
                            st.subheader("Fit Results")
                            
                            # Create a table of results
                            results_data = []
                            for i in range(st.session_state.num_peaks):
                                # Make sure we have enough components and that the component has the required keys
                                if i < len(components):
                                    component = components[i]
                                    row = {
                                        'Peak': i+1,
                                        'Position (cm⁻¹)': f"{component.get('position', 0):.2f}",
                                        'Amplitude': f"{component.get('amplitude', 0):.2f}",
                                        'FWHM (cm⁻¹)': f"{component.get('fwhm', 0):.2f}"
                                    }
                                    
                                    # Add assignment if available
                                    if peak_assignments and i < len(peak_assignments):
                                        row['Assignment'] = peak_assignments[i]
                                else:
                                    # Handle case where there aren't enough components
                                    row = {
                                        'Peak': i+1,
                                        'Position (cm⁻¹)': "N/A",
                                        'Amplitude': "N/A",
                                        'FWHM (cm⁻¹)': "N/A"
                                    }
                                    if peak_assignments and i < len(peak_assignments):
                                        row['Assignment'] = peak_assignments[i]
                                
                                results_data.append(row)
                            
                            # Display the results
                            results_df = pd.DataFrame(results_data)
                            st.table(results_df)
                            
                            # Add manual parameter adjustment section
                            with st.expander("Manual Parameter Adjustment", expanded=False):
                                st.write("Fine-tune peak parameters by adjusting the sliders below:")
                                
                                # Initialize adjusted parameters with current fit parameters
                                if 'adjusted_params' not in st.session_state or st.session_state.adjusted_params is None:
                                    st.session_state.adjusted_params = st.session_state.fit_params.copy() if st.session_state.fit_params is not None else None
                                
                                if st.session_state.adjusted_params is None:
                                    st.warning("No valid parameters to adjust. Please complete peak fitting first.")
                                else:
                                    adjusted_params = st.session_state.adjusted_params.copy()
                                    
                                    # Controls for each peak
                                    for i in range(st.session_state.num_peaks):
                                        peak_container = st.container()
                                        with peak_container:
                                            st.write(f"**Peak {i+1}**")
                                            
                                            # Make sure we have enough parameters for this peak
                                            if i*4+3 < len(adjusted_params):
                                                # Extract current parameters for this peak
                                                amp = adjusted_params[i*4]
                                                pos = adjusted_params[i*4+1]
                                                width = adjusted_params[i*4+2]
                                                baseline_i = adjusted_params[i*4+3]
                                                
                                                # Create columns for peak parameters
                                                col1, col2 = st.columns(2)
                                                
                                                with col1:
                                                    # Position - allow adjustments within ±20 cm-1 of current value
                                                    pos_range = 20.0  # cm-1
                                                    new_pos = st.slider(
                                                        f"Position {i+1} (cm⁻¹)", 
                                                        min_value=float(pos - pos_range), 
                                                        max_value=float(pos + pos_range), 
                                                        value=float(pos),
                                                        step=0.1,
                                                        key=f"pos_adjust_{i}"
                                                    )
                                                    
                                                    # Width - allow adjustments within 0.1x to 5x current value
                                                    min_width = max(0.1, width * 0.2)
                                                    max_width = width * 5.0
                                                    new_width = st.slider(
                                                        f"Width {i+1}", 
                                                        min_value=float(min_width), 
                                                        max_value=float(max_width), 
                                                        value=float(width),
                                                        step=0.1,
                                                        key=f"width_adjust_{i}"
                                                    )
                                                
                                                with col2:
                                                    # Amplitude - allow adjustments within 0.1x to 3x current value
                                                    min_amp = max(0.1, amp * 0.1)
                                                    max_amp = amp * 3.0
                                                    new_amp = st.slider(
                                                        f"Amplitude {i+1}", 
                                                        min_value=float(min_amp), 
                                                        max_value=float(max_amp),
                                                        value=float(amp),
                                                        step=max(0.1, amp * 0.01),
                                                        key=f"amp_adjust_{i}"
                                                    )
                                                    
                                                    # Individual baseline - typically small, allow adjustments around current value
                                                    max_baseline = max(baseline_i * 3.0, 
                                                                    np.median(sample_spectrum['Intensity']) * 0.1 if 'sample_spectrum' in locals() else 10.0)
                                                    new_baseline_i = st.slider(
                                                        f"Individual Baseline {i+1}", 
                                                        min_value=0.0, 
                                                        max_value=float(max_baseline),
                                                        value=float(baseline_i),
                                                        step=1.0,
                                                        key=f"baseline_i_adjust_{i}"
                                                    )
                                                
                                                # Update adjusted parameters
                                                adjusted_params[i*4] = new_amp
                                                adjusted_params[i*4+1] = new_pos
                                                adjusted_params[i*4+2] = new_width
                                                adjusted_params[i*4+3] = new_baseline_i
                                            else:
                                                st.error(f"Not enough parameters for Peak {i+1}")
                                    
                                    # Global baseline adjustment
                                    if len(adjusted_params) > 0:
                                        global_baseline = adjusted_params[-1]
                                        new_global_baseline = st.slider(
                                            "Global Baseline",
                                            min_value=float(max(0, global_baseline * 0.5)),
                                            max_value=float(global_baseline * 2.0 + 
                                                        (np.median(sample_spectrum['Intensity']) * 0.1 if 'sample_spectrum' in locals() else 10.0)),
                                            value=float(global_baseline),
                                            step=1.0,
                                            key="global_baseline_adjust"
                                        )
                                        adjusted_params[-1] = new_global_baseline
                                    else:
                                        st.error("No parameters available for adjustment")
                                    
                                    # Update the plot with adjusted parameters
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        update_preview = st.button("Update Preview")
                                    with col2:
                                        save_adjustments = st.button("Save Adjustments")
                                    
                                    if update_preview or save_adjustments:
                                        # Calculate the fit with adjusted parameters
                                        y_fit = multi_lorentzian(sample_spectrum['Raman_shift'].values, *adjusted_params)
                                        
                                        # Generate components with adjusted parameters
                                        adjusted_components = generate_peak_components(
                                            sample_spectrum['Raman_shift'].values, 
                                            adjusted_params, 
                                            st.session_state.num_peaks
                                        )
                                        
                                        # Create a new plot
                                        fig = go.Figure()
                                        
                                        # Add original data
                                        fig.add_trace(go.Scatter(
                                            x=sample_spectrum['Raman_shift'], 
                                            y=sample_spectrum['Intensity'], 
                                            mode='markers', 
                                            name='Data',
                                            marker=dict(size=4, color='black')
                                        ))
                                        
                                        # Add total fit
                                        fig.add_trace(go.Scatter(
                                            x=sample_spectrum['Raman_shift'], 
                                            y=y_fit, 
                                            mode='lines', 
                                            name='Adjusted Fit',
                                            line=dict(color='red', width=2)
                                        ))
                                        
                                        # Add individual peak components
                                        colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
                                        for i, component in enumerate(adjusted_components[:-1]):
                                            peak_name = f"Peak {i+1}"
                                            if peak_assignments and i < len(peak_assignments):
                                                peak_name = f"Peak {i+1}: {peak_assignments[i]}"
                                                
                                            fig.add_trace(go.Scatter(
                                                x=component['x'], 
                                                y=component['y'], 
                                                mode='lines', 
                                                name=peak_name,
                                                line=dict(color=colors[i % len(colors)], width=1, dash='dash')
                                            ))
                                        
                                        # Add baseline
                                        if len(adjusted_components) > 0:
                                            fig.add_trace(go.Scatter(
                                                x=adjusted_components[-1]['x'], 
                                                y=adjusted_components[-1]['y'], 
                                                mode='lines', 
                                                name='Baseline',
                                                line=dict(color='gray', width=1, dash='dot')
                                            ))
                                        
                                        # Update layout
                                        fig.update_layout(
                                            title="Adjusted Peak Deconvolution",
                                            xaxis_title="Raman Shift (cm⁻¹)",
                                            yaxis_title="Intensity",
                                            height=400
                                        )
                                        
                                        # Show adjusted fit plot
                                        st.plotly_chart(fig, use_container_width=True)
                                        
                                        # Calculate fit metrics
                                        if len(sample_spectrum['Raman_shift']) > 0:
                                            raman_shift = sample_spectrum['Raman_shift'].values
                                            intensity = sample_spectrum['Intensity'].values
                                            y_predicted = multi_lorentzian(raman_shift, *adjusted_params)
                                            
                                            # Calculate R²
                                            ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
                                            ss_residual = np.sum((intensity - y_predicted) ** 2)
                                            r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
                                            
                                            # Calculate RMSE
                                            rmse = np.sqrt(np.mean((intensity - y_predicted) ** 2))
                                            
                                            # Display fit metrics
                                            st.write(f"**Fit Metrics:** R² = {r_squared:.4f}, RMSE = {rmse:.2f}")
                                        
                                        # Save the adjusted parameters if requested
                                        if save_adjustments:
                                            st.session_state.adjusted_params = adjusted_params
                                            st.session_state.fit_params = adjusted_params
                                            st.success("Parameters saved successfully!")
                            
                            # Add option to apply fit to entire map
                            st.subheader("Map Analysis")
                            
                            # Create columns for options
                            map_col1, map_col2 = st.columns(2)
                            with map_col1:
                                # Add checkbox to use literature peaks for the map analysis
                                use_literature_for_map = st.checkbox("Use literature peaks to guide fitting", value=True)
                            
                            with map_col2:
                                # Add an option to improve fitting with spatial continuity
                                use_spatial_continuity = st.checkbox("Use spatial continuity for improved fitting", value=True,
                                                                  help="Use neighboring spectra to improve fitting across the map")
                            
                            # Add multiprocessing option
                            col1, col2 = st.columns(2)
                            with col1:
                                use_multiprocessing = st.checkbox("Use multiprocessing (faster)", value=True,
                                                               help="Process map in parallel using multiple CPU cores")
                                
                            with col2:
                                if use_multiprocessing:
                                    n_cores = mp.cpu_count()
                                    n_processes = st.slider("Number of processes", 
                                                         min_value=2, 
                                                         max_value=n_cores, 
                                                         value=max(2, n_cores-1),  # Default to n_cores-1 to avoid system slowdown
                                                         help=f"Your system has {n_cores} CPU cores. Using all cores may cause system slowdown.")
                                    if use_spatial_continuity:
                                        st.warning("⚠️ Spatial continuity is not compatible with multiprocessing and will be disabled.")
                                        use_spatial_continuity = False
                                else:
                                    n_processes = None
                            
                            if st.button("Apply Fit to Entire Map"):
                                # Use adjusted parameters if available, otherwise use original fit
                                map_params = st.session_state.adjusted_params if 'adjusted_params' in st.session_state else st.session_state.fit_params
                                
                                # Create a progress bar
                                progress_bar = st.progress(0)
                                                                    
                                # Get literature peaks if available and enabled
                                literature_peaks = None
                                if use_literature_for_map:
                                    if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                        literature_peaks = st.session_state.filtered_literature_peaks
                                    elif st.session_state.literature_peaks:
                                        literature_peaks = [p for p in st.session_state.literature_peaks 
                                                        if min_shift <= p['position'] <= max_shift]
                                
                                # Choose which analysis method to use
                                if use_multiprocessing:
                                    st.info(f"Using parallel processing with {n_processes} processes...")
                                    st.session_state.map_results = analyze_peak_map_parallel(
                                        st.session_state.data,
                                        map_params,
                                        st.session_state.num_peaks,
                                        progress_bar,
                                        literature_peaks=literature_peaks,
                                        n_processes=n_processes
                                    )
                                else:
                                    # Use the original sequential method
                                    st.session_state.map_results = analyze_peak_map_enhanced(
                                        st.session_state.data,
                                        map_params,
                                        st.session_state.num_peaks,
                                        progress_bar,
                                        literature_peaks=literature_peaks,
                                        use_spatial_continuity=use_spatial_continuity
                                    )
                                
                                # Indicate completion
                                st.success("Map analysis complete!")
                                
                                # Add an explanation of the approach taken
                                if use_multiprocessing:
                                    st.info(f"""
                                    The map analysis used parallel processing with:
                                    1. {n_processes} simultaneous processes for faster computation
                                    2. {len(literature_peaks) if literature_peaks else 0} literature peaks for peak identification
                                    3. Robust parameter constraints to prevent unreasonable fits
                                    """)
                                elif literature_peaks and use_spatial_continuity:
                                    st.info(f"""
                                    The map analysis used an enhanced approach with:
                                    1. Literature peaks to guide fitting where appropriate
                                    2. Spatial continuity: Using successful fits from neighboring points as starting values
                                    3. Robust parameter constraints to prevent unreasonable fits
                                    4. Multiple fitting attempts for difficult spectra
                                    """)
                                elif literature_peaks:
                                    st.info(f"""
                                    The map analysis used an enhanced approach with:
                                    1. Literature peaks to guide fitting where appropriate
                                    2. Robust parameter constraints to prevent unreasonable fits
                                    3. Multiple fitting attempts for difficult spectra
                                    """)
                                elif use_spatial_continuity:
                                    st.info(f"""
                                    The map analysis used an enhanced approach with:
                                    1. Spatial continuity: Using successful fits from neighboring points
                                    2. Robust parameter constraints to prevent unreasonable fits
                                    3. Multiple fitting attempts for difficult spectra
                                    """)
                                
                                if CYTHON_MAP_AVAILABLE:
                                    st.success("✅ Analisi della mappa completata utilizzando l'ottimizzazione Cython!")
                                    st.info(f"""
                                    L'analisi della mappa ha utilizzato funzioni ottimizzate in Cython per una performance significativamente migliorata:
                                    1. Rimozione dei raggi cosmici ottimizzata
                                    2. Rilevamento dei picchi ottimizzato
                                    3. Fitting dei picchi con {n_processes if use_multiprocessing else 1} processi in parallelo
                                    4. Accelerazione significativa delle operazioni numeriche intensiva
                                    """)
                                else:
                                    st.info("L'analisi della mappa è completa. Per prestazioni migliori, installare il modulo Cython.")
                
                # Tab 2: Map Analysis
                with tab2:
                    st.subheader("Raman Map Analysis")
                    
                    if st.session_state.map_results is not None:
                        # Create a dropdown to select the parameter to visualize
                        map_params = list(st.session_state.map_results.keys())
                        selected_param = st.selectbox("Select parameter to visualize", map_params)
                        
                        # Get the data for the selected parameter
                        map_data = st.session_state.map_results[selected_param]
                        
                        # Add colorscale controls
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            min_val = st.number_input("Min value", 
                                                   value=float(np.nanmin(map_data.values)),
                                                   key=f"min_{selected_param}")
                        with col2:
                            max_val = st.number_input("Max value", 
                                                   value=float(np.nanmax(map_data.values)),
                                                   key=f"max_{selected_param}")
                        with col3:
                            colorscale = st.selectbox(
                                "Color scale", 
                                ["viridis", "plasma", "inferno", "magma", "cividis", 
                                 "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                                index=0,
                                key="map_colorscale"
                            )
                        
                        # Create the heatmap
                        fig = px.imshow(
                            map_data,
                            aspect='equal',
                            color_continuous_scale=colorscale,
                            range_color=[min_val, max_val]
                        )
                        
                        # Update layout
                        fig.update_layout(
                            title=f"{selected_param} Map",
                            xaxis_title="X Position",
                            yaxis_title="Y Position",
                            coloraxis_colorbar=dict(
                                title=selected_param,
                                len=0.8,
                                yanchor="middle",
                                y=0.5,
                                xanchor="right",
                                x=1.1
                            ),
                            height=600
                        )
                        
                        # Show the map
                        st.plotly_chart(fig, use_container_width=True)

                        # Add spectrum viewer by coordinates
                        st.subheader("View Spectrum at Coordinates")

                        # Create columns for coordinate inputs
                        coord_col1, coord_col2, coord_col3 = st.columns([2, 2, 1])

                        with coord_col1:
                            # Get valid X coordinates from the data
                            valid_x = sorted(list(data['x'].unique()))
                            if valid_x:
                                x_coord = st.selectbox("X Coordinate", valid_x, index=len(valid_x)//2, key="viewer_x")
                            else:
                                x_coord = st.number_input("X Coordinate", value=0, step=1, key="viewer_x")

                        with coord_col2:
                            # Get valid Y coordinates from the data
                            valid_y = sorted(list(data['y'].unique()))
                            if valid_y:
                                y_coord = st.selectbox("Y Coordinate", valid_y, index=len(valid_y)//2, key="viewer_y")
                            else:
                                y_coord = st.number_input("Y Coordinate", value=0, step=1, key="viewer_y")

                        with coord_col3:
                            # Button to view the spectrum
                            view_spectrum = st.button("View Spectrum", key="view_spectrum_btn")

                        # Container for spectrum display
                        spectrum_container = st.container()

                        with spectrum_container:
                            if view_spectrum or st.session_state.get('last_viewed_coords') == (x_coord, y_coord):
                                # Store last viewed coordinates in session state
                                st.session_state['last_viewed_coords'] = (x_coord, y_coord)
                                
                                # Get spectrum data at these coordinates
                                point_data = get_spectrum_from_point(data, x_coord, y_coord)
                                
                                if not point_data.empty:
                                    # Create tabs for raw spectrum and fitted spectrum
                                    spectrum_tabs = st.tabs(["Raw Spectrum", "Fitted Spectrum"])
                                    
                                    # Raw spectrum tab
                                    with spectrum_tabs[0]:
                                        # Display raw spectrum
                                        fig = go.Figure()
                                        fig.add_trace(go.Scatter(
                                            x=point_data['Raman_shift'],
                                            y=point_data['Intensity'],
                                            mode='lines',
                                            name='Raw Spectrum'
                                        ))
                                        fig.update_layout(
                                            title=f"Raw Spectrum at (x={x_coord}, y={y_coord})",
                                            xaxis_title="Raman Shift (cm⁻¹)",
                                            yaxis_title="Intensity",
                                            height=400
                                        )
                                        st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Fitted spectrum tab
                                    with spectrum_tabs[1]:
                                        # Check if we have fit parameters available and map results
                                        if st.session_state.fit_params is not None and st.session_state.map_results is not None:
                                            # Try to get fitted parameters for this specific point
                                            try:
                                                # Get peak parameters from map results for this coordinate
                                                peak_info = {}
                                                for i in range(st.session_state.num_peaks):
                                                    # Get position, amplitude, and FWHM from map results
                                                    pos_key = f'peak{i+1}_pos'
                                                    amp_key = f'peak{i+1}_amp'
                                                    fwhm_key = f'peak{i+1}_fwhm'
                                                    
                                                    pos_value = st.session_state.map_results[pos_key].loc[y_coord, x_coord]
                                                    amp_value = st.session_state.map_results[amp_key].loc[y_coord, x_coord]
                                                    fwhm_value = st.session_state.map_results[fwhm_key].loc[y_coord, x_coord]
                                                    
                                                    # Skip if any values are NaN
                                                    if np.isnan(pos_value) or np.isnan(amp_value) or np.isnan(fwhm_value):
                                                        continue
                                                        
                                                    peak_info[i] = {
                                                        'position': pos_value,
                                                        'amplitude': amp_value,
                                                        'width': fwhm_value / 2  # Convert FWHM to width parameter
                                                    }
                                                
                                                # If we have valid peak info, construct parameters for fitting
                                                if peak_info:
                                                    # Create popt array from peak info
                                                    popt = []
                                                    for i in range(st.session_state.num_peaks):
                                                        if i in peak_info:
                                                            # Add parameters for this peak
                                                            popt.extend([
                                                                peak_info[i]['amplitude'],
                                                                peak_info[i]['position'],
                                                                peak_info[i]['width'],
                                                                0  # Individual baseline
                                                            ])
                                                        else:
                                                            # Add zeros for missing peaks
                                                            popt.extend([0, 0, 1.0, 0])
                                                    
                                                    # Add global baseline (estimate from min intensity)
                                                    popt.append(np.min(point_data['Intensity']))
                                                    
                                                    # Get peak assignments if available
                                                    peak_assignments = None
                                                    if 'filtered_literature_peaks' in st.session_state and st.session_state.filtered_literature_peaks:
                                                        peak_assignments = [
                                                            p.get('assignment', 'Unknown') 
                                                            for p in st.session_state.filtered_literature_peaks[:st.session_state.num_peaks]
                                                        ]
                                                    elif st.session_state.literature_peaks:
                                                        filtered_lit = [p for p in st.session_state.literature_peaks if min_shift <= p['position'] <= max_shift]
                                                        if filtered_lit:
                                                            peak_assignments = [
                                                                p.get('assignment', 'Unknown') 
                                                                for p in filtered_lit[:st.session_state.num_peaks]
                                                            ]
                                                    
                                                    # Show fit plot
                                                    fit_fig, components = show_fit_plot(
                                                        point_data, 
                                                        popt, 
                                                        st.session_state.num_peaks,
                                                        peak_assignments
                                                    )
                                                    
                                                    st.plotly_chart(fit_fig, use_container_width=True)
                                                    
                                                    # Show fit parameters in a table
                                                    st.subheader("Fit Parameters at This Point")
                                                    
                                                    # Create a table of results
                                                    results_data = []
                                                    for i in range(st.session_state.num_peaks):
                                                        if i in peak_info:
                                                            row = {
                                                                'Peak': i+1,
                                                                'Position (cm⁻¹)': f"{peak_info[i]['position']:.2f}",
                                                                'Amplitude': f"{peak_info[i]['amplitude']:.2f}",
                                                                'FWHM (cm⁻¹)': f"{peak_info[i]['width']*2:.2f}"
                                                            }
                                                            
                                                            # Add assignment if available
                                                            if peak_assignments and i < len(peak_assignments):
                                                                row['Assignment'] = peak_assignments[i]
                                                                
                                                            results_data.append(row)
                                                    
                                                    # Display the results
                                                    if results_data:
                                                        results_df = pd.DataFrame(results_data)
                                                        st.table(results_df)
                                                    else:
                                                        st.info("No valid peak parameters found for this point.")
                                                else:
                                                    st.info("No valid peak parameters found for this point. The fit may have failed.")
                                                    
                                                    # Show raw spectrum as fallback
                                                    fig = go.Figure()
                                                    fig.add_trace(go.Scatter(
                                                        x=point_data['Raman_shift'],
                                                        y=point_data['Intensity'],
                                                        mode='lines',
                                                        name='Spectrum'
                                                    ))
                                                    fig.update_layout(
                                                        title=f"Spectrum at (x={x_coord}, y={y_coord}) - Fit Unavailable",
                                                        xaxis_title="Raman Shift (cm⁻¹)",
                                                        yaxis_title="Intensity",
                                                        height=400
                                                    )
                                                    st.plotly_chart(fig, use_container_width=True)
                                            
                                            except Exception as e:
                                                st.error(f"Error retrieving fit data: {e}")
                                                # Show raw spectrum as fallback
                                                fig = go.Figure()
                                                fig.add_trace(go.Scatter(
                                                    x=point_data['Raman_shift'],
                                                    y=point_data['Intensity'],
                                                    mode='lines',
                                                    name='Spectrum'
                                                ))
                                                fig.update_layout(
                                                    title=f"Spectrum at (x={x_coord}, y={y_coord}) - Fit Unavailable",
                                                    xaxis_title="Raman Shift (cm⁻¹)",
                                                    yaxis_title="Intensity",
                                                    height=400
                                                )
                                                st.plotly_chart(fig, use_container_width=True)
                                        else:
                                            st.info("No fit parameters available. Please fit peaks in the 'Peak Fitting' tab first.")
                                            
                                            # Show raw spectrum as fallback
                                            fig = go.Figure()
                                            fig.add_trace(go.Scatter(
                                                x=point_data['Raman_shift'],
                                                y=point_data['Intensity'],
                                                mode='lines',
                                                name='Spectrum'
                                            ))
                                            fig.update_layout(
                                                title=f"Spectrum at (x={x_coord}, y={y_coord}) - Fit Unavailable",
                                                xaxis_title="Raman Shift (cm⁻¹)",
                                                yaxis_title="Intensity",
                                                height=400
                                            )
                                            st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.warning(f"No data found at coordinates (x={x_coord}, y={y_coord})")
                    else:
                        st.info("Please fit peaks in the 'Peak Fitting' tab and apply the fit to the map.")
                
                # Tab 3: Advanced Visualization
                with tab3:
                    st.subheader("Advanced Visualization")
                    
                    if st.session_state.map_results is not None:
                        # Create scatter plots, 3D plots, etc.
                        st.write("Select parameters for scatter plot")
                        
                        # Get map parameters
                        map_params = list(st.session_state.map_results.keys())
                        
                        # Parameters selection
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            x_param = st.selectbox("X Parameter", map_params, index=0, key="scatter_x")
                        with col2:
                            y_param = st.selectbox("Y Parameter", map_params, index=min(1, len(map_params)-1), key="scatter_y")
                        with col3:
                            color_param = st.selectbox("Color Parameter", ["None"] + map_params, index=min(2, len(map_params)), key="scatter_color")
                        
                        # Prepare data for scatter plot
                        scatter_data = []
                        
                        # Check if we have valid map results
                        if not st.session_state.map_results:
                            st.error("No map results available. Please run the analysis first.")
                        else:
                            # Get map dimensions
                            map_data = st.session_state.map_results[x_param]
                            y_dim, x_dim = map_data.shape
                            
                            # Ensure we have valid data for plotting
                            for i in range(y_dim):
                                for j in range(x_dim):
                                    try:
                                        x_val = st.session_state.map_results[x_param].iloc[i, j]
                                        y_val = st.session_state.map_results[y_param].iloc[i, j]
                                        
                                        if not pd.isna(x_val) and not pd.isna(y_val):
                                            point = {
                                                'x_value': x_val,
                                                'y_value': y_val,
                                                'point_x': j,
                                                'point_y': i
                                            }
                                            
                                            # Add color if selected
                                            if color_param != "None":
                                                point['color_value'] = st.session_state.map_results[color_param].iloc[i, j]
                                            
                                            scatter_data.append(point)
                                    except Exception as e:
                                        continue
                        
                        # Create DataFrame with explicit checking
                        scatter_df = pd.DataFrame(scatter_data)
                        
                        # Check if the dataframe is empty or missing required columns
                        if scatter_df.empty:
                            st.error("No valid data points for scatter plot. Please check your map results.")
                        elif 'x_value' not in scatter_df.columns or 'y_value' not in scatter_df.columns:
                            st.error("Missing required columns for scatter plot. Please check the data structure.")
                        else:
                            # Add colorbar controls for the scatter plot
                            if color_param != "None" and 'color_value' in scatter_df.columns:
                                st.write("Colorbar Range for Scatter Plot:")
                                color_min = np.nanmin(scatter_df['color_value']) if not scatter_df.empty else 0
                                color_max = np.nanmax(scatter_df['color_value']) if not scatter_df.empty else 1
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    scatter_cmin = st.number_input(
                                        "Min value", 
                                        value=float(color_min),
                                        key=f"scatter_cmin_{color_param}"
                                    )
                                with col2:
                                    scatter_cmax = st.number_input(
                                        "Max value", 
                                        value=float(color_max),
                                        key=f"scatter_cmax_{color_param}"
                                    )
                                with col3:
                                    # Select colorscale
                                    scatter_colorscale = st.selectbox(
                                        "Color scale", 
                                        ["viridis", "plasma", "inferno", "magma", "cividis", 
                                         "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                                        index=0,
                                        key="scatter_colorscale"
                                    )
                                
                                # Create scatter plot with color
                                fig = px.scatter(
                                    scatter_df, 
                                    x='x_value',
                                    y='y_value',
                                    color='color_value',
                                    color_continuous_scale=scatter_colorscale,
                                    range_color=[scatter_cmin, scatter_cmax],
                                    labels={
                                        'x_value': x_param,
                                        'y_value': y_param,
                                        'color_value': color_param
                                    },
                                    title=f"{y_param} vs {x_param} (colored by {color_param})"
                                )
                            else:
                                # Create scatter plot without color parameter
                                fig = px.scatter(
                                    scatter_df, 
                                    x='x_value',
                                    y='y_value',
                                    labels={
                                        'x_value': x_param,
                                        'y_value': y_param
                                    },
                                    title=f"{y_param} vs {x_param}"
                                )
                        
                            # Update layout
                            fig.update_layout(
                                height=600,
                                xaxis=dict(title=x_param),
                                yaxis=dict(title=y_param),
                            )
                        
                            # Add option to show regression line
                            if color_param == "None" and not scatter_df.empty:
                                show_regression = st.checkbox("Show regression line", value=False)
                                if show_regression:
                                    # Add regression line
                                    x_data = scatter_df['x_value']
                                    y_data = scatter_df['y_value']
                                    
                                    # Remove NaN values
                                    mask = ~np.isnan(x_data) & ~np.isnan(y_data)
                                    x_data = x_data[mask]
                                    y_data = y_data[mask]
                                    
                                    if len(x_data) > 1:  # Need at least 2 points for regression
                                        # Calculate regression line
                                        slope, intercept = np.polyfit(x_data, y_data, 1)
                                        line_x = np.array([min(x_data), max(x_data)])
                                        line_y = slope * line_x + intercept
                                        
                                        # Add to plot
                                        fig.add_trace(go.Scatter(
                                            x=line_x, 
                                            y=line_y, 
                                            mode='lines', 
                                            name=f'y = {slope:.3f}x + {intercept:.3f}',
                                            line=dict(color='red', width=2, dash='dash')
                                        ))
                                        
                                        # Add R² value
                                        correlation = np.corrcoef(x_data, y_data)[0, 1]
                                        r_squared = correlation**2
                                        st.info(f"Regression: y = {slope:.4f}x + {intercept:.4f}, R² = {r_squared:.4f}")
                        
                            # Show scatter plot
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Add 3D visualization
                        st.subheader("3D Surface Plot")

                        # Select parameter for 3D visualization
                        surface_param = st.selectbox("Parameter for 3D visualization", map_params, key="surface_param")

                        # Create 3D surface plot
                        surface_data = st.session_state.map_results[surface_param]

                        # Add option to control downsampling
                        with st.expander("3D Plot Settings", expanded=True):
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Make downsampling optional with a checkbox
                                use_downsampling = st.checkbox("Enable downsampling for large datasets", value=True,
                                                            help="Disable to show full resolution (may be slow)")
                            
                            with col2:
                                # Allow user to adjust max points if downsampling is enabled
                                if use_downsampling:
                                    max_points_3d = st.slider("Maximum points for 3D plot", 
                                                            min_value=1000, 
                                                            max_value=50000, 
                                                            value=10000,
                                                            step=1000,
                                                            help="Higher values show more detail but may be slower")
                                else:
                                    max_points_3d = float('inf')  # No limit if downsampling is disabled

                        # Apply downsampling only if enabled and needed
                        total_points = surface_data.size

                        if use_downsampling and total_points > max_points_3d:
                            st.warning(f"Large dataset detected ({total_points} points). Downsampling for 3D visualization.")
                            # Calculate downsample factor
                            downsample_factor = int(np.ceil(np.sqrt(total_points / max_points_3d)))
                            # Downsample the data
                            surface_data = surface_data.iloc[::downsample_factor, ::downsample_factor]
                            st.info(f"Downsampled by factor {downsample_factor} to {surface_data.size} points")
                        else:
                            if total_points > 50000 and not use_downsampling:
                                st.warning(f"Rendering very large dataset ({total_points} points) without downsampling. This may be slow.")

                        # Create x and y coordinates
                        x = np.array(surface_data.columns)
                        y = np.array(surface_data.index)
                        z = surface_data.values

                        # Add colorbar controls for the 3D surface plot
                        st.write("Colorbar Range for 3D Surface Plot:")
                        surface_min = np.nanmin(surface_data.values)
                        surface_max = np.nanmax(surface_data.values)

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            surface_cmin = st.number_input(
                                "Min value", 
                                value=float(surface_min),
                                key=f"surface_cmin_{surface_param}"
                            )
                        with col2:
                            surface_cmax = st.number_input(
                                "Max value", 
                                value=float(surface_max),
                                key=f"surface_cmax_{surface_param}"
                            )
                        with col3:
                            # Select colorscale for the 3D plot
                            surface_colorscale = st.selectbox(
                                "Color scale for 3D plot", 
                                ["viridis", "plasma", "inferno", "magma", "cividis", 
                                "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                                index=0,
                                key="surface_colorscale"
                            )

                        # NEW: Add axis range controls for the 3D plot
                        st.subheader("3D Plot Axis Controls")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            x_min = st.number_input("X axis min", value=float(np.min(x)), key=f"x_min_{surface_param}")
                            x_max = st.number_input("X axis max", value=float(np.max(x)), key=f"x_max_{surface_param}")
                        with col2:
                            y_min = st.number_input("Y axis min", value=float(np.min(y)), key=f"y_min_{surface_param}")
                            y_max = st.number_input("Y axis max", value=float(np.max(y)), key=f"y_max_{surface_param}")
                            
                        col1, col2 = st.columns(2)
                        with col1:
                            z_min = st.number_input("Z axis min", value=float(surface_cmin), key=f"z_min_{surface_param}")
                            z_max = st.number_input("Z axis max", value=float(surface_cmax), key=f"z_max_{surface_param}")
                        with col2:
                            auto_range_z = st.checkbox("Auto-range Z axis", value=True, key=f"auto_z_{surface_param}")
                        
                        # Create the figure with colorscale settings and explicit axis ranges
                        fig = go.Figure(data=[go.Surface(
                            z=z, 
                            x=x, 
                            y=y,
                            colorscale=surface_colorscale,
                            cmin=surface_cmin,
                            cmax=surface_cmax,
                            colorbar=dict(
                                title=surface_param,
                                thickness=25,
                                len=0.75,
                                y=0.5,
                                yanchor="middle",
                                x=1.02,
                                xanchor="left"
                            )
                        )])

                        # Update layout with explicit axis ranges
                        fig.update_layout(
                            title=f"3D Surface Plot of {surface_param}",
                            scene=dict(
                                xaxis=dict(
                                    title="X Position",
                                    range=[x_min, x_max]
                                ),
                                yaxis=dict(
                                    title="Y Position",
                                    range=[y_min, y_max]
                                ),
                                zaxis=dict(
                                    title=surface_param,
                                    range=[z_min, z_max] if not auto_range_z else None
                                ),
                                aspectratio=dict(x=1, y=1, z=0.8),
                            ),
                            margin=dict(l=0, r=0, b=0, t=30),
                            height=700
                        )

                        # Add camera controls for better viewing angles
                        st.write("3D View Controls:")
                        eye_x = st.slider("Camera X", -2.5, 2.5, 1.25, 0.05, key=f"eye_x_{surface_param}")
                        eye_y = st.slider("Camera Y", -2.5, 2.5, 1.25, 0.05, key=f"eye_y_{surface_param}")
                        eye_z = st.slider("Camera Z", 0.1, 2.5, 0.5, 0.05, key=f"eye_z_{surface_param}")

                        # Update camera position
                        fig.update_layout(
                            scene_camera=dict(
                                eye=dict(x=eye_x, y=eye_y, z=eye_z)
                            )
                        )

                        # Show 3D plot
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Add ability to export data
                        st.subheader("Export Results")
                        
                        export_format = st.selectbox(
                            "Export Format", 
                            ["CSV", "Excel"],
                            key="export_format"
                        )
                        
                        if st.button("Export Map Results"):
                            # Create a combined dataframe for export
                            export_data = pd.DataFrame()
                            
                            # Get coordinates
                            map_data = st.session_state.map_results[list(st.session_state.map_results.keys())[0]]
                            y_coords, x_coords = np.meshgrid(map_data.index, map_data.columns, indexing='ij')
                            
                            # Flatten coordinates
                            x_flat = x_coords.flatten()
                            y_flat = y_coords.flatten()
                            
                            # Create basic dataframe with coordinates
                            export_data['x'] = x_flat
                            export_data['y'] = y_flat
                            
                            # Add all map parameters
                            for param in st.session_state.map_results.keys():
                                values = st.session_state.map_results[param].values.flatten()
                                export_data[param] = values
                            
                            # Create a download link
                            if export_format == "CSV":
                                csv = export_data.to_csv(index=False)
                                b64 = base64.b64encode(csv.encode()).decode()
                                href = f'<a href="data:file/csv;base64,{b64}" download="raman_map_results.csv">Download CSV File</a>'
                                st.markdown(href, unsafe_allow_html=True)
                            else:  # Excel
                                output = BytesIO()
                                with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
                                    export_data.to_excel(writer, sheet_name='Map Results', index=False)
                                    
                                    # Add a summary sheet
                                    summary_data = []
                                    for param in st.session_state.map_results.keys():
                                        param_data = st.session_state.map_results[param].values.flatten()
                                        param_data = param_data[~np.isnan(param_data)]  # Remove NaN values
                                        
                                        if len(param_data) > 0:
                                            summary_data.append({
                                                'Parameter': param,
                                                'Mean': np.mean(param_data),
                                                'Median': np.median(param_data),
                                                'Min': np.min(param_data),
                                                'Max': np.max(param_data),
                                                'Std Dev': np.std(param_data)
                                            })
                                    
                                    summary_df = pd.DataFrame(summary_data)
                                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                                    
                                # Create download link
                                b64 = base64.b64encode(output.getvalue()).decode()
                                href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="raman_map_results.xlsx">Download Excel File</a>'
                                st.markdown(href, unsafe_allow_html=True)
                    else:
                        st.info("Please fit peaks in the 'Peak Fitting' tab and apply the fit to the map.")
                
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
                st.exception(e)
    else:
        st.info("Please upload a Raman spectra file to start analysis.")

if __name__ == "__main__":
    main()