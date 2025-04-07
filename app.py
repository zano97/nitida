import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths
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
from io import BytesIO
import base64
import urllib.parse
from scipy.signal import argrelextrema
from scipy.sparse import csc_matrix, eye, diags
from scipy.sparse.linalg import spsolve
from scipy.interpolate import splrep, splev
from scipy.ndimage import minimum_filter1d

# Add lmfit to imports - gracefully handle if not installed
try:
    from lmfit import Model, Parameters, CompositeModel
    LMFIT_AVAILABLE = True
except ImportError:
    LMFIT_AVAILABLE = False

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
st.set_page_config(page_title="Advanced Raman Spectra Analysis", layout="wide")

# -------------------- Background Subtraction Functions --------------------

def polynomial_background(x: np.ndarray, y: np.ndarray, degree: int = 3, 
                        exclude_regions: List[Tuple[float, float]] = None) -> np.ndarray:
    """
    Fit a polynomial background to a spectrum.
    
    Args:
        x: Raman shift values
        y: Intensity values
        degree: Polynomial degree
        exclude_regions: List of (min, max) tuples defining regions to exclude from the fit
        
    Returns:
        Background values with same shape as input x
    """
    # Create a mask for excluded regions
    if exclude_regions:
        mask = np.ones_like(x, dtype=bool)
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            mask = mask & ~region_mask
        
        # Use only non-excluded points for fitting
        x_fit = x[mask]
        y_fit = y[mask]
        
        if len(x_fit) < degree + 1:
            # Not enough points for fitting after exclusion, fall back to using all points
            x_fit = x
            y_fit = y
    else:
        x_fit = x
        y_fit = y
    
    # Normalize x to [0, 1] for better numerical stability
    x_min, x_max = x_fit.min(), x_fit.max()
    x_fit_norm = (x_fit - x_min) / (x_max - x_min)
    
    # Fit polynomial
    coeffs = np.polyfit(x_fit_norm, y_fit, degree)
    
    # Evaluate polynomial for all x
    x_all_norm = (x - x_min) / (x_max - x_min)
    background = np.polyval(coeffs, x_all_norm)
    
    return background

def arPLS_background(y: np.ndarray, lambda_val: float = 1000, ratio: float = 0.001, 
                    iterations: int = 10, x: np.ndarray = None, 
                    exclude_regions: List[Tuple[float, float]] = None) -> np.ndarray:
    """
    Asymmetrically reweighted Penalized Least Squares for background estimation.
    
    Args:
        y: Intensity values
        lambda_val: Smoothness parameter (larger gives smoother background)
        ratio: Asymmetry parameter (smaller gives more asymmetry)
        iterations: Number of iterations
        x: Raman shift values (needed for region exclusion)
        exclude_regions: List of (min, max) tuples defining regions to exclude
        
    Returns:
        Background values with same shape as input y
    """
    m = len(y)
    
    # Initialize weights
    w = np.ones(m)
    
    # Apply excluded regions to weights if provided
    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            w[region_mask] = 0.0  # Zero weight for excluded regions
    
    # Identity and difference matrices
    E = eye(m, format='csc')
    D = diags([1, -2, 1], [0, -1, -2], shape=(m, m)).tocsc()
    
    # Main loop
    for i in range(iterations):
        # Solve the least squares equation
        W = diags(w, 0, shape=(m, m)).tocsc()
        C = W + lambda_val * D.T @ D
        z = spsolve(C, w * y)
        
        # Calculate weights for next iteration
        d = y - z
        # Only negative residuals are penalized
        dn = d[(d < 0) & (w > 0)]  # Only consider non-excluded points
        if len(dn) > 0:
            thresh = ratio * np.abs(dn).mean()
            new_w = np.exp(-np.abs(d) / thresh)
            new_w[d >= 0] = 1.0
            # Maintain zero weights for excluded regions
            if exclude_regions and x is not None:
                for region_min, region_max in exclude_regions:
                    region_mask = (x >= region_min) & (x <= region_max)
                    new_w[region_mask] = 0.0
            w = new_w
        else:
            break
            
    return z

def rolling_ball_background(y: np.ndarray, window_size: int = 50, iterations: int = 3,
                          x: np.ndarray = None, 
                          exclude_regions: List[Tuple[float, float]] = None) -> np.ndarray:
    """
    Rolling ball algorithm for background estimation.
    
    Args:
        y: Intensity values
        window_size: Size of the window for minimum filter
        iterations: Number of iterations
        x: Raman shift values (needed for region exclusion)
        exclude_regions: List of (min, max) tuples defining regions to exclude
        
    Returns:
        Background values with same shape as input y
    """
    # Create a copy of the input for processing
    temp_y = y.copy()
    
    # If regions are to be excluded, replace them with interpolated values
    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            if np.any(region_mask):
                # Find indices just outside the excluded region
                left_idx = np.where(region_mask)[0][0] - 1 if np.where(region_mask)[0][0] > 0 else 0
                right_idx = np.where(region_mask)[0][-1] + 1 if np.where(region_mask)[0][-1] < len(y) - 1 else len(y) - 1
                
                # Simple linear interpolation across the excluded region
                if left_idx < right_idx:
                    left_val = y[left_idx]
                    right_val = y[right_idx]
                    interp_vals = np.linspace(left_val, right_val, np.sum(region_mask))
                    temp_y[region_mask] = interp_vals
    
    # Apply minimum filter iteratively
    background = temp_y.copy()
    for _ in range(iterations):
        background = minimum_filter1d(background, size=window_size)
    
    return background

def rubberband_background(x: np.ndarray, y: np.ndarray, num_points: int = 100,
                        exclude_regions: List[Tuple[float, float]] = None) -> np.ndarray:
    """
    Rubberband method for background estimation.
    
    Args:
        x: Raman shift values
        y: Intensity values
        num_points: Number of points for the interpolation
        exclude_regions: List of (min, max) tuples defining regions to exclude
        
    Returns:
        Background values with same shape as input x
    """
    # Create a mask for excluded regions
    if exclude_regions:
        mask = np.ones_like(x, dtype=bool)
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            mask = mask & ~region_mask
        
        # Use only non-excluded points for convex hull
        x_hull = x[mask]
        y_hull = y[mask]
        
        if len(x_hull) < 3:  # Need at least 3 points for convex hull
            # Not enough points after exclusion, fall back to using all points
            x_hull = x
            y_hull = y
    else:
        x_hull = x
        y_hull = y
    
    # Find convex hull of the spectrum
    hull_indices = []
    
    # Add the first and last points
    hull_indices.append(0)
    
    # Calculate negative convex hull
    points = np.column_stack((x_hull, -y_hull))
    from scipy.spatial import ConvexHull
    try:
        hull = ConvexHull(points)
        # Map hull vertices back to original indices
        if exclude_regions:
            # Convert hull vertices indices to original data indices
            hull_points = points[hull.vertices]
            
            # Find corresponding indices in original x,y arrays
            orig_hull_indices = []
            for point in hull_points:
                # Find the index in the original array
                dists = np.sqrt((x - point[0])**2 + (-y - point[1])**2)
                orig_hull_indices.append(np.argmin(dists))
            
            hull_indices.extend(orig_hull_indices)
        else:
            hull_indices.extend(hull.vertices)
    except:
        # If convex hull fails, use a simple approach
        # Add a few points from different regions
        step = max(1, len(x) // 10)
        hull_indices.extend(list(range(0, len(x), step)))
    
    # Sort indices and ensure the last point is included
    hull_indices = sorted(set(hull_indices))
    if len(x) - 1 not in hull_indices:
        hull_indices.append(len(x) - 1)
    
    # Extract the hull points
    hull_x = x[hull_indices]
    hull_y = y[hull_indices]
    
    # Create a B-spline through the hull points
    spline = splrep(hull_x, hull_y, k=3 if len(hull_indices) > 3 else 1)
    background = splev(x, spline)
    
    return background

def SNIP_background(y: np.ndarray, iterations: int = 100, 
                  smoothing: bool = True, window_size: int = 5,
                  x: np.ndarray = None,
                  exclude_regions: List[Tuple[float, float]] = None) -> np.ndarray:
    """
    Statistics-sensitive Non-linear Iterative Peak-clipping (SNIP) algorithm.
    
    Args:
        y: Intensity values
        iterations: Number of iterations
        smoothing: Whether to apply a smoothing window after SNIP
        window_size: Size of the smoothing window
        x: Raman shift values (needed for region exclusion)
        exclude_regions: List of (min, max) tuples defining regions to exclude
        
    Returns:
        Background values with same shape as input y
    """
    # Create a copy to work with
    temp_y = y.copy()
    
    # If regions are to be excluded, replace them with interpolated values
    if exclude_regions and x is not None:
        for region_min, region_max in exclude_regions:
            region_mask = (x >= region_min) & (x <= region_max)
            if np.any(region_mask):
                # Find indices just outside the excluded region
                region_indices = np.where(region_mask)[0]
                if len(region_indices) > 0:
                    left_idx = region_indices[0] - 1 if region_indices[0] > 0 else 0
                    right_idx = region_indices[-1] + 1 if region_indices[-1] < len(y) - 1 else len(y) - 1
                    
                    # Simple linear interpolation across the excluded region
                    if left_idx < right_idx:
                        left_val = y[left_idx]
                        right_val = y[right_idx]
                        interp_vals = np.linspace(left_val, right_val, len(region_indices))
                        temp_y[region_mask] = interp_vals
    
    background = temp_y.copy()
    
    # Iterative peak clipping
    for i in range(1, iterations + 1):
        window = i
        for j in range(window, len(background) - window):
            # Skip processing if in excluded region and use interpolated value
            if exclude_regions and x is not None:
                in_excluded_region = False
                for region_min, region_max in exclude_regions:
                    if region_min <= x[j] <= region_max:
                        in_excluded_region = True
                        break
                if in_excluded_region:
                    continue
            
            # Calculate average of left and right neighbors at distance window
            avg_neighbors = (background[j - window] + background[j + window]) / 2.0
            # If current value is above the average, replace it
            if background[j] > avg_neighbors:
                background[j] = avg_neighbors
    
    # Apply optional smoothing
    if smoothing and window_size > 1:
        smoothed = np.zeros_like(background)
        for i in range(len(background)):
            # Skip smoothing for excluded regions
            if exclude_regions and x is not None:
                in_excluded_region = False
                for region_min, region_max in exclude_regions:
                    if region_min <= x[i] <= region_max:
                        in_excluded_region = True
                        break
                if in_excluded_region:
                    smoothed[i] = background[i]
                    continue
            
            # Define window boundaries
            start = max(0, i - window_size // 2)
            end = min(len(background), i + window_size // 2 + 1)
            
            # Filter out excluded regions from the smoothing window
            if exclude_regions and x is not None:
                window_indices = np.arange(start, end)
                window_mask = np.ones(len(window_indices), dtype=bool)
                for region_min, region_max in exclude_regions:
                    for idx, j in enumerate(window_indices):
                        if j < len(x) and region_min <= x[j] <= region_max:
                            window_mask[idx] = False
                
                if np.any(window_mask):
                    window_values = background[window_indices[window_mask]]
                    smoothed[i] = np.mean(window_values)
                else:
                    smoothed[i] = background[i]
            else:
                # Calculate average in window (standard case)
                smoothed[i] = np.mean(background[start:end])
        
        background = smoothed
    
    return background

def subtract_background(raman_shift: np.ndarray, intensity: np.ndarray, 
                       method: str = 'polynomial', 
                       exclude_regions: List[Tuple[float, float]] = None,
                       **params) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subtract background from a spectrum using the specified method.
    
    Args:
        raman_shift: Raman shift values
        intensity: Intensity values
        method: Background estimation method
        exclude_regions: List of (min, max) tuples defining regions to exclude from background calculation
        params: Parameters for the background method
        
    Returns:
        Tuple of (background, background-subtracted intensity)
    """
    # Estimate background based on selected method
    if method == 'polynomial':
        degree = params.get('degree', 3)
        background = polynomial_background(raman_shift, intensity, degree, exclude_regions)
    elif method == 'arPLS':
        lambda_val = params.get('lambda_val', 1000)
        ratio = params.get('ratio', 0.001)
        iterations = params.get('iterations', 10)
        background = arPLS_background(intensity, lambda_val, ratio, iterations, raman_shift, exclude_regions)
    elif method == 'rolling_ball':
        window_size = params.get('window_size', 50)
        iterations = params.get('iterations', 3)
        background = rolling_ball_background(intensity, window_size, iterations, raman_shift, exclude_regions)
    elif method == 'rubberband':
        num_points = params.get('num_points', 100)
        background = rubberband_background(raman_shift, intensity, num_points, exclude_regions)
    elif method == 'SNIP':
        iterations = params.get('iterations', 100)
        smoothing = params.get('smoothing', True)
        window_size = params.get('window_size', 5)
        background = SNIP_background(intensity, iterations, smoothing, window_size, raman_shift, exclude_regions)
    else:
        # Default to no background subtraction
        background = np.zeros_like(intensity)
    
    # Subtract background from intensity
    subtracted = intensity - background
    
    # Ensure no negative values if specified
    if params.get('non_negative', True):
        subtracted = np.maximum(subtracted, 0)
    
    return background, subtracted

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
    median = np.median(intensity)
    diff = np.abs(intensity - median)
    mad = np.median(diff) if np.median(diff) != 0 else 1.0
    modified_z_score = 0.6745 * diff / mad
    mask = modified_z_score < threshold
    return raman_shift[mask], intensity[mask]

def detect_peaks(raman_shift: np.ndarray, intensity: np.ndarray, 
                prominence: float = 0.1, width: int = 3,
                adaptive: bool = True, snr_threshold: float = 3.0) -> List[Dict[str, float]]:
    """Detect peaks in a Raman spectrum with improved sensitivity.
    
    Args:
        raman_shift: Raman shift values
        intensity: Intensity values
        prominence: Minimum peak prominence (0-1 scale)
        width: Minimum peak width in data points
        adaptive: Whether to use adaptive prominence based on signal-to-noise ratio
        snr_threshold: Signal-to-noise ratio threshold for adaptive mode
        
    Returns:
        List of peaks with position, height, and width
    """
    # Normalize intensity to 0-1 scale for prominence calculation
    intensity_range = np.max(intensity) - np.min(intensity)
    if intensity_range == 0:
        return []
    
    norm_intensity = (intensity - np.min(intensity)) / intensity_range
    
    # Calculate noise level for adaptive prominence
    if adaptive:
        # Estimate noise level using median absolute deviation
        diff = np.diff(norm_intensity)
        noise_level = np.median(np.abs(diff - np.median(diff))) * 1.4826  # Factor for normal distribution
        
        # Adjust prominence based on noise level
        adaptive_prominence = max(prominence, noise_level * snr_threshold)
        
        # Use lower prominence for low SNR spectra, higher for high SNR
        if noise_level > 0.05:  # Noisy spectrum
            width = max(2, width - 1)  # Reduce width requirement for noisy data
            adaptive_prominence = min(adaptive_prominence, 0.05)  # Cap prominence at 0.05 for noisy data
        else:  # Clean spectrum
            adaptive_prominence = min(adaptive_prominence, prominence)  # Use standard prominence for clean data
            
        prominence = adaptive_prominence
    
    # Multi-scale peak detection approach
    all_peaks = []
    width_values = [width, max(2, width-1), width+1]  # Try different width values
    prominence_values = [prominence, prominence*0.75, prominence*0.5]  # Try different prominence values
    
    for w, p in zip(width_values, prominence_values):
        # Find peaks with current settings
        peak_indices, properties = find_peaks(norm_intensity, prominence=p, width=w)
        
        # Add to the set of detected peaks
        for i, idx in enumerate(peak_indices):
            pos = raman_shift[idx]
            height = intensity[idx]
            
            # Check if this is a new peak or a duplicate
            if not any(abs(pos - existing_peak['position']) < 5.0 for existing_peak in all_peaks):
                # Estimate width
                width_val = 5.0  # Default width
                try:
                    # Get width in indices
                    width_indices = peak_widths(norm_intensity, [idx], rel_height=0.5)[0][0]
                    # Convert to cm-1 (approximate)
                    points_per_cm = len(raman_shift) / (raman_shift[-1] - raman_shift[0])
                    width_val = width_indices / points_per_cm
                except:
                    pass
                
                all_peaks.append({
                    'position': pos,
                    'height': height,
                    'width': width_val
                })
    
    # Sort peaks by height (most prominent first)
    all_peaks = sorted(all_peaks, key=lambda x: x['height'], reverse=True)
    
    return all_peaks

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

# -------------------- lmfit Integration --------------------

# Define lmfit lorentzian model function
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
        params.add(f'{prefix}center', value=1000 + (i-1)*100, min=0)  # More spacing between peaks
        params.add(f'{prefix}sigma', value=5.0, min=0.1, max=100)
        params.add(f'{prefix}baseline', value=0, min=0)
        
        # Add this peak to the composite model
        model = model + peak_model
    
    # Add a global baseline parameter
    params.add('global_baseline', value=0, min=0)
    
    return model, params

def initialize_lmfit_params(params, raman_shift, intensity, literature_peaks=None, shift_range=None):
    """Initialize lmfit Parameters object with better starting values and multiple attempts if needed.
    
    Args:
        params: lmfit Parameters object
        raman_shift: Raman shift values
        intensity: Intensity values
        literature_peaks: Optional list of peaks from literature
        shift_range: Optional range of Raman shifts to consider
        
    Returns:
        Initialized Parameters object
    """
    # First detect peaks in the actual spectrum with improved sensitivity
    detected_peaks = detect_peaks(raman_shift, intensity, prominence=0.05, adaptive=True)
    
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
    if len(detected_peaks) >= num_peaks:
        strategy1 = params.copy()
        for i in range(1, num_peaks + 1):
            peak = detected_peaks[i-1]
            strategy1[f'p{i}_amplitude'].value = peak['height']
            strategy1[f'p{i}_center'].value = peak['position']
            strategy1[f'p{i}_sigma'].value = peak['width'] / 2
            strategy1[f'p{i}_baseline'].value = 0
        strategies.append(("detected_peaks", strategy1))
    
    # Strategy 2: Use literature peaks if available
    if filtered_lit_peaks and len(filtered_lit_peaks) >= num_peaks:
        strategy2 = params.copy()
        for i in range(1, num_peaks + 1):
            peak = filtered_lit_peaks[i-1]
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
            if i-1 < len(filtered_lit_peaks):
                lit_peak = filtered_lit_peaks[i-1]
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
            elif i-1 < len(detected_peaks):
                # Use remaining detected peaks if we have more than literature peaks
                dp = detected_peaks[i-1]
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
            max_idx = sorted(maxima_indices, key=lambda idx: intensity[idx], reverse=True)[i-1]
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

def convert_lmfit_result_to_popt(result, num_peaks):
    """Convert lmfit result to popt array format for compatibility with existing code."""
    popt = []
    
    # Extract parameters for each peak
    for i in range(1, num_peaks + 1):
        prefix = f'p{i}_'
        popt.extend([
            result.params[f'{prefix}amplitude'].value,
            result.params[f'{prefix}center'].value,
            result.params[f'{prefix}sigma'].value,
            result.params[f'{prefix}baseline'].value
        ])
    
    # Add global baseline
    if 'global_baseline' in result.params:
        popt.append(result.params['global_baseline'].value)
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
        idx = (i-1) * 4
        params.add(f'p{i}_amplitude', value=popt[idx], min=0)
        params.add(f'p{i}_center', value=popt[idx + 1], min=0)
        params.add(f'p{i}_sigma', value=popt[idx + 2], min=0.1, max=100)
        params.add(f'p{i}_baseline', value=popt[idx + 3], min=0)
    
    # Add global baseline
    params.add('global_baseline', value=popt[-1], min=0)
    
    return params

# lmfit-based version of fit_multi_peaks
def fit_multi_peaks_lmfit(raman_shift, intensity, initial_params, num_peaks, max_attempts=3):
    """Fit multiple Lorentzian peaks to a spectrum using lmfit with better error handling and multiple attempts.
    
    Args:
        raman_shift: Raman shift values
        intensity: Intensity values
        initial_params: Initial parameters for fitting
        num_peaks: Number of peaks to fit
        max_attempts: Maximum number of fitting attempts with different strategies
        
    Returns:
        Tuple of (optimized parameters array, fit information)
    """
    try:
        # Calculate expected parameters
        expected_params = num_peaks * 4 + 1
        
        # Ensure we have the right number of parameters
        if len(initial_params) < expected_params:
            st.info(f"Padding parameters: {len(initial_params)} → {expected_params}")
            # Pad the initial parameters if needed
            initial_params = np.pad(initial_params, 
                                  (0, expected_params - len(initial_params)), 
                                  'constant', 
                                  constant_values=(0,))
        elif len(initial_params) > expected_params:
            st.info(f"Trimming parameters: {len(initial_params)} → {expected_params}")
            # Trim excess parameters
            initial_params = initial_params[:expected_params]
        
        # Create the model with the correct number of peaks
        model, default_params = create_lmfit_model(num_peaks)
        
        # Convert initial_params to lmfit Parameters and initialize
        user_params = convert_popt_to_lmfit_params(initial_params, num_peaks)
        
        # Enhanced parameter initialization
        user_params = initialize_lmfit_params(user_params, raman_shift, intensity)
        
        # Detect expected peaks to validate results later
        expected_peaks = detect_peaks(raman_shift, intensity, prominence=0.05, adaptive=True)
        
        # Sort expected peaks by position for easier comparison
        expected_peaks.sort(key=lambda p: p['position'])
        
        # Try different fitting methods and strategies
        methods = ['leastsq', 'least_squares', 'nelder', 'powell']
        best_result = None
        best_score = float('inf')
        attempts = 0
        
        # Main fitting loop - try different methods and initializations
        for method in methods:
            if attempts >= max_attempts:
                break
                
            try:
                # Attempt fit with current method
                result = model.fit(intensity, user_params, x=raman_shift, method=method,
                                 max_nfev=2000, nan_policy='omit')
                attempts += 1
                
                if result.success:
                    # Convert result to easily comparable format
                    fitted_popt = convert_lmfit_result_to_popt(result, num_peaks)
                    
                    # Extract peak positions from result
                    fitted_peaks = []
                    for i in range(num_peaks):
                        if 4*i+1 < len(fitted_popt):
                            pos = fitted_popt[4*i+1]
                            amp = fitted_popt[4*i]
                            width = fitted_popt[4*i+2]
                            
                            # Only consider significant peaks
                            if amp > np.max(intensity) * 0.05:
                                fitted_peaks.append({
                                    'position': pos,
                                    'amplitude': amp,
                                    'width': width
                                })
                    
                    # Compare fitted peaks with expected peaks
                    missing_peaks = 0
                    for exp_peak in expected_peaks:
                        if not any(abs(exp_peak['position'] - fit_peak['position']) < 10.0 
                                  for fit_peak in fitted_peaks):
                            missing_peaks += 1
                    
                    # Calculate a score (lower is better)
                    score = result.redchi + missing_peaks * 10
                    
                    # Keep track of best result
                    if score < best_score:
                        best_score = score
                        best_result = result
                    
                    # If we found all expected peaks (or most of them), we can stop
                    if missing_peaks <= 1 and result.redchi < 2.0:
                        break
                        
                # If this method failed, try with a different initialization
                if attempts < max_attempts and (not result.success or result.redchi > 10):
                    # Try increasing peak amplitudes if they're too small
                    for i in range(1, num_peaks + 1):
                        prefix = f'p{i}_'
                        current_amp = user_params[f'{prefix}amplitude'].value
                        if current_amp < np.max(intensity) * 0.1:
                            user_params[f'{prefix}amplitude'].value = np.max(intensity) * 0.3
                    
                    # Also try widening peaks slightly for better detection
                    for i in range(1, num_peaks + 1):
                        prefix = f'p{i}_'
                        current_sigma = user_params[f'{prefix}sigma'].value
                        if current_sigma < 2.0:
                            user_params[f'{prefix}sigma'].value = 5.0
                            
            except Exception as method_error:
                st.warning(f"Method {method} failed: {method_error}")
                continue
        
        if best_result is None:
            st.error("All fitting methods failed")
            # Fall back to the initial parameters
            return initial_params, {'peaks': [], 'baseline': 0, 'stats': {'success': False}}
        
        # Convert result back to popt format
        popt = convert_lmfit_result_to_popt(best_result, num_peaks)
        
        # Check for "orphaned" peaks (no match in expected peaks)
        fitted_peak_positions = []
        for i in range(num_peaks):
            fitted_pos = popt[i*4+1]
            fitted_amp = popt[i*4]
            
            # Only consider significant peaks
            if fitted_amp > np.max(intensity) * 0.05:
                fitted_peak_positions.append(fitted_pos)
        
        # Check if we're missing any major expected peaks
        recovered_peaks = False
        for exp_peak in expected_peaks[:min(num_peaks, len(expected_peaks))]:
            if not any(abs(exp_peak['position'] - fitted_pos) < 10.0 for fitted_pos in fitted_peak_positions):
                # Found a missing expected peak - try to recover it
                for i in range(num_peaks):
                    fitted_amp = popt[i*4]
                    fitted_pos = popt[i*4+1]
                    
                    # If this fitted peak is insignificant or duplicated, replace it
                    if fitted_amp < np.max(intensity) * 0.05 or any(
                        j != i and abs(fitted_pos - popt[j*4+1]) < 5.0 
                        for j in range(num_peaks)
                    ):
                        popt[i*4] = exp_peak['height']
                        popt[i*4+1] = exp_peak['position']
                        popt[i*4+2] = exp_peak['width'] / 2
                        recovered_peaks = True
                        break
        
        # If we recovered any peaks, run one more quick fit to optimize
        if recovered_peaks:
            user_params = convert_popt_to_lmfit_params(popt, num_peaks)
            try:
                final_result = model.fit(intensity, user_params, x=raman_shift, method='leastsq',
                                      max_nfev=1000, nan_policy='omit')
                if final_result.success:
                    popt = convert_lmfit_result_to_popt(final_result, num_peaks)
                    best_result = final_result
            except:
                # If final fit fails, keep the recovered parameters
                pass
        
        # Extract peak information
        peaks = []
        for i in range(num_peaks):
            amplitude = best_result.params[f'p{i+1}_amplitude'].value
            position = best_result.params[f'p{i+1}_center'].value
            width = best_result.params[f'p{i+1}_sigma'].value
            fwhm = 2 * abs(width)
            
            peaks.append({
                'amplitude': amplitude,
                'position': position,
                'width': width,
                'fwhm': fwhm
            })
        
        # Get global baseline
        baseline = best_result.params['global_baseline'].value if 'global_baseline' in best_result.params else 0.0
        
        # Calculate fit statistics
        fit_stats = {
            'nfev': best_result.nfev,
            'chisqr': best_result.chisqr,
            'redchi': best_result.redchi,
            'aic': best_result.aic,
            'bic': best_result.bic,
            'success': best_result.success,
            'missing_peaks': len(expected_peaks) - len(fitted_peak_positions) 
                             if len(expected_peaks) > len(fitted_peak_positions) else 0
        }
        
        return popt, {'peaks': peaks, 'baseline': baseline, 'stats': fit_stats}
    
    except Exception as e:
        st.error(f"Fitting error: {e}")
        # Create a sensible fallback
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
        
        return fallback_popt, {'peaks': [], 'baseline': np.min(intensity), 'stats': {'success': False}}



# Enhanced version of analyze_multi_peak_map using lmfit
def analyze_multi_peak_map_lmfit(data, peak_params, num_peaks, _progress_callback=None, use_reference_point=True, 
                                background_params=None, excluded_regions=None):
    """Analyze a map using multi-peak fitting with lmfit and adaptive reference points.
    
    Args:
        data: DataFrame with Raman map data
        peak_params: Initial parameters for fitting
        num_peaks: Number of peaks to fit
        _progress_callback: Optional callback function for progress updates
        use_reference_point: Whether to use reference point for subsequent fits
        background_params: Parameters for background subtraction, if needed
        excluded_regions: List of (min, max) tuples defining regions to exclude from background calculation
        
    Returns:
        Dictionary of pivot tables with analysis results
    """
    results_list = []
    total_points = len(data.groupby(['x', 'y']))
    
    # Create the lmfit model once to reuse
    model, default_params = create_lmfit_model(num_peaks)
    
    # Make sure we have the right number of parameters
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
    
    # Convert the initial parameters to lmfit format
    initial_lmfit_params = convert_popt_to_lmfit_params(peak_params, num_peaks)
    
    # Get all (x,y) coordinates sorted by distance from center for better processing sequence
    coordinates = []
    all_coords = list(data.groupby(['x', 'y']).groups.keys())
    
    if all_coords:
        # Find center of the map
        mean_x = np.mean([x for x, y in all_coords])
        mean_y = np.mean([y for x, y in all_coords])
        
        # Sort by distance from center (helps with reference point propagation)
        coordinates = sorted(all_coords, key=lambda c: (c[0]-mean_x)**2 + (c[1]-mean_y)**2)
    
    # Reference point for parameter propagation
    reference_params = None
    reference_point = None
    
    # Process each point in the map
    for i, (x, y) in enumerate(coordinates):
        try:
            # Get spectrum at this point
            group = data[(data['x'] == x) & (data['y'] == y)]
            point_data = group.sort_values('Raman_shift')
            raman_shift = point_data['Raman_shift'].values
            intensity = point_data['Intensity'].values
            
            # Remove cosmic rays
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            # Apply background subtraction if parameters are provided
            if background_params and background_params.get('method') != 'None':
                bg_method = background_params.get('method')
                bg_params = {k: v for k, v in background_params.items() if k != 'method'}
                _, intensity = subtract_background(raman_shift, intensity, bg_method, exclude_regions=excluded_regions, **bg_params)
            
            # For the first point or if we're not using reference propagation
            if reference_params is None or not use_reference_point:
                # Create a copy of the parameters for this fit
                params = initial_lmfit_params.copy()
                
                # Initialize with improved detection
                params = initialize_lmfit_params(params, raman_shift, intensity)
            else:
                # Use parameters from nearby reference point
                params = reference_params.copy()
                
                # Adjust positions by a small amount to account for potential shifts
                # between spectra at different map positions
                for j in range(1, num_peaks + 1):
                    prefix = f'p{j}_'
                    # Allow position to vary a bit from the reference
                    params[f'{prefix}center'].vary = True
                    # Adjust amplitude based on intensity differences between points
                    ref_max = reference_max_intensity
                    current_max = np.max(intensity) - np.min(intensity)
                    if ref_max > 0 and current_max > 0:
                        scale_factor = current_max / ref_max
                        params[f'{prefix}amplitude'].value *= scale_factor
            
            # Ensure all parameters exist
            for name in model.param_names:
                if name not in params:
                    params.add(name, value=default_params[name].value, 
                              min=default_params[name].min, 
                              max=default_params[name].max)
            
            # Fit the peaks using lmfit with multiple attempts
            try:
                # Try our improved fitting function
                popt, fit_info = fit_multi_peaks_lmfit(raman_shift, intensity, 
                                                     convert_lmfit_result_to_popt(params, num_peaks), 
                                                     num_peaks, max_attempts=2)
                
                # If the fit was successful and looks good, use it as reference for nearby points
                if fit_info.get('stats', {}).get('success', False) and \
                   fit_info.get('stats', {}).get('redchi', float('inf')) < 5.0:
                    reference_params = convert_popt_to_lmfit_params(popt, num_peaks)
                    reference_point = (x, y)
                    reference_max_intensity = np.max(intensity) - np.min(intensity)
                
                # Convert back to result format for compatibility
                result = model.fit(intensity, params, x=raman_shift, method='leastsq')
                for j in range(num_peaks):
                    prefix = f'p{j+1}_'
                    result.params[f'{prefix}amplitude'].value = popt[j*4]
                    result.params[f'{prefix}center'].value = popt[j*4+1]
                    result.params[f'{prefix}sigma'].value = popt[j*4+2]
                    result.params[f'{prefix}baseline'].value = popt[j*4+3]
                if 'global_baseline' in result.params:
                    result.params['global_baseline'].value = popt[-1]
                
            except Exception as fit_error:
                st.warning(f"Fit error at point ({x}, {y}): {fit_error}")
                # Use a simpler fit method as fallback
                result = model.fit(intensity, params, x=raman_shift, method='nelder',
                                  nan_policy='omit', max_nfev=1000)
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                prefix = f'p{j+1}_'
                amplitude = result.params[f'{prefix}amplitude'].value
                position = result.params[f'{prefix}center'].value
                width = result.params[f'{prefix}sigma'].value
                fwhm = 2 * abs(width)
                
                # Add to peak info dictionary
                peak_info[f'peak{j+1}_pos'] = position
                peak_info[f'peak{j+1}_amp'] = amplitude
                peak_info[f'peak{j+1}_fwhm'] = fwhm
            
            # Add position and ratio information
            result_dict = {'x': x, 'y': y, **peak_info}
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_prefix = f'p{j+1}_'
                        k_prefix = f'p{k+1}_'
                        j_amp = result.params[f'{j_prefix}amplitude'].value
                        k_amp = result.params[f'{k_prefix}amplitude'].value
                        if k_amp != 0:  # Avoid division by zero
                            ratio_key = f'ratio_p{j+1}_p{k+1}'
                            result_dict[ratio_key] = j_amp / k_amp  # amplitude ratio
                        else:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan
            
            # Add fit quality metrics
            result_dict['fit_redchi'] = result.redchi  # Reduced chi-square (goodness of fit)
            
            results_list.append(result_dict)
            
            # Update progress
            if _progress_callback and i % max(1, total_points // 20) == 0:
                _progress_callback(i / total_points)
                
        except Exception as e:
            # Add zero values for failed fits instead of NaNs
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = 0.0
                peak_info[f'peak{j+1}_amp'] = 0.0
                peak_info[f'peak{j+1}_fwhm'] = 0.0
            
            result_dict = {'x': x, 'y': y, **peak_info, 'fit_redchi': 0.0}
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result_dict[f'ratio_p{j+1}_p{k+1}'] = 0.0
                        
            results_list.append(result_dict)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Create pivot tables for each measurement
    pivot_tables = {}
    for col in results_df.columns:
        if col not in ['x', 'y']:
            pivot_tables[col] = results_df.pivot(index='y', columns='x', values=col)
    
    return pivot_tables


def create_scatter_data(map_results, x_param, y_param, color_param=None):
    """
    Create scatter plot data from map results with robust error handling.
    
    Args:
        map_results: Dictionary of pivot tables with analysis results
        x_param: Parameter name for x-axis
        y_param: Parameter name for y-axis
        color_param: Optional parameter name for color
        
    Returns:
        DataFrame ready for scatter plotting
    """
    if not map_results or x_param not in map_results or y_param not in map_results:
        st.error(f"Required parameters not found in map results: {x_param}, {y_param}")
        return pd.DataFrame()  # Return empty DataFrame
    
    # Get the data for the selected parameters
    x_data = map_results[x_param]
    y_data = map_results[y_param]
    
    # Create DataFrame for scatter plot
    scatter_data = []
    
    # Check if the data dimensions match
    if x_data.shape != y_data.shape:
        st.warning(f"Parameter dimensions don't match: {x_param} {x_data.shape}, {y_param} {y_data.shape}")
        # Try to proceed with intersection if possible
        common_index = x_data.index.intersection(y_data.index)
        common_columns = x_data.columns.intersection(y_data.columns)
        
        if len(common_index) == 0 or len(common_columns) == 0:
            st.error("Cannot create scatter plot: no common data points between parameters")
            return pd.DataFrame()
            
        x_data = x_data.loc[common_index, common_columns]
        y_data = y_data.loc[common_index, common_columns]
    
    # Extract color data if requested
    color_data = None
    if color_param and color_param != "None" and color_param in map_results:
        color_data = map_results[color_param]
        
        # Check if color data dimensions match
        if color_data.shape != x_data.shape:
            st.warning(f"Color parameter dimensions don't match: {color_param} {color_data.shape}")
            # Try to proceed without color if necessary
            color_data = None
    
    # Iterate through each point
    for i in range(x_data.shape[0]):
        for j in range(x_data.shape[1]):
            x_val = x_data.iloc[i, j]
            y_val = y_data.iloc[i, j]
            
            # Include all values (0s and non-NaN)
            if pd.notna(x_val) and pd.notna(y_val):
                point = {
                    'x_value': x_val,  # Use distinct names to avoid confusion
                    'y_value': y_val,
                    'point_x': x_data.columns[j],  # x coordinate in the map
                    'point_y': x_data.index[i]     # y coordinate in the map
                }
                
                # Add color if selected and available
                if color_data is not None:
                    color_val = color_data.iloc[i, j]
                    if pd.notna(color_val):
                        point['color_value'] = color_val
                    else:
                        # For color values, still exclude NaN but include 0
                        if color_val == 0:
                            point['color_value'] = 0
                        else:
                            # Skip points where color value is NaN but not 0
                            continue
                
                scatter_data.append(point)
    
    # Create DataFrame
    scatter_df = pd.DataFrame(scatter_data)
    
    # Rename columns to match expected format for plotting
    column_mapping = {
        'x_value': 'x',
        'y_value': 'y'
    }
    if 'color_value' in scatter_df.columns:
        column_mapping['color_value'] = 'color'
    
    scatter_df = scatter_df.rename(columns=column_mapping)
    
    return scatter_df



# Updated wrapper for peak map analysis
def analyze_peak_map(data, peak_params, num_peaks, progress_bar=None, use_lmfit=True, background_params=None, excluded_regions=None):
    """Wrapper function for map analysis that shows a progress bar with improved error handling."""
    def update_progress(progress):
        if progress_bar:
            progress_bar.progress(progress)
    
    with st.spinner("Processing Raman map..."):
        if progress_bar:
            progress_bar.progress(0)
        
        try:
            # Ensure background_params is properly set
            if background_params is None or background_params.get('method') == 'None':
                # Make sure we explicitly set it to None for the analysis functions
                actual_bg_params = None
            else:
                actual_bg_params = background_params
            
            if use_lmfit and LMFIT_AVAILABLE:
                results = analyze_multi_peak_map_lmfit(data, peak_params, num_peaks, 
                                                     _progress_callback=update_progress,
                                                     background_params=actual_bg_params,
                                                     excluded_regions=excluded_regions)
            else:
                results = analyze_multi_peak_map(data, peak_params, num_peaks, 
                                               _progress_callback=update_progress,
                                               background_params=actual_bg_params,
                                               excluded_regions=excluded_regions)
            
            if progress_bar:
                progress_bar.progress(1.0)
            
            # Validate results before returning
            if not results:
                st.error("Map analysis failed to produce any results")
                return {}
                
            # Check that we have valid pivot tables with data
            valid_results = {}
            for key, pivot_table in results.items():
                if not pivot_table.empty and not pivot_table.isnull().all().all():
                    valid_results[key] = pivot_table
            
            if not valid_results:
                st.warning("Map analysis produced only empty results. This may indicate fitting failures across the map.")
                # Return empty results with correct structure to avoid errors
                # Create empty pivot tables with the same structure
                x_values = sorted(data['x'].unique())
                y_values = sorted(data['y'].unique())
                empty_pivot = pd.DataFrame(0.0, index=y_values, columns=x_values)  # Use 0.0 instead of NaN
                
                # Create basic results with empty pivots filled with zeros
                for i in range(num_peaks):
                    valid_results[f'peak{i+1}_pos'] = empty_pivot.copy()
                    valid_results[f'peak{i+1}_amp'] = empty_pivot.copy()
                    valid_results[f'peak{i+1}_fwhm'] = empty_pivot.copy()
                
                # Add ratio columns if multiple peaks
                if num_peaks > 1:
                    for i in range(num_peaks):
                        for j in range(i+1, num_peaks):
                            valid_results[f'ratio_p{i+1}_p{j+1}'] = empty_pivot.copy()
                
                valid_results['fit_redchi'] = empty_pivot.copy()
                if 'r_squared' not in valid_results:
                    valid_results['r_squared'] = empty_pivot.copy()
            
            return valid_results
            
        except Exception as e:
            if progress_bar:
                progress_bar.progress(1.0)
            st.error(f"Error during map analysis: {str(e)}")
            st.exception(e)
            
            # Return empty results with correct structure to avoid downstream errors
            x_values = sorted(data['x'].unique())
            y_values = sorted(data['y'].unique())
            empty_pivot = pd.DataFrame(0.0, index=y_values, columns=x_values)  # Use 0.0 instead of NaN
            
            # Create basic results with empty pivots filled with zeros
            results = {}
            for i in range(num_peaks):
                results[f'peak{i+1}_pos'] = empty_pivot.copy()
                results[f'peak{i+1}_amp'] = empty_pivot.copy()
                results[f'peak{i+1}_fwhm'] = empty_pivot.copy()
            
            # Add ratio columns if multiple peaks
            if num_peaks > 1:
                for i in range(num_peaks):
                    for j in range(i+1, num_peaks):
                        results[f'ratio_p{i+1}_p{j+1}'] = empty_pivot.copy()
            
            results['fit_redchi'] = empty_pivot.copy()
            results['r_squared'] = empty_pivot.copy()
            return results

# Method comparison function
def compare_fitting_methods(raman_shift, intensity, initial_params, num_peaks):
    """Compare curve_fit and lmfit performance for the same spectrum"""
    
    start_time_curve_fit = time.time()
    curve_fit_popt, curve_fit_info = fit_multi_peaks(
        raman_shift, intensity, initial_params, num_peaks
    )
    curve_fit_time = time.time() - start_time_curve_fit
    
    start_time_lmfit = time.time()
    lmfit_popt, lmfit_info = fit_multi_peaks_lmfit(
        raman_shift, intensity, initial_params, num_peaks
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

# -------------------- Data Processing Functions --------------------

@st.cache_data
def process_standard_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process standard format data from string content.
    
    Args:
        file_content: String content of the file
        max_lines: Maximum number of lines to process (for very large files)
    """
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
    
    for line in file_content.split('\n'):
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

# -------------------- Enhanced Peak Fitting Functions --------------------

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

def fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks):
    """Fit multiple Lorentzian peaks to a spectrum with robust parameter handling."""
    try:
        # Calculate expected parameters (4 per peak + 1 global baseline)
        expected_params = num_peaks * 4 + 1
        
        # Calculate intensity statistics for better bounds
        intensity_max = np.max(intensity)
        intensity_mean = np.mean(intensity)
        intensity_std = np.std(intensity)
        
        # Determine reasonable upper bound for amplitude based on data statistics
        # For noisy data, this will prevent unrealistically large amplitudes
        max_reasonable_amplitude = min(intensity_max * 5, intensity_mean + 10 * intensity_std)
        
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
        
        for i in range(num_peaks):
            # Amplitude: non-negative with realistic upper bound
            bounds_low.append(0)
            bounds_high.append(max_reasonable_amplitude)
            
            # Position: within spectrum range
            bounds_low.append(np.min(raman_shift))
            bounds_high.append(np.max(raman_shift))
            
            # Width: between 0.1 and 100
            bounds_low.append(0.1)
            bounds_high.append(100)
            
            # Individual baseline: can be 0
            bounds_low.append(0)
            bounds_high.append(intensity_mean)
        
        # Global baseline: non-negative
        bounds_low.append(0)
        bounds_high.append(intensity_mean)
        
        # Perform the fit with increased max iterations
        popt, pcov = curve_fit(
            multi_lorentzian, 
            raman_shift, 
            intensity, 
            p0=initial_params,
            bounds=(bounds_low, bounds_high),
            maxfev=20000,  # Increased from 10000
            ftol=1e-6,
            xtol=1e-6
        )
        
        # Calculate the fit quality (R-squared)
        fit_intensity = multi_lorentzian(raman_shift, *popt)
        ss_tot = np.sum((intensity - np.mean(intensity))**2)
        ss_res = np.sum((intensity - fit_intensity)**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        # Extract peak information
        peaks = []
        for i in range(num_peaks):
            amplitude = popt[i*4]
            position = popt[i*4+1]
            width = popt[i*4+2]
            fwhm = 2 * abs(width)
            
            # For extremely poor fits (R² very close to 0), 
            # limit the reported amplitude to something reasonable
            if r_squared < 0.05 and amplitude > intensity_max:
                amplitude = min(amplitude, intensity_max * 1.5)
            
            peaks.append({
                'amplitude': amplitude,
                'position': position,
                'width': width,
                'fwhm': fwhm
            })
        
        baseline = popt[-1]
        
        return popt, {'peaks': peaks, 'baseline': baseline, 'r_squared': r_squared}
    
    except Exception as e:
        # On error, return empty results
        return None, {'error': str(e)}


def generate_peak_components(raman_shift, popt, num_peaks):
    """Generate individual peak components for visualization with robust parameter handling."""
    # Calculate the expected number of parameters (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1
    
    # Debug output
    print(f"Parameters expected: {expected_params}, actual: {len(popt)}")
    
    # If we don't have enough parameters, pad the array
    if len(popt) < expected_params:
        # Create a padded version with zeros
        padded_popt = np.zeros(expected_params)
        # Copy existing parameters
        padded_popt[:len(popt)] = popt
        popt = padded_popt
        print(f"Parameters padded to length {len(popt)}")
    
    # If we have too many parameters, trim the array
    elif len(popt) > expected_params:
        popt = popt[:expected_params]
        print(f"Parameters trimmed to length {len(popt)}")
    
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

def show_fit_plot(point_data, popt, num_peaks, peak_assignments=None, fit_info=None):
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
    
    # Update layout - ensure we show the full range
    fig.update_layout(
        title="Peak Deconvolution",
        xaxis_title="Raman Shift (cm⁻¹)",
        yaxis_title="Intensity",
        height=400,
        xaxis=dict(
            range=[min(raman_shift), max(raman_shift)]
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    # Get or calculate fit quality metrics
    r_squared = None
    rmse = None
    
    # Use R-squared from fit_info if available
    if fit_info and 'r_squared' in fit_info:
        r_squared = fit_info['r_squared']
    
    # Calculate metrics if not available in fit_info
    if r_squared is None:
        try:
            ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
            ss_residual = np.sum((intensity - y_fit) ** 2)
            r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
        except Exception as e:
            st.warning(f"Error calculating R-squared: {e}")
            r_squared = 0
    
    # Always calculate RMSE
    try:
        rmse = np.sqrt(np.mean((intensity - y_fit) ** 2))
    except Exception as e:
        st.warning(f"Error calculating RMSE: {e}")
        rmse = 0
    
    # Add fit quality text to the plot
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=f"R² = {r_squared:.4f}, RMSE = {rmse:.2f}",
        showarrow=False,
        font=dict(size=12),
        align="left"
    )
    
    return fig, components

# -------------------- Analysis Functions for Mapping --------------------

def analyze_multi_peak_map(data, peak_params, num_peaks, _progress_callback=None, background_params=None, excluded_regions=None):
    """Analyze a map using multi-peak fitting."""
    results_list = []
    total_points = len(data.groupby(['x', 'y']))
    
    for i, ((x, y), group) in enumerate(data.groupby(['x', 'y'])):
        try:
            # Get spectrum at this point
            point_data = group.sort_values('Raman_shift')
            raman_shift = point_data['Raman_shift'].values
            intensity = point_data['Intensity'].values
            
            # Remove cosmic rays
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            # Apply background subtraction if parameters are provided
            if background_params and background_params.get('method') != 'None':
                bg_method = background_params.get('method')
                bg_params = {k: v for k, v in background_params.items() if k != 'method'}
                _, intensity = subtract_background(raman_shift, intensity, bg_method, exclude_regions=excluded_regions, **bg_params)
            
            # Fit the peaks with improved function
            popt, fit_info = fit_multi_peaks(
                raman_shift, 
                intensity, 
                peak_params,
                num_peaks
            )
            
            if popt is None:
                st.warning(f"Fit failed at point ({x}, {y}): {fit_info.get('error', 'Unknown error')}")
                # Add a row with zero values instead of NaNs
                peak_info = {}
                for j in range(num_peaks):
                    peak_info[f'peak{j+1}_pos'] = 0.0
                    peak_info[f'peak{j+1}_amp'] = 0.0
                    peak_info[f'peak{j+1}_fwhm'] = 0.0
                result = {'x': x, 'y': y, **peak_info, 'r_squared': 0.0}
                
                # Add zeros for all ratios
                if num_peaks > 1:
                    for j in range(num_peaks):
                        for k in range(j+1, num_peaks):
                            result[f'ratio_p{j+1}_p{k+1}'] = 0.0
                
                results_list.append(result)
                continue
            
            # Extract peak information
            peak_info = {}
            for j in range(num_peaks):
                # Get data from fit_info if available
                if 'peaks' in fit_info and j < len(fit_info['peaks']):
                    peak_data = fit_info['peaks'][j]
                    amplitude = peak_data['amplitude']
                    position = peak_data['position']
                    fwhm = peak_data['fwhm']
                else:
                    # Fallback to popt if needed
                    amplitude = popt[j*4]
                    position = popt[j*4+1]
                    width = popt[j*4+2]
                    fwhm = 2 * abs(width)
                
                # Add to peak info dictionary
                peak_info[f'peak{j+1}_pos'] = position
                peak_info[f'peak{j+1}_amp'] = amplitude
                peak_info[f'peak{j+1}_fwhm'] = fwhm
            
            # Add position and fit quality information
            result = {'x': x, 'y': y, **peak_info}
            
            # Add R-squared from fit_info
            if 'r_squared' in fit_info:
                result['r_squared'] = fit_info['r_squared']
            
            # Calculate ratios between peaks if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_amp = peak_info[f'peak{j+1}_amp']
                        k_amp = peak_info[f'peak{k+1}_amp']
                        if k_amp != 0:  # Avoid division by zero
                            ratio_key = f'ratio_p{j+1}_p{k+1}'
                            result[ratio_key] = j_amp / k_amp  # amplitude ratio
                        else:
                            result[f'ratio_p{j+1}_p{k+1}'] = np.nan
            
            results_list.append(result)
            
        except Exception as e:
            st.warning(f"Error analyzing point ({x}, {y}): {str(e)}")
            # Add a row with zero values instead of NaNs
            peak_info = {}
            for j in range(num_peaks):
                peak_info[f'peak{j+1}_pos'] = 0.0
                peak_info[f'peak{j+1}_amp'] = 0.0
                peak_info[f'peak{j+1}_fwhm'] = 0.0
            result = {'x': x, 'y': y, **peak_info, 'r_squared': 0.0}
            
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        result[f'ratio_p{j+1}_p{k+1}'] = 0.0
                        
            results_list.append(result)
        
        # Update progress
        if _progress_callback and i % max(1, total_points // 20) == 0:
            _progress_callback(i / total_points)
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results_list)
    
    # Process into a mapping format
    unique_x = sorted(results_df['x'].unique())
    unique_y = sorted(results_df['y'].unique())
    
    map_results = {}
    for col in results_df.columns:
        if col not in ['x', 'y']:
            # Create a 2D array for heatmap
            map_array = np.full((len(unique_y), len(unique_x)), np.nan)
            
            for _, row in results_df.iterrows():
                x_idx = unique_x.index(row['x'])
                y_idx = unique_y.index(row['y'])
                map_array[y_idx, x_idx] = row[col]
            
            # Create a DataFrame with proper indices
            map_df = pd.DataFrame(map_array, index=unique_y, columns=unique_x)
            map_results[col] = map_df
    
    return map_results





# -------------------- Main Application --------------------


def analyze_single_point(data, x_coord, y_coord, peak_params, num_peaks, background_params=None, excluded_regions=None):
    """
    Analyze a single point and update its values in the map_results.
    """
    try:
        # Get spectrum at this point
        point_data = get_spectrum_from_point(data, x_coord, y_coord)
        if point_data.empty:
            st.error(f"No data found at coordinates (x={x_coord}, y={y_coord})")
            return None
            
        # Store original data before any processing
        original_data = {
            'raman_shift': point_data["Raman_shift"].values.copy(),
            'intensity': point_data["Intensity"].values.copy()
        }
            
        raman_shift = point_data["Raman_shift"].values
        intensity = point_data["Intensity"].values
        
        # Remove cosmic rays
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
        
        # Apply background subtraction if parameters are provided
        background_applied = False
        if background_params and background_params.get("method") != "None":
            background_applied = True
            bg_method = background_params.get("method")
            bg_params = {k: v for k, v in background_params.items() if k != "method"}
            _, intensity = subtract_background(raman_shift, intensity, bg_method, exclude_regions=excluded_regions, **bg_params)
        
        # Store processed data for visualization
        processed_data = {
            'raman_shift': raman_shift,
            'intensity': intensity
        }
        
        # Fit the peaks with improved function
        popt, fit_info = fit_multi_peaks(
            raman_shift, 
            intensity, 
            peak_params,
            num_peaks
        )
        
        # Check if popt is None (fitting failed)
        if popt is None:
            st.warning(f"Peak fitting failed at coordinates (x={x_coord}, y={y_coord}): {fit_info.get('error', 'Unknown error')}")
            return None
            
        # Extract peak information
        peak_info = {}
        for j in range(num_peaks):
            amplitude = popt[j*4]
            position = popt[j*4+1]
            width = popt[j*4+2]
            fwhm = 2 * abs(width)
            
            # Add to peak info dictionary
            peak_info[f"peak{j+1}_pos"] = position
            peak_info[f"peak{j+1}_amp"] = amplitude
            peak_info[f"peak{j+1}_fwhm"] = fwhm
        
        # Calculate R-squared
        r_squared = fit_info.get("r_squared", 0.0)
        peak_info["r_squared"] = r_squared
        
        # Add ratios for multiple peaks
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j+1, num_peaks):
                    j_amp = peak_info[f"peak{j+1}_amp"]
                    k_amp = peak_info[f"peak{k+1}_amp"]  # Fixed to use k+1 instead of j+1 for the second peak
                    if k_amp != 0:  # Avoid division by zero
                        ratio_key = f"ratio_p{j+1}_p{k+1}"
                        peak_info[ratio_key] = j_amp / k_amp  # amplitude ratio
                    else:
                        peak_info[f"ratio_p{j+1}_p{k+1}"] = np.nan
        
        # Store both original and processed data in the result for visualization
        fit_info['original_data'] = original_data
        fit_info['processed_data'] = processed_data
        fit_info['background_applied'] = background_applied
        
        return {"popt": popt, "info": peak_info, "fit_info": fit_info}
        
    except Exception as e:
        st.error(f"Error analyzing point (x={x_coord}, y={y_coord}): {str(e)}")
        import traceback
        st.error(f"Traceback: {traceback.format_exc()}")
        return None

def main():
    st.title("Advanced Raman Spectra Analysis with AI Integration")
    
    # Add lmfit availability message
    if LMFIT_AVAILABLE:
        st.success("Enhanced fitting capabilities available using lmfit!")
    else:
        st.warning("For improved fitting capabilities, install lmfit: `pip install lmfit`")
    
    # Initialize session states
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'literature_analysis' not in st.session_state:
        st.session_state.literature_analysis = None
    if 'literature_peaks' not in st.session_state:
        st.session_state.literature_peaks = []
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
    if 'fit_method' not in st.session_state:
        st.session_state.fit_method = 'lmfit' if LMFIT_AVAILABLE else 'curve_fit'
    if 'background_params' not in st.session_state:
        st.session_state.background_params = {
            'method': 'polynomial',
            'degree': 3,
            'lambda_val': 1000,
            'ratio': 0.001,
            'iterations': 10,
            'window_size': 50,
            'num_points': 100,
            'smoothing': True,
            'non_negative': True
        }
    if 'background_subtracted' not in st.session_state:
        st.session_state.background_subtracted = False
    if 'refresh_heatmap' not in st.session_state:
        st.session_state.refresh_heatmap = False
    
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
                    xaxis_title="Raman Shift (cm⁻¹)",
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
                    
                    # Add this check right here to use the background-subtracted spectrum if it exists
                    if st.session_state.background_subtracted and 'subtracted_spectrum' in st.session_state:
                        sample_spectrum = st.session_state.subtracted_spectrum
                        st.success("Using background-subtracted spectrum for analysis")
                    
                    # Run literature analysis if AI is enabled and material name is provided
                    if use_llm and material_name and st.session_state.api_keys_set:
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
                    
                    # If we have literature data, show it
                    if st.session_state.literature_analysis:
                        with st.expander("Literature Analysis Results", expanded=True):
                            st.markdown(st.session_state.literature_analysis)
                            
                            st.subheader("Detected Peaks from Literature")
                            peaks_df = pd.DataFrame(st.session_state.literature_peaks)
                            st.dataframe(peaks_df)
                            
                            st.subheader("Sources")
                            for i, pub in enumerate(st.session_state.publications):
                                st.write(f"{i+1}. {pub['citation']}")
                
                # Create tabs for different analyses
                tab1, tab2, tab3 = st.tabs(["Peak Fitting", "Map Analysis", "Advanced Visualization"])
                
                # Tab 1: Peak Fitting
                with tab1:
                    st.subheader("Peak Fitting and Deconvolution")
                    
                    # Add background subtraction section
                    with st.expander("Background Subtraction", expanded=True):
                        # Add an indicator of current status
                        if st.session_state.background_subtracted:
                            st.success("✓ Background subtraction is active")
                        else:
                            st.write("Subtract background from spectrum before peak fitting")
                        
                        # Background method selection
                        bg_method = st.selectbox(
                            "Background Method",
                            ["None", "polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP"],
                            index=0 if not st.session_state.background_subtracted else 
                                  ["None", "polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP"].index(
                                      st.session_state.background_params['method'])
                        )
                        
                        # Method-specific parameters
                        bg_params = {}
                        
                        if bg_method == "polynomial":
                            bg_params['degree'] = st.slider(
                                "Polynomial Degree",
                                min_value=1,
                                max_value=10,
                                value=st.session_state.background_params.get('degree', 3),
                                help="Higher degree allows more flexible background"
                            )
                            
                        elif bg_method == "arPLS":
                            col1, col2 = st.columns(2)
                            with col1:
                                bg_params['lambda_val'] = st.slider(
                                    "Lambda (Smoothness)",
                                    min_value=10,
                                    max_value=10000,
                                    value=st.session_state.background_params.get('lambda_val', 1000),
                                    step=10,
                                    help="Higher values give smoother background"
                                )
                            with col2:
                                bg_params['ratio'] = st.slider(
                                    "Asymmetry Ratio",
                                    min_value=0.0001,
                                    max_value=0.1,
                                    value=st.session_state.background_params.get('ratio', 0.001),
                                    format="%.4f",
                                    help="Controls background asymmetry"
                                )
                            bg_params['iterations'] = st.slider(
                                "Iterations",
                                min_value=1,
                                max_value=50,
                                value=st.session_state.background_params.get('iterations', 10),
                                help="More iterations can improve fit but take longer"
                            )
                            
                        elif bg_method == "rolling_ball":
                            col1, col2 = st.columns(2)
                            with col1:
                                bg_params['window_size'] = st.slider(
                                    "Window Size",
                                    min_value=5,
                                    max_value=200,
                                    value=st.session_state.background_params.get('window_size', 50),
                                    step=5,
                                    help="Size of the rolling window"
                                )
                            with col2:
                                bg_params['iterations'] = st.slider(
                                    "Iterations",
                                    min_value=1,
                                    max_value=10,
                                    value=st.session_state.background_params.get('iterations', 3),
                                    help="Number of times to apply the filter"
                                )
                            
                        elif bg_method == "rubberband":
                            bg_params['num_points'] = st.slider(
                                "Interpolation Points",
                                min_value=10,
                                max_value=500,
                                value=st.session_state.background_params.get('num_points', 100),
                                step=10,
                                help="Number of points for interpolation"
                            )
                            
                        elif bg_method == "SNIP":
                            col1, col2 = st.columns(2)
                            with col1:
                                bg_params['iterations'] = st.slider(
                                    "Iterations",
                                    min_value=10,
                                    max_value=500,
                                    value=st.session_state.background_params.get('iterations', 100),
                                    step=10,
                                    help="More iterations can better remove peaks"
                                )
                            with col2:
                                bg_params['window_size'] = st.slider(
                                    "Smoothing Window",
                                    min_value=1,
                                    max_value=21,
                                    value=st.session_state.background_params.get('window_size', 5),
                                    step=2,
                                    help="Size of smoothing window (odd number)"
                                )
                            bg_params['smoothing'] = st.checkbox(
                                "Apply Smoothing",
                                value=st.session_state.background_params.get('smoothing', True),
                                help="Smooth the background after SNIP algorithm"
                            )
                        
                        # Common parameters for all methods
                        if bg_method != "None":
                            bg_params['non_negative'] = st.checkbox(
                                "Force Non-negative Result",
                                value=st.session_state.background_params.get('non_negative', True),
                                help="Set negative values to zero after subtraction"
                            )
                            
                            # Add options to exclude specific regions from background calculation
                            st.write("---")
                            show_exclude_regions = st.checkbox("Exclude Specific Regions from Background Calculation", 
                                                           value=False,
                                                           help="Define regions (peaks) to exclude from background calculation")
                            
                            if show_exclude_regions:
                                # Initialize excluded regions in session state if not present
                                if 'excluded_regions' not in st.session_state:
                                    st.session_state.excluded_regions = []
                                
                                # Get the spectrum range to set reasonable min/max values
                                if 'data' in st.session_state:
                                    min_shift, max_shift = get_spectrum_range(st.session_state.data)
                                    shift_range = max_shift - min_shift
                                else:
                                    min_shift, max_shift = 0, 2000
                                    shift_range = 2000
                                
                                # Show current excluded regions
                                if st.session_state.excluded_regions:
                                    st.write("Current excluded regions (min-max cm⁻¹):")
                                    for i, (region_min, region_max) in enumerate(st.session_state.excluded_regions):
                                        st.write(f"{i+1}. {region_min:.1f} - {region_max:.1f} cm⁻¹")
                                
                                # Add new region
                                st.write("Add a new region to exclude:")
                                col1, col2 = st.columns(2)
                                with col1:
                                    new_region_min = st.number_input(
                                        "Min (cm⁻¹)",
                                        min_value=float(min_shift),
                                        max_value=float(max_shift),
                                        value=float(min_shift + shift_range * 0.25),
                                        step=5.0
                                    )
                                with col2:
                                    new_region_max = st.number_input(
                                        "Max (cm⁻¹)",
                                        min_value=float(min_shift),
                                        max_value=float(max_shift),
                                        value=float(min_shift + shift_range * 0.75),
                                        step=5.0
                                    )
                                
                                if st.button("Add Region"):
                                    if new_region_min < new_region_max:
                                        st.session_state.excluded_regions.append((new_region_min, new_region_max))
                                        st.success(f"Added region: {new_region_min:.1f} - {new_region_max:.1f} cm⁻¹")
                                    else:
                                        st.error("Min value must be less than Max value")
                                
                                # Clear all regions
                                if st.session_state.excluded_regions and st.button("Clear All Regions"):
                                    st.session_state.excluded_regions = []
                                    st.success("Cleared all excluded regions")
                                
                                # Remove specific region
                                if st.session_state.excluded_regions:
                                    region_to_remove = st.selectbox(
                                        "Select region to remove:",
                                        options=list(range(1, len(st.session_state.excluded_regions) + 1)),
                                        format_func=lambda i: f"Region {i}: {st.session_state.excluded_regions[i-1][0]:.1f} - {st.session_state.excluded_regions[i-1][1]:.1f} cm⁻¹"
                                    )
                                    
                                    if st.button("Remove Selected Region"):
                                        st.session_state.excluded_regions.pop(region_to_remove - 1)
                                        st.success(f"Removed region {region_to_remove}")
                                
                                # Visual representation of excluded regions
                                if 'sample_spectrum' in locals() and st.session_state.excluded_regions:
                                    spectrum_x = sample_spectrum['Raman_shift'].values
                                    spectrum_y = sample_spectrum['Intensity'].values
                                    
                                    # Create visualization showing excluded regions
                                    fig = go.Figure()
                                    # Add spectrum
                                    fig.add_trace(go.Scatter(
                                        x=spectrum_x, 
                                        y=spectrum_y, 
                                        mode='lines', 
                                        name='Spectrum',
                                        line=dict(color='black')
                                    ))
                                    
                                    # Add shaded areas for excluded regions
                                    max_y = np.max(spectrum_y) * 1.1
                                    min_y = np.min(spectrum_y) * 0.9
                                    
                                    # Highlight excluded regions
                                    for i, (region_min, region_max) in enumerate(st.session_state.excluded_regions):
                                        # Add vertical shaded area
                                        fig.add_shape(
                                            type="rect",
                                            x0=region_min,
                                            x1=region_max,
                                            y0=min_y,
                                            y1=max_y,
                                            fillcolor="rgba(255,0,0,0.2)",
                                            line=dict(width=0),
                                            layer="below"
                                        )
                                        
                                        # Add region label
                                        fig.add_annotation(
                                            x=(region_min + region_max) / 2,
                                            y=max_y * 0.95,
                                            text=f"Region {i+1}",
                                            showarrow=False,
                                            font=dict(color="red")
                                        )
                                    
                                    fig.update_layout(
                                        title="Spectrum with Excluded Regions",
                                        xaxis_title="Raman Shift (cm⁻¹)",
                                        yaxis_title="Intensity",
                                        height=300
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                        
                        # Apply background subtraction
                        if bg_method != "None" and st.button("Apply Background Subtraction"):
                            if 'sample_spectrum' in locals():
                                # Store params in session state
                                bg_params['method'] = bg_method
                                st.session_state.background_params = bg_params
                                
                                # Get spectrum data
                                raman_shift = sample_spectrum['Raman_shift'].values
                                intensity = sample_spectrum['Intensity'].values
                                
                                # Apply background subtraction with excluded regions
                                excluded_regions = st.session_state.excluded_regions if 'excluded_regions' in st.session_state else None
                                background, subtracted = subtract_background(
                                    raman_shift, 
                                    intensity, 
                                    exclude_regions=excluded_regions,
                                    **bg_params
                                )
                                
                                # Store original and background-subtracted spectra
                                st.session_state.original_spectrum = sample_spectrum.copy()
                                st.session_state.background_spectrum = pd.DataFrame({
                                    'Raman_shift': raman_shift,
                                    'Intensity': background
                                })
                                st.session_state.subtracted_spectrum = pd.DataFrame({
                                    'Raman_shift': raman_shift,
                                    'Intensity': subtracted
                                })
                                st.session_state.background_subtracted = True
                                
                                # Show results
                                st.success("Background subtraction applied!")
                                
                                # Create visualization of original, background and subtracted spectra
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(
                                    x=raman_shift, 
                                    y=intensity, 
                                    mode='lines', 
                                    name='Original Spectrum',
                                    line=dict(color='black')
                                ))
                                fig.add_trace(go.Scatter(
                                    x=raman_shift, 
                                    y=background, 
                                    mode='lines', 
                                    name='Estimated Background',
                                    line=dict(color='blue', dash='dash')
                                ))
                                fig.add_trace(go.Scatter(
                                    x=raman_shift, 
                                    y=subtracted, 
                                    mode='lines', 
                                    name='Background Subtracted',
                                    line=dict(color='red')
                                ))
                                fig.update_layout(
                                    title="Background Subtraction Results",
                                    xaxis_title="Raman Shift (cm⁻¹)",
                                    yaxis_title="Intensity",
                                    height=400,
                                    xaxis=dict(
                                        range=[min(raman_shift), max(raman_shift)]
                                    )
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                # Update the sample spectrum for further processing
                                sample_spectrum = st.session_state.subtracted_spectrum
                            else:
                                st.error("No spectrum available for background subtraction")
                                
                        # Option to reset background subtraction
                        if st.session_state.background_subtracted and st.button("Reset to Original Spectrum"):
                            if 'original_spectrum' in st.session_state:
                                sample_spectrum = st.session_state.original_spectrum.copy()
                                st.session_state.background_subtracted = False
                                st.success("Reset to original spectrum")
                                
                                # Show the original spectrum
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(
                                    x=sample_spectrum['Raman_shift'], 
                                    y=sample_spectrum['Intensity'], 
                                    mode='lines', 
                                    name='Original Spectrum'
                                ))
                                fig.update_layout(
                                    title="Original Spectrum",
                                    xaxis_title="Raman Shift (cm⁻¹)",
                                    yaxis_title="Intensity",
                                    height=400,
                                    xaxis=dict(
                                        range=[min(sample_spectrum['Raman_shift']), max(sample_spectrum['Raman_shift'])]
                                    )
                                )
                                st.plotly_chart(fig, use_container_width=True)
                    
                    # Add fit method selector
                    if LMFIT_AVAILABLE:
                        fit_method = st.radio(
                            "Select fitting method",
                            ["Standard (curve_fit)", "Enhanced (lmfit)"],
                            index=1,  # Default to lmfit
                            help="lmfit provides more robust fitting with better constraints handling"
                        )
                        use_lmfit = fit_method == "Enhanced (lmfit)"
                        st.session_state.fit_method = 'lmfit' if use_lmfit else 'curve_fit'
                    else:
                        st.warning("lmfit package is not installed. For improved fitting, install with `pip install lmfit`")
                        use_lmfit = False
                        st.session_state.fit_method = 'curve_fit'
                    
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
                            # Automatic peak detection based on literature
                            if st.session_state.literature_peaks:
                                # Filter literature peaks based on spectrum range
                                filtered_peaks = [p for p in st.session_state.literature_peaks 
                                                 if min_shift <= p['position'] <= max_shift]
                                
                                st.write(f"Found {len(filtered_peaks)} peaks in literature within spectrum range")
                                
                                # Select which peaks to use
                                selected_peaks = []
                                for i, peak in enumerate(filtered_peaks):
                                    if st.checkbox(f"{peak['position']} cm⁻¹: {peak.get('assignment', 'Unknown')}", value=True, key=f"lit_peak_{i}"):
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
                        
                        if num_peaks > 0 and st.button("Fit Peaks"):
                            # Fit the peaks using selected method
                            if use_lmfit and LMFIT_AVAILABLE:
                                popt, fit_info = fit_multi_peaks_lmfit(
                                    sample_spectrum['Raman_shift'].values,
                                    sample_spectrum['Intensity'].values,
                                    peak_params,
                                    num_peaks
                                )
                                
                                # Display additional fit statistics from lmfit
                                if 'stats' in fit_info and fit_info['stats']['success']:
                                    st.success(f"Fit completed successfully (χ²: {fit_info['stats']['redchi']:.4f})")
                                    with st.expander("Fit Statistics"):
                                        st.write(f"- Chi-square: {fit_info['stats']['chisqr']:.4f}")
                                        st.write(f"- Reduced chi-square: {fit_info['stats']['redchi']:.4f}")
                                        st.write(f"- AIC: {fit_info['stats']['aic']:.4f}")
                                        st.write(f"- BIC: {fit_info['stats']['bic']:.4f}")
                                        st.write(f"- Function evaluations: {fit_info['stats']['nfev']}")
                                else:
                                    st.info("Fit completed")
                            else:
                                popt, fit_info = fit_multi_peaks(
                                    sample_spectrum['Raman_shift'].values,
                                    sample_spectrum['Intensity'].values,
                                    peak_params,
                                    num_peaks
                                )
                                st.info("Fit completed successfully")
                            
                            # Store the parameters and settings
                            st.session_state.fit_params = popt
                            st.session_state.num_peaks = num_peaks
                            st.session_state.fit_info = fit_info  # Store fit_info in session state
                    
                    with col2:
                        # Show fit results
                        if st.session_state.fit_params is not None and st.session_state.num_peaks > 0:
                            # Get peak assignments if available
                            peak_assignments = None
                            if st.session_state.literature_peaks and not manual_mode:
                                peak_assignments = [
                                    p.get('assignment', 'Unknown') 
                                    for p in st.session_state.literature_peaks[:st.session_state.num_peaks]
                                ]
                            
                            # Show the fit plot
                            fit_fig, components = show_fit_plot(
                                sample_spectrum, 
                                st.session_state.fit_params, 
                                st.session_state.num_peaks,
                                peak_assignments,
                                st.session_state.get('fit_info', None)  # Use stored fit_info from session state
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
                            if st.button("Apply Fit to Entire Map"):
                                # Use adjusted parameters if available, otherwise use original fit
                                map_params = st.session_state.adjusted_params if 'adjusted_params' in st.session_state else st.session_state.fit_params
                                
                                # Create a progress bar
                                progress_bar = st.progress(0)
                                
                                # Use the stored fitting method if available
                                use_lmfit = st.session_state.get('fit_method', 'curve_fit') == 'lmfit'
                                if not LMFIT_AVAILABLE:
                                    use_lmfit = False
                                
                                # Always pass background subtraction parameters regardless of whether background subtraction is active
                                # This ensures consistency between individual spectrum analysis and map analysis
                                bg_params = st.session_state.background_params
                                
                                # Get excluded regions if they exist
                                excluded_regions = st.session_state.excluded_regions if 'excluded_regions' in st.session_state else None
                                
                                # Ensure the user knows what's happening
                                if bg_params and bg_params.get('method') != 'None':
                                    bg_info = f"Applying {bg_params.get('method')} background subtraction to the entire map"
                                    if excluded_regions:
                                        bg_info += f" with {len(excluded_regions)} excluded region(s)"
                                    st.info(bg_info)
                                
                                # Analyze the map
                                st.session_state.map_results = analyze_peak_map(
                                    st.session_state.data,
                                    map_params,
                                    st.session_state.num_peaks,
                                    progress_bar,
                                    use_lmfit=use_lmfit,
                                    background_params=bg_params,
                                    excluded_regions=excluded_regions
                                )
                                
                                # Indicate completion
                                st.success("Map analysis complete!")
                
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
                        col1, col2 = st.columns(2)
                        with col1:
                            min_val = st.number_input("Min value", 
                                                   value=float(np.nanmin(map_data.values)),
                                                   key=f"min_{selected_param}")
                        with col2:
                            max_val = st.number_input("Max value", 
                                                   value=float(np.nanmax(map_data.values)),
                                                   key=f"max_{selected_param}")
                        
                        # Create the heatmap
                        fig = px.imshow(
                            map_data,
                            aspect='equal',
                            color_continuous_scale='viridis',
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
                        st.plotly_chart(fig, use_container_width=True, key=f"heatmap_{selected_param}_{st.session_state.get('refresh_count', 0)}")
                        
                        # Check if the heatmap needs to be refreshed
                        if st.session_state.get('refresh_heatmap', False):
                            st.info("Map has been updated with the new fitted parameters. You might need to reselect the same parameter to see changes if they're subtle.")
                            # Reset the refresh flag
                            st.session_state.refresh_heatmap = False
                            
                            # Increment a refresh counter to force new keys for plotly charts
                            if 'refresh_count' not in st.session_state:
                                st.session_state.refresh_count = 0
                            st.session_state.refresh_count += 1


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
                                    # Always apply background subtraction if it's set in background_params
                                    # This ensures consistency with the map analysis
                                    if st.session_state.background_params and st.session_state.background_params.get('method') != 'None':
                                        # Apply same background subtraction as used in peak fitting
                                        bg_method = st.session_state.background_params['method']
                                        bg_params = {k: v for k, v in st.session_state.background_params.items() if k != 'method'}
                                        
                                        raman_shift = point_data['Raman_shift'].values
                                        intensity = point_data['Intensity'].values
                                        
                                        # Apply background subtraction
                                        background, subtracted = subtract_background(raman_shift, intensity, bg_method, **bg_params)
                                        
                                        # Update point data
                                        point_data = pd.DataFrame({
                                            'Raman_shift': raman_shift,
                                            'Intensity': subtracted
                                        })
                                        
                                        # Add an indicator that background subtraction was applied
                                        bg_applied = True
                                    else:
                                        bg_applied = False
                                    
                                    # Create tabs for spectrum display
                                    spectrum_tabs = st.tabs(["Original Spectrum", "Processed Spectrum", "Fitted Spectrum"])
                                    
                                    # Get the original point data without any processing
                                    original_point_data = get_spectrum_from_point(data, x_coord, y_coord)
                                    
                                    # Tab 1: Original spectrum without background subtraction
                                    with spectrum_tabs[0]:
                                        if not original_point_data.empty:
                                            fig = go.Figure()
                                            fig.add_trace(go.Scatter(
                                                x=original_point_data['Raman_shift'],
                                                y=original_point_data['Intensity'],
                                                mode='lines',
                                                name='Original Spectrum'
                                            ))
                                            fig.update_layout(
                                                title=f"Original Spectrum at (x={x_coord}, y={y_coord})",
                                                xaxis_title="Raman Shift (cm⁻¹)",
                                                yaxis_title="Intensity",
                                                height=400,
                                                xaxis=dict(
                                                    range=[min(original_point_data['Raman_shift']), max(original_point_data['Raman_shift'])]
                                                )
                                            )
                                            st.plotly_chart(fig, use_container_width=True)
                                        else:
                                            st.warning(f"No data found at coordinates (x={x_coord}, y={y_coord})")
                                    
                                    # Tab 2: Processed spectrum with background subtraction controls
                                    with spectrum_tabs[1]:
                                        if not original_point_data.empty:
                                            # Create columns for controls and plot
                                            bg_ctrl_col, bg_plot_col = st.columns([1, 2])
                                            
                                            with bg_ctrl_col:
                                                st.subheader("Background Subtraction")
                                                
                                                # Background method selection
                                                point_bg_method = st.selectbox(
                                                    "Background Method",
                                                    ["None", "polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP"],
                                                    index=0 if not st.session_state.background_subtracted else 
                                                        ["None", "polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP"].index(
                                                            st.session_state.background_params['method']),
                                                    key="point_bg_method"
                                                )
                                                
                                                # Method-specific parameters
                                                point_bg_params = {}
                                                
                                                if point_bg_method == "polynomial":
                                                    point_bg_params['degree'] = st.slider(
                                                        "Polynomial Degree",
                                                        min_value=1,
                                                        max_value=10,
                                                        value=st.session_state.background_params.get('degree', 3),
                                                        key="point_poly_degree"
                                                    )
                                                    
                                                elif point_bg_method == "arPLS":
                                                    point_bg_params['lambda_val'] = st.slider(
                                                        "Lambda (Smoothness)",
                                                        min_value=100,
                                                        max_value=10000,
                                                        value=st.session_state.background_params.get('lambda_val', 1000),
                                                        step=100,
                                                        key="point_arpls_lambda"
                                                    )
                                                    point_bg_params['ratio'] = st.slider(
                                                        "Asymmetry Ratio",
                                                        min_value=0.0001,
                                                        max_value=0.01,
                                                        value=st.session_state.background_params.get('ratio', 0.001),
                                                        format="%.4f",
                                                        key="point_arpls_ratio"
                                                    )
                                                    point_bg_params['iterations'] = st.slider(
                                                        "Iterations",
                                                        min_value=1,
                                                        max_value=50,
                                                        value=st.session_state.background_params.get('iterations', 10),
                                                        key="point_arpls_iterations"
                                                    )
                                                    
                                                elif point_bg_method == "rolling_ball":
                                                    point_bg_params['window_size'] = st.slider(
                                                        "Window Size",
                                                        min_value=5,
                                                        max_value=200,
                                                        value=st.session_state.background_params.get('window_size', 50),
                                                        key="point_rolling_window"
                                                    )
                                                    point_bg_params['iterations'] = st.slider(
                                                        "Iterations",
                                                        min_value=1,
                                                        max_value=10,
                                                        value=st.session_state.background_params.get('iterations', 3),
                                                        key="point_rolling_iterations"
                                                    )
                                                    
                                                elif point_bg_method == "rubberband":
                                                    point_bg_params['num_points'] = st.slider(
                                                        "Number of Points",
                                                        min_value=10,
                                                        max_value=500,
                                                        value=st.session_state.background_params.get('num_points', 100),
                                                        key="point_rubber_points"
                                                    )
                                                    
                                                elif point_bg_method == "SNIP":
                                                    point_bg_params['iterations'] = st.slider(
                                                        "Iterations",
                                                        min_value=10,
                                                        max_value=500,
                                                        value=st.session_state.background_params.get('iterations', 100),
                                                        key="point_snip_iterations"
                                                    )
                                                    point_bg_params['smoothing'] = st.checkbox(
                                                        "Apply Smoothing",
                                                        value=st.session_state.background_params.get('smoothing', True),
                                                        key="point_snip_smoothing"
                                                    )
                                                    if point_bg_params['smoothing']:
                                                        point_bg_params['window_size'] = st.slider(
                                                            "Smoothing Window",
                                                            min_value=3,
                                                            max_value=21,
                                                            value=st.session_state.background_params.get('window_size', 5),
                                                            step=2,  # Ensure it's odd
                                                            key="point_snip_window"
                                                        )
                                                
                                                # Common parameters for all methods
                                                if point_bg_method != "None":
                                                    point_bg_params['non_negative'] = st.checkbox(
                                                        "Force Non-negative Result",
                                                        value=st.session_state.background_params.get('non_negative', True),
                                                        key="point_non_negative"
                                                    )
                                                
                                                # Add options to exclude specific regions from background calculation
                                                show_exclude_regions = st.checkbox(
                                                    "Exclude Regions",
                                                    value=False,
                                                    help="Define regions (peaks) to exclude from background calculation",
                                                    key="point_show_exclude"
                                                )
                                                
                                                # Region exclusion controls
                                                point_excluded_regions = []
                                                if show_exclude_regions:
                                                    num_regions = st.number_input(
                                                        "Number of regions to exclude",
                                                        min_value=1,
                                                        max_value=5,
                                                        value=1,
                                                        key="point_num_regions"
                                                    )
                                                    
                                                    raman_min = np.min(original_point_data['Raman_shift'])
                                                    raman_max = np.max(original_point_data['Raman_shift'])
                                                    
                                                    for i in range(num_regions):
                                                        st.write(f"Region {i+1}:")
                                                        region_min, region_max = st.slider(
                                                            f"Range {i+1} (cm⁻¹)",
                                                            min_value=float(raman_min),
                                                            max_value=float(raman_max),
                                                            value=(float(raman_min + (raman_max-raman_min)*0.4), 
                                                                  float(raman_min + (raman_max-raman_min)*0.6)),
                                                            key=f"point_region_{i}"
                                                        )
                                                        point_excluded_regions.append((region_min, region_max))
                                                
                                                # Apply button
                                                apply_bg = st.button("Apply Background Subtraction", key="point_apply_bg")
                                            
                                            # Process and display the spectrum with background
                                            with bg_plot_col:
                                                # Apply background subtraction if requested
                                                if point_bg_method != "None":
                                                    raman_shift = original_point_data['Raman_shift'].values
                                                    intensity = original_point_data['Intensity'].values
                                                    
                                                    # Apply background subtraction
                                                    point_bg_params['method'] = point_bg_method
                                                    background, subtracted = subtract_background(
                                                        raman_shift, 
                                                        intensity, 
                                                        point_bg_method, 
                                                        exclude_regions=point_excluded_regions if point_excluded_regions else None,
                                                        **{k: v for k, v in point_bg_params.items() if k != 'method'}
                                                    )
                                                    
                                                    # Create visualization
                                                    fig = go.Figure()
                                                    fig.add_trace(go.Scatter(
                                                        x=raman_shift,
                                                        y=intensity,
                                                        mode='lines',
                                                        name='Original'
                                                    ))
                                                    fig.add_trace(go.Scatter(
                                                        x=raman_shift,
                                                        y=background,
                                                        mode='lines',
                                                        name='Background',
                                                        line=dict(dash='dash')
                                                    ))
                                                    fig.add_trace(go.Scatter(
                                                        x=raman_shift,
                                                        y=subtracted,
                                                        mode='lines',
                                                        name='Subtracted',
                                                        line=dict(color='red')
                                                    ))
                                                    
                                                    # Mark excluded regions if any
                                                    if point_excluded_regions:
                                                        for i, (region_min, region_max) in enumerate(point_excluded_regions):
                                                            fig.add_vrect(
                                                                x0=region_min, 
                                                                x1=region_max,
                                                                fillcolor="lightgray", 
                                                                opacity=0.3,
                                                                layer="below", 
                                                                line_width=0,
                                                                annotation_text=f"Excluded {i+1}"
                                                            )
                                                    
                                                    fig.update_layout(
                                                        title="Background Subtraction",
                                                        xaxis_title="Raman Shift (cm⁻¹)",
                                                        yaxis_title="Intensity",
                                                        height=400,
                                                        xaxis=dict(
                                                            range=[min(raman_shift), max(raman_shift)]
                                                        )
                                                    )
                                                    st.plotly_chart(fig, use_container_width=True)
                                                    
                                                    # Store the processed data for use in peak fitting
                                                    processed_point_data = pd.DataFrame({
                                                        'Raman_shift': raman_shift,
                                                        'Intensity': subtracted
                                                    })
                                                    
                                                    # If apply button was clicked, save the parameters
                                                    if apply_bg:
                                                        # Store in session state for consistency across the app
                                                        st.session_state.point_background_params = point_bg_params
                                                        st.session_state.point_excluded_regions = point_excluded_regions
                                                        st.session_state.processed_point_data = processed_point_data
                                                        st.success("Background subtraction applied!")
                                                        
                                                else:
                                                    # Just show the original data
                                                    fig = go.Figure()
                                                    fig.add_trace(go.Scatter(
                                                        x=original_point_data['Raman_shift'],
                                                        y=original_point_data['Intensity'],
                                                        mode='lines',
                                                        name='Original Spectrum'
                                                    ))
                                                    fig.update_layout(
                                                        title="No Background Subtraction",
                                                        xaxis_title="Raman Shift (cm⁻¹)",
                                                        yaxis_title="Intensity",
                                                        height=400,
                                                        xaxis=dict(
                                                            range=[min(original_point_data['Raman_shift']), max(original_point_data['Raman_shift'])]
                                                        )
                                                    )
                                                    st.plotly_chart(fig, use_container_width=True)
                                                    
                                                    # Reset the processed data to original
                                                    processed_point_data = original_point_data.copy()
                                                    
                                                    # If apply button was clicked, clear background parameters
                                                    if apply_bg:
                                                        st.session_state.point_background_params = {'method': 'None'}
                                                        st.session_state.point_excluded_regions = None
                                                        st.session_state.processed_point_data = processed_point_data
                                                        st.info("No background subtraction applied")
                                        else:
                                            st.warning(f"No data found at coordinates (x={x_coord}, y={y_coord})")
                                    
                                    # Fitted spectrum tab - leave the existing code mostly in place with modifications
                                    with spectrum_tabs[2]:
                                        # Check if we have fit parameters available and map results
                                        if st.session_state.fit_params is not None and st.session_state.map_results is not None:
                                            # Create columns for fit controls and plot
                                            fit_ctrl_col, fit_plot_col = st.columns([1, 2])
                                            
                                            with fit_ctrl_col:
                                                st.subheader("Peak Parameters")
                                                
                                                # Create a copy of the parameters for editing
                                                if 'point_fit_params' not in st.session_state:
                                                    # Try to get fitted parameters for this specific point
                                                    point_fit_params = []
                                                    has_valid_params = True
                                                    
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
                                                                has_valid_params = False
                                                                continue
                                                                
                                                            peak_info[i] = {
                                                                'position': pos_value,
                                                                'amplitude': amp_value,
                                                                'width': fwhm_value / 2  # Convert FWHM to width parameter
                                                            }
                                                        
                                                        # If we have valid peak info, construct parameters for fitting
                                                        if peak_info and has_valid_params:
                                                            # Create popt array from peak info
                                                            for i in range(st.session_state.num_peaks):
                                                                if i in peak_info:
                                                                    # Add parameters for this peak
                                                                    point_fit_params.extend([
                                                                        peak_info[i]['amplitude'],
                                                                        peak_info[i]['position'],
                                                                        peak_info[i]['width'],
                                                                        0  # Individual baseline
                                                                    ])
                                                                else:
                                                                    # Add zeros for missing peaks
                                                                    point_fit_params.extend([0, 0, 1.0, 0])
                                                            
                                                            # Add global baseline (estimate from min intensity)
                                                            if 'processed_point_data' in st.session_state:
                                                                point_fit_params.append(np.min(st.session_state.processed_point_data['Intensity']))
                                                            else:
                                                                point_fit_params.append(np.min(original_point_data['Intensity']))
                                                    except Exception as e:
                                                        st.error(f"Error loading peak parameters: {e}")
                                                        has_valid_params = False
                                                    
                                                    if not has_valid_params or not point_fit_params:
                                                        # Use original fit parameters as fallback
                                                        point_fit_params = st.session_state.fit_params.copy()
                                                        
                                                    st.session_state.point_fit_params = point_fit_params
                                                
                                                # Allow editing each peak parameter
                                                edited_fit_params = []
                                                
                                                # Get the data for fitting
                                                if 'processed_point_data' in st.session_state:
                                                    fitting_data = st.session_state.processed_point_data
                                                else:
                                                    fitting_data = original_point_data
                                                
                                                raman_shift = fitting_data['Raman_shift'].values
                                                intensity = fitting_data['Intensity'].values
                                                
                                                # Set reasonable parameter bounds
                                                intensity_min = np.min(intensity)
                                                intensity_max = np.max(intensity)
                                                shift_min = np.min(raman_shift)
                                                shift_max = np.max(raman_shift)
                                                
                                                for i in range(st.session_state.num_peaks):
                                                    st.write(f"Peak {i+1}")
                                                    base_idx = i * 4
                                                    
                                                    # Check if we have parameters for this peak
                                                    if base_idx + 3 < len(st.session_state.point_fit_params):
                                                        amp = st.number_input(
                                                            f"Amplitude {i+1}",
                                                            min_value=0.0,
                                                            max_value=float(intensity_max * 5),  # Increase max value by 5x to allow for higher values
                                                            value=float(st.session_state.point_fit_params[base_idx]),
                                                            key=f"point_amp_{i}"
                                                        )
                                                        pos = st.number_input(
                                                            f"Position {i+1}",
                                                            min_value=float(shift_min),
                                                            max_value=float(shift_max),
                                                            value=float(st.session_state.point_fit_params[base_idx + 1]),
                                                            key=f"point_pos_{i}"
                                                        )
                                                        width = st.number_input(
                                                            f"Width {i+1}",
                                                            min_value=0.1,
                                                            max_value=100.0,
                                                            value=float(st.session_state.point_fit_params[base_idx + 2]),
                                                            key=f"point_width_{i}"
                                                        )
                                                        
                                                        # Add parameters for this peak
                                                        edited_fit_params.extend([amp, pos, width, 0])
                                                    else:
                                                        # Add default parameters if missing
                                                        edited_fit_params.extend([
                                                            intensity_max * 0.5,
                                                            shift_min + (i+1) * (shift_max - shift_min) / (st.session_state.num_peaks + 1),
                                                            5.0,
                                                            0
                                                        ])
                                                
                                                # Add baseline parameter
                                                baseline_idx = st.session_state.num_peaks * 4
                                                if baseline_idx < len(st.session_state.point_fit_params):
                                                    baseline = st.number_input(
                                                        "Baseline",
                                                        min_value=0.0,
                                                        max_value=float(intensity_max * 5),  # Increase max value by 5x to allow for higher values
                                                        value=float(st.session_state.point_fit_params[baseline_idx]),
                                                        key="point_baseline"
                                                    )
                                                else:
                                                    baseline = intensity_min
                                                    
                                                edited_fit_params.append(baseline)
                                                
                                                # Button to apply edited parameters
                                                if st.button("Apply Parameters", key="apply_point_params"):
                                                    # Save the edited parameters as initial guesses
                                                    st.session_state.point_fit_params = edited_fit_params
                                                    
                                                    # Get the data for the current point
                                                    point_data = get_spectrum_from_point(data, x_coord, y_coord)
                                                    
                                                    if not point_data.empty:
                                                        # Apply background processing if needed
                                                        bg_params = None
                                                        excluded_regions = None
                                                        background_applied = False
                                                        
                                                        if 'point_background_params' in st.session_state and \
                                                           st.session_state.point_background_params.get('method') != 'None':
                                                            bg_params = st.session_state.point_background_params
                                                            if 'point_excluded_regions' in st.session_state:
                                                                excluded_regions = st.session_state.point_excluded_regions
                                                            background_applied = True
                                                        
                                                        # Now apply the fitting algorithm using the edited parameters as initial guesses
                                                        try:
                                                            # Get the data ready for fitting
                                                            raman_shift = point_data['Raman_shift'].values
                                                            intensity = point_data['Intensity'].values
                                                            
                                                            # Apply background subtraction if needed
                                                            if background_applied:
                                                                bg_method = bg_params.get('method')
                                                                bg_params_filtered = {k: v for k, v in bg_params.items() if k != 'method'}
                                                                _, intensity = subtract_background(
                                                                    raman_shift, 
                                                                    intensity, 
                                                                    bg_method, 
                                                                    exclude_regions=excluded_regions, 
                                                                    **bg_params_filtered
                                                                )
                                                            
                                                            # Store original and processed data for visualization
                                                            original_data = {
                                                                'raman_shift': get_spectrum_from_point(data, x_coord, y_coord)['Raman_shift'].values,
                                                                'intensity': get_spectrum_from_point(data, x_coord, y_coord)['Intensity'].values
                                                            }
                                                            
                                                            processed_data = {
                                                                'raman_shift': raman_shift, 
                                                                'intensity': intensity
                                                            }
                                                            
                                                            # Run the fitting algorithm with the edited parameters as initial guesses
                                                            if st.session_state.fit_method == 'lmfit' and LMFIT_AVAILABLE:
                                                                popt, fit_info = fit_multi_peaks_lmfit(
                                                                    raman_shift, 
                                                                    intensity, 
                                                                    edited_fit_params,
                                                                    st.session_state.num_peaks
                                                                )
                                                            else:
                                                                popt, fit_info = fit_multi_peaks(
                                                                    raman_shift, 
                                                                    intensity, 
                                                                    edited_fit_params,
                                                                    st.session_state.num_peaks
                                                                )
                                                            
                                                            if popt is None:
                                                                st.warning(f"Fitting failed. Using your parameters directly.")
                                                                popt = edited_fit_params
                                                                # Calculate R-squared for the direct parameters
                                                                y_fit = multi_lorentzian(raman_shift, *popt)
                                                                ss_tot = np.sum((intensity - np.mean(intensity))**2)
                                                                ss_res = np.sum((intensity - y_fit)**2)
                                                                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                                                                fit_info = {'r_squared': r_squared}
                                                            
                                                            # Add data to fit_info for visualization
                                                            fit_info['original_data'] = original_data
                                                            fit_info['processed_data'] = processed_data
                                                            fit_info['background_applied'] = background_applied
                                                            
                                                            # Extract peak information
                                                            peak_info = {}
                                                            for j in range(st.session_state.num_peaks):
                                                                amplitude = popt[j*4]
                                                                position = popt[j*4+1]
                                                                width = popt[j*4+2]
                                                                fwhm = 2 * abs(width)
                                                                
                                                                # Add to peak info dictionary
                                                                peak_info[f"peak{j+1}_pos"] = position
                                                                peak_info[f"peak{j+1}_amp"] = amplitude
                                                                peak_info[f"peak{j+1}_fwhm"] = fwhm
                                                            
                                                            # Add R-squared to peak info
                                                            peak_info["r_squared"] = fit_info.get('r_squared', 0.0)
                                                            
                                                            # Add ratios for multiple peaks
                                                            if st.session_state.num_peaks > 1:
                                                                for j in range(st.session_state.num_peaks):
                                                                    for k in range(j+1, st.session_state.num_peaks):
                                                                        j_amp = peak_info[f"peak{j+1}_amp"]
                                                                        k_amp = peak_info[f"peak{k+1}_amp"]
                                                                        if k_amp != 0:  # Avoid division by zero
                                                                            ratio_key = f"ratio_p{j+1}_p{k+1}"
                                                                            peak_info[ratio_key] = j_amp / k_amp  # amplitude ratio
                                                                        else:
                                                                            peak_info[f"ratio_p{j+1}_p{k+1}"] = np.nan
                                                            
                                                            # Create the result dictionary
                                                            point_result = {
                                                                "popt": popt,
                                                                "info": peak_info,
                                                                "fit_info": fit_info
                                                            }
                                                            
                                                            # Update the session state with the fitted parameters
                                                            st.session_state.point_fit_result = point_result
                                                            
                                                            # Keep track of updated values for debug output
                                                            updated_params = []
                                                            
                                                            # Update the map_results with the new values for this point
                                                            for param, value in point_result['info'].items():
                                                                if param in st.session_state.map_results:
                                                                    # Update the map_results for this point
                                                                    old_value = st.session_state.map_results[param].loc[y_coord, x_coord]
                                                                    st.session_state.map_results[param].loc[y_coord, x_coord] = value
                                                                    updated_params.append(f"{param}: {old_value:.2f} → {value:.2f}")
                                                            
                                                            # Display which parameters were updated for debugging
                                                            st.success(f"Parameters fitted and map updated!")
                                                            st.info(f"Updated values: {', '.join(updated_params)}")
                                                            
                                                            # Force the heatmap to refresh
                                                            st.session_state.refresh_heatmap = True
                                                            
                                                            # Add a rerun to ensure the heatmap updates immediately
                                                            st.rerun()
                                                            
                                                        except Exception as e:
                                                            st.error(f"Error during fitting: {str(e)}")
                                                            import traceback
                                                            st.error(f"Traceback: {traceback.format_exc()}")
                                                    else:
                                                        st.error(f"No data found at coordinates (x={x_coord}, y={y_coord})")
                                            
                                            with fit_plot_col:
                                                # Initialize show_original_fit variable with default value
                                                show_original_fit = False
                                                
                                                # Display the current fit
                                                if 'point_fit_result' in st.session_state:
                                                    # Use the stored fit result
                                                    popt = st.session_state.point_fit_result['popt']
                                                    fit_info = st.session_state.point_fit_result['fit_info']
                                                    
                                                    # Add toggle to show original map fit vs current edited fit
                                                    show_original_fit = st.checkbox("Show Original Map Fit", value=True, key="show_original_fit")
                                                    
                                                    if show_original_fit:
                                                        # Show original fit used for heatmap
                                                        st.subheader("Original Fit Used for Heatmap")
                                                        if 'original_data' in fit_info and 'processed_data' in fit_info:
                                                            # Use the appropriate data for visualization
                                                            if fit_info.get('background_applied', False):
                                                                # Use processed data for visualization if background was applied
                                                                display_data = pd.DataFrame({
                                                                    'Raman_shift': fit_info['processed_data']['raman_shift'],
                                                                    'Intensity': fit_info['processed_data']['intensity']
                                                                })
                                                            else:
                                                                # Use original data if no background was applied
                                                                display_data = pd.DataFrame({
                                                                    'Raman_shift': fit_info['original_data']['raman_shift'],
                                                                    'Intensity': fit_info['original_data']['intensity']
                                                                })
                                                            
                                                            # Show the fit plot with appropriate data and fit
                                                            st.write("Original Map Fit Visualization:")
                                                            show_fit_plot(display_data, popt, st.session_state.num_peaks, fit_info=fit_info)
                                                            
                                                            # Show fit statistics
                                                            st.write("Fit Statistics:")
                                                            st.info(f"R-squared: {fit_info.get('r_squared', 'N/A'):.4f}")
                                                            
                                                            # Add a plot to compare raw vs fitted data
                                                            st.write("Raw vs Fitted Spectrum:")
                                                            fig = go.Figure()
                                                            
                                                            # Add raw data - use the complete original data to ensure the full range is shown
                                                            orig_raman_shift = fit_info['original_data']['raman_shift']
                                                            orig_intensity = fit_info['original_data']['intensity']
                                                            
                                                            # If background was applied, get the processed intensity but keep original x-axis
                                                            if fit_info.get('background_applied', False):
                                                                processed_intensity = fit_info['processed_data']['intensity']
                                                                plot_intensity = processed_intensity
                                                            else:
                                                                plot_intensity = orig_intensity
                                                            
                                                            fig.add_trace(go.Scatter(
                                                                x=orig_raman_shift, 
                                                                y=plot_intensity,
                                                                mode='markers', 
                                                                name='Original Data',
                                                                marker=dict(size=4, color='black')
                                                            ))
                                                            
                                                            # Add fitted curve - ensure we're using the full range of original x values
                                                            y_fit = multi_lorentzian(orig_raman_shift, *popt)
                                                            fig.add_trace(go.Scatter(
                                                                x=orig_raman_shift, 
                                                                y=y_fit,
                                                                mode='lines', 
                                                                name='Fitted Curve',
                                                                line=dict(color='red', width=2)
                                                            ))
                                                            
                                                            # Update layout - ensure axis range is set to show all data
                                                            fig.update_layout(
                                                                xaxis_title="Raman Shift (cm⁻¹)",
                                                                yaxis_title="Intensity",
                                                                height=400,
                                                                xaxis=dict(
                                                                    range=[min(orig_raman_shift), max(orig_raman_shift)]
                                                                )
                                                            )
                                                            st.plotly_chart(fig, use_container_width=True)
                                                        else:
                                                            st.warning("Original fit data not available")
                                                else:
                                                    # Use current parameters to display fit
                                                    popt = st.session_state.point_fit_params
                                                    fit_info = None
                                                
                                                # Get the data for displaying current edited fit
                                                if not show_original_fit or 'point_fit_result' not in st.session_state:
                                                    st.subheader("Current Edited Fit")
                                                    if 'processed_point_data' in st.session_state:
                                                        display_data = st.session_state.processed_point_data
                                                    else:
                                                        display_data = original_point_data
                                                    
                                                    # Show the fit plot
                                                    st.write("Peak Fit Visualization:")
                                                    show_fit_plot(display_data, popt, st.session_state.num_peaks, fit_info=fit_info)
                                                    
                                                    # Show fit statistics if available
                                                    if fit_info:
                                                        st.write("Fit Statistics:")
                                                        st.info(f"R-squared: {fit_info.get('r_squared', 'N/A'):.4f}")
                                        else:
                                            st.info("No fit parameters available. Please fit peaks in the 'Peak Fitting' tab first.")
                                            
                                            # Show raw spectrum as fallback
                                            fig = go.Figure()
                                            fig.add_trace(go.Scatter(
                                                x=original_point_data['Raman_shift'],
                                                y=original_point_data['Intensity'],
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
                        
                    # Add method comparison section
                    if LMFIT_AVAILABLE:
                        with st.expander("Compare Fitting Methods", expanded=False):
                            st.write("Compare curve_fit and lmfit on a sample spectrum")
                            
                            if st.button("Run Method Comparison"):
                                # Get a sample spectrum for comparison
                                x_pos = st.session_state.get('viz_x', 0)
                                y_pos = st.session_state.get('viz_y', 0)
                                point_data = get_spectrum_from_point(st.session_state.data, x_pos, y_pos)
                                
                                if not point_data.empty:
                                    # Default to 3 peaks for comparison
                                    comparison_num_peaks = 3
                                    
                                    # Generate initial parameters
                                    detected_peaks = detect_peaks(
                                        point_data['Raman_shift'].values,
                                        point_data['Intensity'].values
                                    )
                                    
                                    comparison_params = []
                                    for i, peak in enumerate(detected_peaks[:comparison_num_peaks]):
                                        comparison_params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
                                    
                                    # Add global baseline
                                    comparison_params.append(np.min(point_data['Intensity']))
                                    
                                    # Run comparison
                                    comparison_results = compare_fitting_methods(
                                        point_data['Raman_shift'].values,
                                        point_data['Intensity'].values,
                                        comparison_params,
                                        min(comparison_num_peaks, len(detected_peaks))
                                    )
                                    
                                    # Display comparison results
                                    st.subheader("Fitting Method Comparison")
                                    
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.write("**curve_fit (SciPy)**")
                                        st.write(f"Time: {comparison_results['curve_fit']['time']:.3f} seconds")
                                        st.write(f"R²: {comparison_results['curve_fit']['r_squared']:.4f}")
                                        st.write(f"RMSE: {comparison_results['curve_fit']['rmse']:.4f}")
                                    
                                    with col2:
                                        st.write("**lmfit**")
                                        st.write(f"Time: {comparison_results['lmfit']['time']:.3f} seconds")
                                        st.write(f"R²: {comparison_results['lmfit']['r_squared']:.4f}")
                                        st.write(f"RMSE: {comparison_results['lmfit']['rmse']:.4f}")
                                        if 'stats' in comparison_results['lmfit']:
                                            st.write(f"Reduced χ²: {comparison_results['lmfit']['stats'].get('redchi', 'N/A')}")
                                    
                                    # Create comparison plot
                                    curve_fit_y = multi_lorentzian(point_data['Raman_shift'].values, *comparison_results['curve_fit']['popt'])
                                    lmfit_y = multi_lorentzian(point_data['Raman_shift'].values, *comparison_results['lmfit']['popt'])
                                    
                                    fig = go.Figure()
                                    fig.add_trace(go.Scatter(
                                        x=point_data['Raman_shift'], 
                                        y=point_data['Intensity'], 
                                        mode='markers', 
                                        name='Data',
                                        marker=dict(size=4, color='black')
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=point_data['Raman_shift'], 
                                        y=curve_fit_y, 
                                        mode='lines', 
                                        name='curve_fit',
                                        line=dict(color='blue', width=2)
                                    ))
                                    
                                    fig.add_trace(go.Scatter(
                                        x=point_data['Raman_shift'], 
                                        y=lmfit_y, 
                                        mode='lines', 
                                        name='lmfit',
                                        line=dict(color='red', width=2, dash='dash')
                                    ))
                                    
                                    fig.update_layout(
                                        title="Fitting Method Comparison",
                                        xaxis_title="Raman Shift (cm⁻¹)",
                                        yaxis_title="Intensity",
                                        height=400
                                    )
                                    
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Calculate and show residuals
                                    residuals_fig = go.Figure()
                                    
                                    residuals_fig.add_trace(go.Scatter(
                                        x=point_data['Raman_shift'], 
                                        y=point_data['Intensity'] - curve_fit_y, 
                                        mode='lines', 
                                        name='curve_fit residuals',
                                        line=dict(color='blue')
                                    ))
                                    
                                    residuals_fig.add_trace(go.Scatter(
                                        x=point_data['Raman_shift'], 
                                        y=point_data['Intensity'] - lmfit_y, 
                                        mode='lines', 
                                        name='lmfit residuals',
                                        line=dict(color='red', dash='dash')
                                    ))
                                    
                                    residuals_fig.update_layout(
                                        title="Fit Residuals",
                                        xaxis_title="Raman Shift (cm⁻¹)",
                                        yaxis_title="Residuals",
                                        height=300
                                    )
                                    
                                    st.plotly_chart(residuals_fig, use_container_width=True)
                                    
                                    st.write("""
                                    **Interpretation:**
                                    - **lmfit** typically provides more robust fits with better handling of parameter constraints
                                    - **lmfit** offers better statistics and diagnostic information about the fit quality
                                    - **curve_fit** may be faster for simpler cases but can struggle with complex multi-peak scenarios
                                    - The residuals plot shows which method produces smaller errors across the spectrum
                                    """)
                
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
                        for i in range(map_data.shape[0]):
                            for j in range(map_data.shape[1]):
                                x_val = st.session_state.map_results[x_param].iloc[i, j]
                                y_val = st.session_state.map_results[y_param].iloc[i, j]
                                
                                if not pd.isna(x_val) and not pd.isna(y_val):
                                    point = {
                                        'x': x_val,
                                        'y': y_val,
                                        'point_x': j,  # x coordinate in the map
                                        'point_y': i   # y coordinate in the map
                                    }
                                    
                                    # Add color if selected
                                    if color_param != "None":
                                        point['color'] = st.session_state.map_results[color_param].iloc[i, j]
                                    
                                    scatter_data.append(point)
                        
                        # Create DataFrame
                        scatter_df = create_scatter_data(st.session_state.map_results, x_param, y_param, 
                                color_param if color_param != "None" else None)
                        
                        # Add colorbar controls for the scatter plot
                        if color_param != "None":
                            st.write("Colorbar Range for Scatter Plot:")
                            color_min = np.nanmin(scatter_df['color']) if not scatter_df.empty else 0
                            color_max = np.nanmax(scatter_df['color']) if not scatter_df.empty else 1
                            
                            col1, col2 = st.columns(2)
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
                                
                            # Select colorscale
                            colorscale = st.selectbox(
                                "Color scale", 
                                ["viridis", "plasma", "inferno", "magma", "cividis", 
                                 "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                                index=0,
                                key="scatter_colorscale"
                            )
                        
                        # Create scatter plot
                        if color_param == "None":
                            fig = px.scatter(
                                scatter_df, 
                                x='x', 
                                y='y',
                                labels={
                                    'x': x_param,
                                    'y': y_param
                                },
                                title=f"{y_param} vs {x_param}"
                            )
                        else:
                            fig = px.scatter(
                                scatter_df, 
                                x='x', 
                                y='y',
                                color='color',
                                color_continuous_scale=colorscale,
                                range_color=[scatter_cmin, scatter_cmax],
                                labels={
                                    'x': x_param,
                                    'y': y_param,
                                    'color': color_param
                                },
                                title=f"{y_param} vs {x_param} (colored by {color_param})"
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
                                x_data = scatter_df['x']
                                y_data = scatter_df['y']
                                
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
                        x = np.array(surface_data.columns, dtype=float)
                        y = np.array(surface_data.index, dtype=float)
                        z = surface_data.values.astype(float)
                        
                        # Handle NaN values by replacing with interpolated values
                        mask = np.isnan(z)
                        if np.any(mask):
                            # Inform the user about NaN values
                            nan_percentage = np.sum(mask) / z.size * 100
                            st.warning(f"Dataset contains {nan_percentage:.1f}% NaN values that will be interpolated for visualization.")
                            
                            # Simple interpolation by replacing NaNs with the mean of non-NaN values
                            z_mean = np.nanmean(z)
                            z[mask] = z_mean

                        # Add colorbar controls for the 3D surface plot
                        st.write("Colorbar Range for 3D Surface Plot:")
                        surface_min = np.nanmin(z)
                        surface_max = np.nanmax(z)

                        col1, col2 = st.columns(2)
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
                            
                        # Select colorscale for the 3D plot
                        surface_colorscale = st.selectbox(
                            "Color scale for 3D plot", 
                            ["viridis", "plasma", "inferno", "magma", "cividis", 
                            "turbo", "RdBu", "RdYlBu", "spectral", "jet"],
                            index=0,
                            key="surface_colorscale"
                        )

                        # Add axis range controls for the 3D surface plot
                        # X-axis range controls
                        st.write("X-Axis Range for 3D Surface Plot:")
                        x_min = np.min(x)
                        x_max = np.max(x)

                        col1, col2 = st.columns(2)
                        with col1:
                            x_axis_min = st.number_input(
                                "X-Axis Min", 
                                value=float(x_min),
                                key=f"x_axis_min_{surface_param}"
                            )
                        with col2:
                            x_axis_max = st.number_input(
                                "X-Axis Max", 
                                value=float(x_max),
                                key=f"x_axis_max_{surface_param}"
                            )

                        # Y-axis range controls
                        st.write("Y-Axis Range for 3D Surface Plot:")
                        y_min = np.min(y)
                        y_max = np.max(y)

                        col1, col2 = st.columns(2)
                        with col1:
                            y_axis_min = st.number_input(
                                "Y-Axis Min", 
                                value=float(y_min),
                                key=f"y_axis_min_{surface_param}"
                            )
                        with col2:
                            y_axis_max = st.number_input(
                                "Y-Axis Max", 
                                value=float(y_max),
                                key=f"y_axis_max_{surface_param}"
                            )

                        # Z-axis range controls
                        st.write("Z-Axis Range for 3D Surface Plot:")
                        z_min = np.nanmin(surface_data.values)
                        z_max = np.nanmax(surface_data.values)

                        col1, col2 = st.columns(2)
                        with col1:
                            z_axis_min = st.number_input(
                                "Z-Axis Min", 
                                value=float(z_min),
                                key=f"z_axis_min_{surface_param}"
                            )
                        with col2:
                            z_axis_max = st.number_input(
                                "Z-Axis Max", 
                                value=float(z_max),
                                key=f"z_axis_max_{surface_param}"
                            )

                        try:
                            # Check for regular grid and create meshgrid if needed
                            is_regular_grid = (len(np.unique(np.diff(x))) <= 1) and (len(np.unique(np.diff(y))) <= 1)
                            
                            if not is_regular_grid:
                                st.info("Non-uniform grid detected. Creating interpolated surface.")
                                # Create a regular grid for interpolation
                                x_new = np.linspace(min(x), max(x), 50)
                                y_new = np.linspace(min(y), max(y), 50)
                                x_mesh, y_mesh = np.meshgrid(x_new, y_new)
                                
                                # Prepare data for interpolation (remove NaN values)
                                x_flat = np.array([])
                                y_flat = np.array([])
                                z_flat = np.array([])
                                
                                for i in range(len(y)):
                                    for j in range(len(x)):
                                        if not np.isnan(z[i, j]):
                                            x_flat = np.append(x_flat, x[j])
                                            y_flat = np.append(y_flat, y[i])
                                            z_flat = np.append(z_flat, z[i, j])
                                
                                # Use griddata for interpolation if we have enough valid points
                                if len(z_flat) > 3:
                                    from scipy.interpolate import griddata
                                    points = np.column_stack((x_flat, y_flat))
                                    z_interp = griddata(points, z_flat, (x_mesh, y_mesh), method='cubic', fill_value=np.nan)
                                    
                                    # Fall back to linear interpolation for any remaining NaNs
                                    mask = np.isnan(z_interp)
                                    if np.any(mask):
                                        z_linear = griddata(points, z_flat, (x_mesh, y_mesh), method='linear', fill_value=np.nan)
                                        z_interp[mask] = z_linear[mask]
                                    
                                    # Create surface plot with interpolated data
                                    fig = go.Figure(data=[go.Surface(
                                        z=z_interp,
                                        x=x_new,
                                        y=y_new,
                                        colorscale=surface_colorscale,
                                        cmin=surface_cmin,
                                        cmax=surface_cmax,
                                        contours=dict(
                                            z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project=dict(z=True))
                                        )
                                    )])
                                else:
                                    st.warning("Not enough valid data points for interpolation. Displaying scatter plot instead.")
                                    # Fall back to scatter plot for insufficient data
                                    fig = go.Figure(data=[go.Scatter3d(
                                        x=x_flat,
                                        y=y_flat, 
                                        z=z_flat,
                                        mode='markers',
                                        marker=dict(
                                            size=4,
                                            color=z_flat,
                                            colorscale=surface_colorscale,
                                            cmin=surface_cmin,
                                            cmax=surface_cmax,
                                            opacity=0.8
                                        )
                                    )])
                            else:
                                # For regular grids, use Surface plot
                                fig = go.Figure(data=[go.Surface(
                                    z=z, 
                                    x=x, 
                                    y=y,
                                    colorscale=surface_colorscale,
                                    cmin=surface_cmin,
                                    cmax=surface_cmax,
                                    contours=dict(
                                        z=dict(show=True, usecolormap=True, highlightcolor="limegreen", project=dict(z=True))
                                    )
                                )])
    
                            # Update layout with all axis ranges
                            fig.update_layout(
                                title=f"3D Surface Plot of {surface_param}",
                                scene=dict(
                                    xaxis=dict(range=[x_axis_min, x_axis_max], title="X Position"),
                                    yaxis=dict(range=[y_axis_min, y_axis_max], title="Y Position"),
                                    zaxis=dict(range=[z_axis_min, z_axis_max], title=surface_param)
                                ),
                                height=700
                            )
    
                            # Add camera controls for better viewing angles
                            st.write("3D View Controls:")
                            eye_x = st.slider("Camera X", -2.5, 2.5, 1.25, 0.05, key=f"eye_x_{surface_param}")
                            eye_y = st.slider("Camera Y", -2.5, 2.5, 1.25, 0.05, key=f"eye_y_{surface_param}")
                            eye_z = st.slider("Camera Z", -2.5, 2.5, 0.5, 0.05, key=f"eye_z_{surface_param}")
    
                            # Update camera position
                            fig.update_layout(
                                scene_camera=dict(
                                    eye=dict(x=eye_x, y=eye_y, z=eye_z)
                                )
                            )
    
                            # Show 3D plot
                            st.plotly_chart(fig, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"Error creating 3D visualization: {str(e)}")
                            st.exception(e)
                            st.info("Try adjusting the plot settings or selecting a different parameter.")
                        
                        # Add option to save the current results
                        st.subheader("Export Results")
                        export_format = st.selectbox("Export format", ["CSV", "Excel", "JSON"])
                        
                        if st.button("Export Analysis Results"):
                            # Create a temporary directory to store exports
                            with tempfile.TemporaryDirectory() as temp_dir:
                                export_path = os.path.join(temp_dir, f"raman_analysis_{surface_param}")
                                
                                if export_format == "CSV":
                                    # Export all parameters to CSV
                                    for param, data in st.session_state.map_results.items():
                                        param_path = f"{export_path}_{param}.csv"
                                        data.to_csv(param_path)
                                    
                                    # Create a zip file with all CSVs
                                    zip_path = f"{export_path}.zip"
                                    import zipfile
                                    with zipfile.ZipFile(zip_path, 'w') as zipf:
                                        for param in st.session_state.map_results.keys():
                                            param_path = f"{export_path}_{param}.csv"
                                            zipf.write(param_path, os.path.basename(param_path))
                                    
                                    # Read the zip file
                                    with open(zip_path, 'rb') as f:
                                        zip_data = f.read()
                                    
                                    # Offer download
                                    b64 = base64.b64encode(zip_data).decode()
                                    href = f'<a href="data:application/zip;base64,{b64}" download="raman_analysis.zip">Download ZIP file</a>'
                                    st.markdown(href, unsafe_allow_html=True)
                                
                                elif export_format == "Excel":
                                    # Export all parameters to Excel sheets
                                    excel_path = f"{export_path}.xlsx"
                                    with pd.ExcelWriter(excel_path) as writer:
                                        for param, data in st.session_state.map_results.items():
                                            data.to_excel(writer, sheet_name=param[:31])  # Excel sheet names limited to 31 chars
                                    
                                    # Read the Excel file
                                    with open(excel_path, 'rb') as f:
                                        excel_data = f.read()
                                    
                                    # Offer download
                                    b64 = base64.b64encode(excel_data).decode()
                                    href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="raman_analysis.xlsx">Download Excel file</a>'
                                    st.markdown(href, unsafe_allow_html=True)
                                
                                elif export_format == "JSON":
                                    # Export to JSON (convert to nested dict first)
                                    json_data = {}
                                    for param, data in st.session_state.map_results.items():
                                        json_data[param] = data.to_dict()
                                    
                                    # Add metadata
                                    json_data['metadata'] = {
                                        'material': material_name if 'material_name' in locals() else "Unknown",
                                        'timestamp': pd.Timestamp.now().isoformat(),
                                        'num_peaks': st.session_state.num_peaks,
                                        'spectrum_range': [
                                            float(st.session_state.data['Raman_shift'].min()),
                                            float(st.session_state.data['Raman_shift'].max())
                                        ]
                                    }
                                    
                                    # Convert to JSON string
                                    json_str = json.dumps(json_data)
                                    
                                    # Offer download
                                    b64 = base64.b64encode(json_str.encode()).decode()
                                    href = f'<a href="data:application/json;base64,{b64}" download="raman_analysis.json">Download JSON file</a>'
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
