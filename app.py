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
# Import peak tracking functionality for more robust map fitting
try:
    from peak_tracker import PeakTracker
    PEAK_TRACKER_AVAILABLE = True
except ImportError:
    PEAK_TRACKER_AVAILABLE = False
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

# Custom loading spinner with GIF
from contextlib import contextmanager

@contextmanager
def custom_spinner(text="Loading..."):
    """
    Custom loading spinner that displays an infinite-loop GIF with progress bar.
    Usage: with custom_spinner("Loading data..."):
               # your code here
    """
    # Create a placeholder for the loading GIF
    placeholder = st.empty()

    try:
        # Display loading GIF centered on page
        with placeholder.container():
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                # Use the pre-fixed GIF with infinite loop
                gif_path = "Loading_page_loop.gif"

                # Fallback to original if loop version doesn't exist
                if not os.path.exists(gif_path):
                    gif_path = "Loading_page.gif"

                if os.path.exists(gif_path):
                    # Display GIF using native Streamlit
                    st.image(gif_path, use_container_width=True)

                    # Display loading text
                    if text:
                        st.markdown(
                            f"<h3 style='text-align: center; color: #1f77b4; margin-top: 20px;'>{text}</h3>",
                            unsafe_allow_html=True
                        )

                    # Add indeterminate progress bar
                    st.markdown(
                        """
                        <style>
                        .loading-bar-container {
                            width: 100%;
                            height: 8px;
                            background-color: #e0e0e0;
                            border-radius: 4px;
                            overflow: hidden;
                            margin: 20px 0;
                        }
                        .loading-bar {
                            width: 30%;
                            height: 100%;
                            background: linear-gradient(90deg, #1f77b4, #4dabf7, #1f77b4);
                            background-size: 200% 100%;
                            animation: loading 1.5s ease-in-out infinite;
                            border-radius: 4px;
                        }
                        @keyframes loading {
                            0% { transform: translateX(-100%); }
                            100% { transform: translateX(400%); }
                        }
                        </style>
                        <div class="loading-bar-container">
                            <div class="loading-bar"></div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    # Fallback to default spinner if GIF not found
                    st.spinner(text)

        yield  # Execute the code block

    finally:
        # Clear the loading GIF and progress bar
        placeholder.empty()

# Set page configuration for wide layout with custom theme
st.set_page_config(
    page_title="Advanced Raman Spectra Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/raman-analysis',
        'Report a bug': "https://github.com/yourusername/raman-analysis/issues",
        'About': "# Advanced Raman Spectra Analysis\nAI-powered spectroscopy analysis tool with advanced peak fitting and mapping capabilities."
    }
)

# Custom CSS for better UI/UX
st.markdown("""
<style>
    /* Main improvements */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Better headers */
    h1 {
        color: #1f77b4;
        font-weight: 600;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 1.5rem;
    }

    h2 {
        color: #2c3e50;
        font-weight: 500;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }

    h3 {
        color: #34495e;
        font-weight: 500;
    }

    /* Info boxes */
    .stAlert {
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }

    /* Better buttons */
    .stButton>button {
        border-radius: 6px;
        font-weight: 500;
        padding: 0.5rem 1.5rem;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }

    /* Metrics styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 600;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        color: #7f8c8d;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        background-color: #f8f9fa;
        border-radius: 6px;
        font-weight: 500;
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #1f77b4, #2ecc71);
    }

    /* Sidebar improvements */
    .css-1d391kg {
        padding-top: 2rem;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 6px 6px 0 0;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
    }

    /* Input styling */
    .stTextInput>div>div>input, .stNumberInput>div>div>input {
        border-radius: 6px;
    }

    /* Success/Error/Warning boxes */
    .element-container .stSuccess {
        background-color: #d4edda;
        border-left: 4px solid #28a745;
    }

    .element-container .stError {
        background-color: #f8d7da;
        border-left: 4px solid #dc3545;
    }

    .element-container .stWarning {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
    }

    .element-container .stInfo {
        background-color: #d1ecf1;
        border-left: 4px solid #17a2b8;
    }
</style>
""", unsafe_allow_html=True)

# Load MathJax for LaTeX rendering in Plotly charts
st.markdown("""
<script type="text/javascript" id="MathJax-script" async
  src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js">
</script>
<script>
window.MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']]
  },
  svg: {
    fontCache: 'global'
  }
};
</script>
""", unsafe_allow_html=True)

# Suppress harmless warnings from lmfit and uncertainties
import warnings
warnings.filterwarnings('ignore', message='.*does not match any arguments of the model function.*')
warnings.filterwarnings('ignore', message='.*UFloat objects with std_dev==0.*')

# -------------------- LaTeX Helper Function --------------------

def format_latex_for_plotly(text: str) -> str:
    """
    Convert LaTeX or LaTeX-like syntax to Plotly-compatible format.
    Uses HTML tags for subscripts/superscripts which work more reliably than LaTeX in Plotly.

    Args:
        text: Input text that may contain LaTeX syntax

    Returns:
        Properly formatted text for Plotly rendering with HTML tags
    """
    if not text or not isinstance(text, str):
        return text

    # If already wrapped in $...$, extract the content
    if text.strip().startswith('$') and text.strip().endswith('$'):
        text = text.strip()[1:-1]  # Remove $ delimiters

    # Convert common LaTeX patterns to HTML
    import re

    # Convert subscripts: _{text} or _single -> <sub>text</sub>
    text = re.sub(r'_\{([^}]+)\}', r'<sub>\1</sub>', text)
    text = re.sub(r'_([A-Za-z0-9])', r'<sub>\1</sub>', text)

    # Convert superscripts: ^{text} or ^single -> <sup>text</sup>
    text = re.sub(r'\^\{([^}]+)\}', r'<sup>\1</sup>', text)
    text = re.sub(r'\^([A-Za-z0-9\-+])', r'<sup>\1</sup>', text)

    # Convert common Greek letters
    greek_letters = {
        r'\\alpha': 'α', r'\\beta': 'β', r'\\gamma': 'γ', r'\\delta': 'δ',
        r'\\epsilon': 'ε', r'\\zeta': 'ζ', r'\\eta': 'η', r'\\theta': 'θ',
        r'\\lambda': 'λ', r'\\mu': 'μ', r'\\nu': 'ν', r'\\pi': 'π',
        r'\\rho': 'ρ', r'\\sigma': 'σ', r'\\tau': 'τ', r'\\phi': 'φ',
        r'\\chi': 'χ', r'\\psi': 'ψ', r'\\omega': 'ω',
        r'\\Gamma': 'Γ', r'\\Delta': 'Δ', r'\\Theta': 'Θ', r'\\Lambda': 'Λ',
        r'\\Xi': 'Ξ', r'\\Pi': 'Π', r'\\Sigma': 'Σ', r'\\Phi': 'Φ',
        r'\\Psi': 'Ψ', r'\\Omega': 'Ω'
    }

    for latex, unicode_char in greek_letters.items():
        text = text.replace(latex, unicode_char)

    return text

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
    
    # Check for session state overrides (user controls)
    if 'peak_sensitivity' in st.session_state:
        prominence = st.session_state.peak_sensitivity
    if 'min_peak_width' in st.session_state:
        width = st.session_state.min_peak_width
    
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
    if data is None or data.empty:
        return pd.DataFrame()
        
    # Check if required columns exist
    required_cols = ['x', 'y', 'Raman_shift']
    if not all(col in data.columns for col in required_cols):
        # Try case-insensitive match
        data_cols_lower = {str(col).lower(): col for col in data.columns}
        if all(req.lower() in data_cols_lower for req in required_cols):
            # Map to correct column names
            actual_x = data_cols_lower['x']
            actual_y = data_cols_lower['y']
            actual_shift = data_cols_lower['raman_shift']
            point_data = data[(data[actual_x] == x) & (data[actual_y] == y)].sort_values(actual_shift)
            return point_data
            
        # Fallback for integer columns (0=x, 1=y, 2=shift, 3=intensity)
        if len(data.columns) >= 3 and all(isinstance(c, int) for c in data.columns[:3]):
             point_data = data[(data[0] == x) & (data[1] == y)].sort_values(2)
             # Rename for consistency
             point_data = point_data.rename(columns={0: 'x', 1: 'y', 2: 'Raman_shift', 3: 'Intensity'})
             return point_data
             
        return pd.DataFrame()

    point_data = data[(data['x'] == x) & (data['y'] == y)].sort_values('Raman_shift')
    return point_data

def get_spectrum_range(data: pd.DataFrame) -> Tuple[float, float]:
    """Get the range of Raman shifts in the data."""
    min_shift = data['Raman_shift'].min()
    max_shift = data['Raman_shift'].max()
    return min_shift, max_shift

# -------------------- Interactive Peak Selection UI --------------------

def create_interactive_peak_plot(raman_shift, intensity, detected_peaks=None, selected_peaks=None, title="Interactive Peak Selection"):
    """Create a clean plot showing only selected peaks as green stars."""
    fig = go.Figure()

    # Main spectrum - clean and simple
    fig.add_trace(go.Scatter(
        x=raman_shift,
        y=intensity,
        mode='lines',
        name='Spectrum',
        line=dict(color='#1f77b4', width=2.5),
        hovertemplate='<b>Shift:</b> %{x:.1f} cm⁻¹<br><b>Intensity:</b> %{y:.1f}<extra></extra>'
    ))

    # ONLY show selected peaks as green stars (no red diamonds)
    if selected_peaks and len(selected_peaks) > 0:
        fig.add_trace(go.Scatter(
            x=[p['position'] for p in selected_peaks],
            y=[p['height'] for p in selected_peaks],
            mode='markers',
            name='Selected Peaks',
            marker=dict(
                size=18,
                color='#2ecc71',
                symbol='star',
                line=dict(width=2, color='white')
            ),
            hovertemplate='<b>✓ Selected:</b> %{x:.1f} cm⁻¹<extra></extra>'
        ))

    # Increased height for better visibility
    fig.update_layout(**create_enhanced_plot_layout(title=title, height=600))

    return fig

def create_material_presets():
    """Return common material presets for quick peak selection."""
    return {
        "Graphene / Graphite": {
            "peaks": [
                {"position": 1350, "name": "D band", "width": 50},
                {"position": 1580, "name": "G band", "width": 30},
                {"position": 2700, "name": "2D band", "width": 80}
            ],
            "description": "Characteristic peaks for graphene and graphite"
        },
        "Silicon": {
            "peaks": [
                {"position": 520, "name": "Si-Si", "width": 10}
            ],
            "description": "Main silicon peak"
        },
        "Diamond": {
            "peaks": [
                {"position": 1332, "name": "C-C", "width": 5}
            ],
            "description": "Sharp diamond peak"
        },
        "Carbon Nanotubes": {
            "peaks": [
                {"position": 1350, "name": "D band", "width": 50},
                {"position": 1580, "name": "G band", "width": 20},
                {"position": 2600, "name": "G' band", "width": 60}
            ],
            "description": "Typical CNT spectrum"
        },
        "Custom": {
            "peaks": [],
            "description": "Define your own peaks"
        }
    }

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
    # Use session state sensitivity if available, otherwise default to 0.05
    sensitivity = st.session_state.get('peak_sensitivity', 0.05)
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
    has_manual_params = any(params[f'p{i}_center'].value != 1000 + (i-1)*100 for i in range(1, num_peaks + 1))
    
    if not has_manual_params and len(detected_peaks) >= num_peaks:
        strategy1 = params.copy()
        for i in range(1, num_peaks + 1):
            peak = detected_peaks[i-1]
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
        idx = (i-1) * 4
        params.add(f'p{i}_amplitude', value=popt[idx], min=0)
        params.add(f'p{i}_center', value=popt[idx + 1], min=0)
        params.add(f'p{i}_sigma', value=popt[idx + 2], min=0.1, max=100)
        params.add(f'p{i}_baseline', value=popt[idx + 3], min=0)
    
    # Add global baseline
    params.add('global_baseline', value=popt[-1], min=0)
    
    return params

# lmfit-based version of fit_multi_peaks
def evaluate_fit_quality(fit_result, raman_shift, intensity, expected_peaks, num_peaks):
    """Evaluate the quality of a fit based on statistical measures and expected peaks."""
    # Calculate predicted values
    popt = convert_lmfit_result_to_popt(fit_result, num_peaks)
    y_fit = multi_lorentzian(raman_shift, *popt)
    
    # Calculate R² and RMSE
    ss_total = np.sum((intensity - np.mean(intensity)) ** 2)
    ss_residual = np.sum((intensity - y_fit) ** 2)
    r_squared = 1 - (ss_residual / ss_total) if ss_total > 0 else 0
    rmse = np.sqrt(np.mean((intensity - y_fit) ** 2))
    
    # Calculate baseline score - penalize high baselines
    baseline_penalty = fit_result.params['global_baseline'].value / np.max(intensity) * 5
    
    # Extract peak parameters
    fitted_peaks = []
    for i in range(num_peaks):
        amp = fit_result.params[f'p{i+1}_amplitude'].value
        pos = fit_result.params[f'p{i+1}_center'].value
        width = fit_result.params[f'p{i+1}_sigma'].value
        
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
    score = fit_result.redchi + (1 - r_squared) * 10 + rmse / np.max(intensity) * 10 + missing_peaks * 5 + baseline_penalty
    
    return score

def robust_multi_peak_fit(raman_shift, intensity, initial_params=None, num_peaks=None, max_iterations=5, use_rigid_constraints=False, rigid_constraints=None):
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
        return robust_multi_peak_fit_lmfit(raman_shift, intensity, initial_params, num_peaks, max_iterations, use_rigid_constraints, rigid_constraints)
    else:
        # Fall back to scipy curve_fit
        return fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks, use_rigid_constraints, rigid_constraints)

def robust_multi_peak_fit_lmfit(raman_shift, intensity, initial_params=None, num_peaks=None, max_iterations=5, use_rigid_constraints=False, rigid_constraints=None):
    """Robust multi-peak fitting using lmfit with advanced multiple optimization strategies and adaptive parameter adjustment."""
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
        # Use passed arguments if provided, otherwise fallback to session state (for backward compatibility/direct calls)
        if rigid_constraints is None:
             # Fallback to session state only if not explicitly passed (e.g. single spectrum fit)
             # But for map analysis, we expect them to be passed
             try:
                 use_rigid = st.session_state.get('use_rigid_constraints', False)
                 rigid_cons = st.session_state.get('peak_constraints', {})
             except:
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
                params[f'{prefix}amplitude'].value = np.clip(current_val,
                                                               params[f'{prefix}amplitude'].min,
                                                               params[f'{prefix}amplitude'].max)

            # Position constraints
            if f'{prefix}center' in params:
                if use_rigid and peak_idx in rigid_constraints:
                    # Apply rigid constraints
                    pos_min, pos_max = rigid_constraints[peak_idx]['position']
                    params[f'{prefix}center'].min = pos_min
                    params[f'{prefix}center'].max = pos_max
                else:
                    margin = (np.max(raman_shift) - np.min(raman_shift)) * 0.05
                    params[f'{prefix}center'].min = np.min(raman_shift) - margin
                    params[f'{prefix}center'].max = np.max(raman_shift) + margin

            # Width constraints: physically reasonable
            if f'{prefix}sigma' in params:
                if use_rigid and peak_idx in rigid_constraints:
                    # Apply rigid constraints
                    width_min, width_max = rigid_constraints[peak_idx]['width']
                    params[f'{prefix}sigma'].min = width_min
                    params[f'{prefix}sigma'].max = width_max
                else:
                    params[f'{prefix}sigma'].min = 0.2
                    params[f'{prefix}sigma'].max = min(50, (np.max(raman_shift) - np.min(raman_shift)) / 3)
                
                # Ensure initial width is reasonable
                current_width = params[f'{prefix}sigma'].value
                params[f'{prefix}sigma'].value = np.clip(current_width,
                                                          params[f'{prefix}sigma'].min,
                                                          params[f'{prefix}sigma'].max)

            # Baseline constraints
            if f'{prefix}baseline' in params:
                params[f'{prefix}baseline'].min = 0
                params[f'{prefix}baseline'].max = intensity_mean * 0.3

        # Global baseline
        if 'global_baseline' in params:
            params['global_baseline'].min = 0
            params['global_baseline'].max = max(intensity_mean, intensity_min + np.std(intensity))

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
                    score = evaluate_fit_quality(result, raman_shift, intensity, expected_peaks, num_peaks)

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
                    pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1)
                    init_array.extend([intensity_range * 0.5, pos, 5.0, 0.0])
                init_array.append(intensity_min)
                return np.array(init_array), {'success': False, 'message': 'All fitting methods failed', 'r_squared': 0.0}
            else:
                return initial_params, {'success': False, 'message': 'All fitting methods failed', 'r_squared': 0.0}

        # Convert result back to popt format
        popt = convert_lmfit_result_to_popt(best_result, num_peaks)

        # Calculate R-squared for additional quality metric
        fit_intensity = multi_lorentzian(raman_shift, *popt)
        ss_tot = np.sum((intensity - np.mean(intensity))**2)
        ss_res = np.sum((intensity - fit_intensity)**2)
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
                'amplitude': best_result.params[f'p{i+1}_amplitude'].value,
                'position': best_result.params[f'p{i+1}_center'].value,
                'width': best_result.params[f'p{i+1}_sigma'].value,
                'fwhm': 2 * best_result.params[f'p{i+1}_sigma'].value
            })

        return popt, fit_info

    except Exception as e:
        # Generate reasonable fallback parameters
        expected_params = num_peaks * 4 + 1 if num_peaks else 5
        intensity_range = np.max(intensity) - np.min(intensity) if len(intensity) > 0 else 1
        intensity_min = np.min(intensity) if len(intensity) > 0 else 0

        fallback_params = []
        for i in range(num_peaks if num_peaks else 1):
            pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / ((num_peaks if num_peaks else 1) + 1)
            fallback_params.extend([intensity_range * 0.3, pos, 5.0, 0.0])
        fallback_params.append(intensity_min)

        return np.array(fallback_params), {'success': False, 'message': str(e), 'r_squared': 0.0}



# Enhanced version of analyze_multi_peak_map using lmfit
def analyze_multi_peak_map_lmfit(data, peak_params, num_peaks, _progress_callback=None, use_reference_point=True, 
                                background_params=None, excluded_regions=None):
    """Analyze a map using advanced multi-peak fitting with enhanced robustness for map data.
    
    This function uses a sophisticated multi-pass approach for reliable peak tracking across the map:
    1. First pass - establish peak positions across map with simplified models
    2. Second pass - use neighbor consensus to propagate parameters
    3. Position anchoring - constrains peak positions to maintain consistency
    4. Adaptive bounds - uses neighboring fit results to constrain parameters
    5. Quality filtering - prioritizes high-quality fits for parameter propagation
    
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
        
        # Calculate grid size for intelligent parameter sharing
        x_values = sorted(set(x for x, y in all_coords))
        y_values = sorted(set(y for x, y in all_coords))
        x_step = x_values[1] - x_values[0] if len(x_values) > 1 else 1
        y_step = y_values[1] - y_values[0] if len(y_values) > 1 else 1
        
    # Track multiple reference points for better continuity
    reference_params = None
    reference_point = None
    
    # Initialize peak tracker if available (provides more robust parameter propagation)
    if PEAK_TRACKER_AVAILABLE:
        tracker = PeakTracker(num_peaks, peak_params)
        use_tracker = True
    else:
        # Fall back to simpler tracking
        reference_fits = {}  # Store successful fits by coordinates
        reference_quality = {}  # Track fit quality metrics
        peak_positions_map = {i: [] for i in range(num_peaks)}  # Collect positions for each peak
        use_tracker = False
    
    neighbor_distance = max(x_step, y_step) * 1.5  # Define neighborhood radius
    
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
            
            # Find neighboring reference points for this location
            # Initialize neighbors list (used for fallback logic)
            neighbors = []
            params = None

            # Use advanced peak tracker if available
            if use_tracker and use_reference_point:
                try:
                    # Get optimized initial parameters from our peak tracker
                    params = tracker.get_initial_params((x, y), raman_shift, intensity, initial_lmfit_params.copy())
                except:
                    # If tracker fails, fall through to neighbor-based approach
                    pass

            # Fall back to neighbor-based approach if tracker didn't work
            if params is None and use_reference_point and reference_fits:
                # Calculate distance to each successful reference fit
                for (ref_x, ref_y), ref_data in reference_fits.items():
                    distance = np.sqrt((x - ref_x)**2 + (y - ref_y)**2)
                    # Only consider points within neighborhood radius
                    if distance <= neighbor_distance:
                        quality_score = reference_quality.get((ref_x, ref_y), 999)
                        neighbors.append((distance, quality_score, ref_data))

                # Sort by quality and distance (weighted combination)
                if neighbors:
                    neighbors.sort(key=lambda n: n[0]*0.4 + n[1]*0.6)  # 40% distance, 60% quality
                    # Use the best neighbor's parameters
                    best_neighbor = neighbors[0][2]
                    params = best_neighbor.copy()

            # Final fallback: use initial parameters
            if params is None:
                params = initial_lmfit_params.copy()

                # Initialize with improved peak detection
                try:
                    # First try to detect peaks in this spectrum
                    sensitivity = st.session_state.get('peak_sensitivity', 0.05)
                    detected_peaks = detect_peaks(raman_shift, intensity, adaptive=True, prominence=sensitivity)
                    if detected_peaks:
                        # Found some peaks - use them for better initialization
                        params = initialize_lmfit_params(params, raman_shift, intensity)
                except:
                    # If peak detection fails, use initial parameters as-is
                    pass

            # Adjust parameters if we got them from neighbors (and have neighbors)
            if neighbors and params is not None:

                # Adjust parameters based on this spectrum's characteristics
                current_max = np.max(intensity) - np.min(intensity)

                # Get reference max intensity from first neighbor
                try:
                    neighbor_params = neighbors[0][2]
                    # Calculate reference max from neighbor amplitudes
                    neighbor_max = 0
                    for j in range(1, num_peaks + 1):
                        prefix = f'p{j}_'
                        if f'{prefix}amplitude' in neighbor_params:
                            neighbor_max = max(neighbor_max, neighbor_params[f'{prefix}amplitude'].value)
                    neighbor_max = max(1, neighbor_max)  # Prevent division by zero
                except:
                    neighbor_max = current_max  # Fallback

                # Smart parameter adjustments
                for j in range(1, num_peaks + 1):
                    prefix = f'p{j}_'
                    if f'{prefix}center' in params:
                        # Allow positions to vary but keep within reasonable bounds of reference
                        params[f'{prefix}center'].vary = True

                        # Set reasonable parameter bounds based on spectrum range
                        if f'{prefix}amplitude' in params:
                            # Scale amplitude based on spectrum intensity
                            ref_amp = params[f'{prefix}amplitude'].value
                            scale_factor = current_max / neighbor_max
                            params[f'{prefix}amplitude'].value = ref_amp * scale_factor
                            params[f'{prefix}amplitude'].min = 0
                            params[f'{prefix}amplitude'].max = current_max * 2

                        # Ensure width has reasonable bounds
                        if f'{prefix}sigma' in params:
                            params[f'{prefix}sigma'].min = 0.1
                            params[f'{prefix}sigma'].max = 50.0
            
            # Ensure all parameters exist
            for name in model.param_names:
                if name not in params:
                    params.add(name, value=default_params[name].value, 
                              min=default_params[name].min, 
                              max=default_params[name].max)
            
            # Fit the peaks using our robust multi-peak fitting method
            try:
                # Get initial parameters and convert to array
                init_params = convert_lmfit_result_to_popt(params, num_peaks)
                
                # Use our robust fitting function with multiple optimization strategies
                popt, fit_info = robust_multi_peak_fit_lmfit(
                    raman_shift, 
                    intensity, 
                    init_params, 
                    num_peaks, 
                    max_iterations=3  # Use fewer iterations for map fitting to improve speed
                )
                
                # Calculate fit quality metrics for reference tracking
                fit_quality = 999.0  # Default poor quality
                if 'stats' in fit_info and 'redchi' in fit_info['stats']:
                    fit_quality = fit_info['stats']['redchi']
                elif 'redchi' in fit_info:
                    fit_quality = fit_info['redchi']
                    
                # Add R² to quality metric if available (converts to a penalty, lower is better)
                if 'r_squared' in fit_info:
                    r_squared = fit_info['r_squared']
                    r_squared_penalty = max(0, 1 - r_squared) * 10  # Scale to similar magnitude as redchi
                    fit_quality = (fit_quality + r_squared_penalty) / 2  # Combined metric
                
                # Store this fit as a potential reference for nearby points if it's good
                if fit_info.get('success', False) and fit_quality < 10.0:
                    # Convert parameters to lmfit format for storage
                    params_for_storage = convert_popt_to_lmfit_params(popt, num_peaks)
                    
                    # Store in peak tracker if available, otherwise use simple storage
                    if use_tracker:
                        tracker.add_fit_result((x, y), params_for_storage, fit_quality)
                    else:
                        reference_fits[(x, y)] = params_for_storage
                        reference_quality[(x, y)] = fit_quality
                    
                    # Also update the single reference point if this is better than current best
                    if reference_params is None or fit_quality < reference_quality.get(reference_point, float('inf')):
                        reference_params = params_for_storage
                        reference_point = (x, y)
                        reference_max_intensity = np.max(intensity) - np.min(intensity)
                
                # Create a result object for compatibility with existing code
                result = model.fit(intensity, params, x=raman_shift, method='leastsq')
                
                # Update result parameters with our optimized values
                for j in range(num_peaks):
                    if j*4+3 < len(popt):
                        prefix = f'p{j+1}_'
                        result.params[f'{prefix}amplitude'].value = popt[j*4]
                        result.params[f'{prefix}center'].value = popt[j*4+1]
                        result.params[f'{prefix}sigma'].value = max(0.1, popt[j*4+2])  # Ensure width is at least 0.1
                        result.params[f'{prefix}baseline'].value = popt[j*4+3]
                
                # Set global baseline
                if 'global_baseline' in result.params and len(popt) > num_peaks*4:
                    result.params['global_baseline'].value = popt[-1]
                
                # Update result.redchi from fit_info if available
                if 'stats' in fit_info and 'redchi' in fit_info['stats']:
                    result.redchi = fit_info['stats']['redchi']
                elif 'redchi' in fit_info:
                    result.redchi = fit_info['redchi']
                
                # Store additional quality metrics for reporting
                if 'r_squared' in fit_info:
                    result.r_squared = fit_info['r_squared']
                    
            except Exception as fit_error:
                # Log the error
                print(f"Fit error at point ({x}, {y}): {fit_error}")

                # Use a simpler fit method as fallback
                try:
                    result = model.fit(intensity, params, x=raman_shift, method='nelder',
                                     nan_policy='omit', max_nfev=1000)
                except Exception as fallback_error:
                    # If all else fails, create a minimal result object that mimics lmfit result structure
                    class DummyResult:
                        def __init__(self, parameters):
                            self.params = parameters
                            self.redchi = 999.0
                            self.r_squared = 0.0

                    result = DummyResult(params)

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
            
            # Add R-squared if available
            if hasattr(result, 'r_squared'):
                result_dict['r_squared'] = result.r_squared
            
            results_list.append(result_dict)
            
            # Update progress
            if _progress_callback and i % max(1, total_points // 20) == 0:
                _progress_callback(i / total_points)
                
        except Exception as e:
            # Instead of zeros, use best available fallback parameters
            print(f"Full processing error at point ({x}, {y}): {e}")

            # Try to use reference parameters from neighbors or initial params
            fallback_params = None

            # Strategy 1: Use the best neighboring fit if available
            if use_tracker:
                try:
                    fallback_params = tracker.get_initial_params((x, y), raman_shift, intensity, initial_lmfit_params.copy())
                except:
                    pass
            elif reference_fits:
                # Find closest successful fit
                min_dist = float('inf')
                closest_ref = None
                for (ref_x, ref_y), ref_params in reference_fits.items():
                    dist = np.sqrt((x - ref_x)**2 + (y - ref_y)**2)
                    if dist < min_dist:
                        min_dist = dist
                        closest_ref = ref_params
                if closest_ref:
                    fallback_params = closest_ref

            # Strategy 2: Fall back to initial parameters if no good neighbor
            if fallback_params is None:
                fallback_params = initial_lmfit_params.copy()

            # Extract peak information from fallback parameters
            peak_info = {}
            for j in range(num_peaks):
                prefix = f'p{j+1}_'
                try:
                    # Get values from fallback parameters
                    if hasattr(fallback_params, '__getitem__'):
                        # It's a Parameters object or dict
                        amplitude = fallback_params[f'{prefix}amplitude'].value if f'{prefix}amplitude' in fallback_params else 0.0
                        position = fallback_params[f'{prefix}center'].value if f'{prefix}center' in fallback_params else 0.0
                        width = fallback_params[f'{prefix}sigma'].value if f'{prefix}sigma' in fallback_params else 1.0
                    else:
                        # Shouldn't happen, but fallback to zeros
                        amplitude = 0.0
                        position = 0.0
                        width = 1.0

                    peak_info[f'peak{j+1}_pos'] = position
                    peak_info[f'peak{j+1}_amp'] = amplitude
                    peak_info[f'peak{j+1}_fwhm'] = 2 * abs(width)
                except Exception as extract_error:
                    # Ultimate fallback: use zeros for this peak
                    peak_info[f'peak{j+1}_pos'] = 0.0
                    peak_info[f'peak{j+1}_amp'] = 0.0
                    peak_info[f'peak{j+1}_fwhm'] = 0.0

            # Create result dict with fallback values
            result_dict = {'x': x, 'y': y, **peak_info, 'fit_redchi': 999.0, 'r_squared': 0.0}

            # Calculate ratios if multiple peaks
            if num_peaks > 1:
                for j in range(num_peaks):
                    for k in range(j+1, num_peaks):
                        j_amp = peak_info.get(f'peak{j+1}_amp', 0.0)
                        k_amp = peak_info.get(f'peak{k+1}_amp', 0.0)
                        if k_amp != 0 and j_amp != 0:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = j_amp / k_amp
                        else:
                            result_dict[f'ratio_p{j+1}_p{k+1}'] = np.nan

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
def analyze_peak_map(data, peak_params, num_peaks, progress_bar=None, use_lmfit=True, background_params=None, excluded_regions=None, crop_params=None, use_rigid_constraints=False, rigid_constraints=None):
    """Wrapper function for map analysis that shows a progress bar with improved error handling."""
    def update_progress(progress):
        if progress_bar:
            progress_bar.progress(progress)
    
    with custom_spinner("Processing Raman map..."):
        if progress_bar:
            progress_bar.progress(0)
        
        try:
            # Ensure background_params is properly set
            if background_params is None or background_params.get('method') == 'None':
                # Make sure we explicitly set it to None for the analysis functions
                actual_bg_params = None
            else:
                actual_bg_params = background_params
            
            # Use the unified analyze_multi_peak_map function with parallel processing
            # It will use lmfit or scipy based on the use_lmfit flag
            results = analyze_multi_peak_map(data, peak_params, num_peaks,
                                           _progress_callback=update_progress,
                                           background_params=actual_bg_params,
                                           excluded_regions=excluded_regions,
                                           use_lmfit=use_lmfit,
                                           crop_params=crop_params,
                                           use_rigid_constraints=use_rigid_constraints,
                                           rigid_constraints=rigid_constraints)
            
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

# -------------------- Enhanced Plot Styling --------------------

def create_enhanced_plot_layout(title="", height=500, show_legend=True):
    """Create a consistent, beautiful plot layout with optimized margins."""
    return {
        'title': {
            'text': title,
            'font': {'size': 18, 'family': 'Arial, sans-serif', 'color': '#2c3e50'},
            'x': 0.5,
            'xanchor': 'center'
        },
        'xaxis': {
            'title': {'text': 'Raman Shift (cm⁻¹)', 'font': {'size': 14, 'family': 'Arial'}},
            'showgrid': True,
            'gridcolor': '#ecf0f1',
            'linecolor': '#34495e',
            'linewidth': 2,
            'mirror': True,
            'automargin': True  # Auto-calculate margin for labels
        },
        'yaxis': {
            'title': {'text': 'Intensity (a.u.)', 'font': {'size': 14, 'family': 'Arial'}},
            'showgrid': True,
            'gridcolor': '#ecf0f1',
            'linecolor': '#34495e',
            'linewidth': 2,
            'mirror': True,
            'automargin': True  # Auto-calculate margin for labels
        },
        'plot_bgcolor': 'white',
        'paper_bgcolor': 'white',
        'height': height,
        'hovermode': 'x unified',
        'showlegend': show_legend,
        'legend': {
            'bgcolor': 'rgba(255, 255, 255, 0.8)',
            'bordercolor': '#34495e',
            'borderwidth': 1,
            'font': {'size': 12},
            'x': 0.02,  # Position inside plot area
            'y': 0.98,
            'xanchor': 'left',
            'yanchor': 'top'
        },
        # Minimal margins + automargin = maximum plot area!
        'margin': {'l': 10, 'r': 10, 't': 30, 'b': 10},
        'autosize': True
    }

def show_initial_spectrum(data: pd.DataFrame):
    """Show a sample spectrum from the middle of the map with enhanced styling."""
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
            name='Sample Spectrum',
            line=dict(color='#1f77b4', width=2.5),
            hovertemplate='<b>Shift:</b> %{x:.1f} cm⁻¹<br><b>Intensity:</b> %{y:.1f}<extra></extra>'
        ))

        fig.update_layout(**create_enhanced_plot_layout(
            title=f'📊 Sample Spectrum at Position (x={mid_x}, y={mid_y})',
            height=450
        ))

        return mid_spectrum, fig

    return None, None

# -------------------- LLM Integration Functions --------------------

def search_google_scholar(query, num_results=5):
    """
    Search Google Scholar for publications using scholarly library.
    Uses proxies to avoid blocking and implements proper error handling.
    """
    try:
        from scholarly import ProxyGenerator
        import time

        # Configure proxy - crucial for avoiding blocks
        pg = ProxyGenerator()

        # Try FreeProxies first (recommended by scholarly documentation)
        try:
            st.toast("Setting up Google Scholar proxies... this may take a moment", icon="🛡️")
            success = pg.FreeProxies()
            if success:
                scholarly.use_proxy(pg)
            else:
                # If FreeProxies fails, continue without proxy (may be blocked)
                pass
        except Exception:
            # Continue without proxy if setup fails
            pass

        # Perform search with rate limiting
        search_query = scholarly.search_pubs(query)
        results = []

        # Limit results to avoid excessive requests
        max_attempts = min(num_results, 8)  # Reduced from 10 to be more conservative

        for i in range(max_attempts):
            try:
                # Add small delay between requests to avoid rate limiting
                if i > 0:
                    time.sleep(0.5)

                pub = next(search_query)

                # Extract publication metadata
                bib = pub.get('bib', {})
                pub_info = {
                    'title': bib.get('title', 'No title'),
                    'authors': bib.get('author', 'Unknown authors'),
                    'year': bib.get('pub_year', 'Unknown year'),
                    'url': pub.get('pub_url', None) or pub.get('eprint_url', None),
                    'citation': f"{bib.get('author', 'Unknown')}, {bib.get('title', 'No title')}, {bib.get('pub_year', 'Unknown')}"
                }

                # Extract DOI if available
                doi = None
                # Check in multiple places for DOI
                if 'doi' in bib:
                    doi = bib['doi']
                elif pub_info['url']:
                    # Try to extract DOI from URL
                    doi_match = re.search(r'(10\.\d{4,}(?:\.\d+)*\/[^\s]+)', pub_info['url'])
                    if doi_match:
                        doi = doi_match.group(1)

                pub_info['doi'] = doi

                # Only add publications with accessible URLs or DOIs
                if pub_info['url'] or pub_info['doi']:
                    results.append(pub_info)

            except StopIteration:
                # No more results available
                break
            except Exception as e:
                # Skip failed publications silently
                continue

        return results

    except Exception as e:
        # Return empty list if search fails entirely
        return []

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
            response = session.get(request_url, headers=headers, allow_redirects=True, timeout=10)
            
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
                    pdf_response = session.get(pdf_url, headers=headers, timeout=15)
                    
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
        # Call Claude API (silently)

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
    
    publications = []
    
    # Use st.status for better visibility of the process
    with st.status("🕵️‍♂️ Performing Literature Research...", expanded=True) as status:
        
        # Add animated GIF for visual feedback
        gif_placeholder = st.empty()
        with gif_placeholder:
            # Try to load local GIF
            local_gif_path = Path("Loading_page_loop.gif")
            gif_html = ""
            
            if local_gif_path.exists():
                try:
                    file_ = open(local_gif_path, "rb")
                    contents = file_.read()
                    data_url = base64.b64encode(contents).decode("utf-8")
                    file_.close()
                    
                    gif_html = f"""
                        <div style="text-align: center; padding: 20px;">
                            <img src="data:image/gif;base64,{data_url}" width="300" alt="Searching...">
                            <p style="font-size: 16px; color: #666;">🔬 Searching scientific literature...</p>
                        </div>
                    """
                except Exception as e:
                    # Fallback if read fails
                    pass
            
            # Fallback to online GIF if local fails
            if not gif_html:
                gif_html = """
                    <div style="text-align: center; padding: 20px;">
                        <img src="https://media.giphy.com/media/3oEjI6SIIHBdRxXI40/giphy.gif" width="300" alt="Searching...">
                        <p style="font-size: 16px; color: #666;">🔬 Searching scientific literature...</p>
                    </div>
                """
                
            st.markdown(gif_html, unsafe_allow_html=True)
        
        # 1. SEARCH PHASE
        st.write("🔍 Searching for scientific publications...")
        
        # Try Google Scholar first
        try:
            st.write("   • Querying Google Scholar...")
            scholar_results = search_google_scholar(search_query)
            if scholar_results:
                publications.extend(scholar_results)
                st.write(f"   ✓ Found {len(scholar_results)} papers on Google Scholar")
        except Exception as e:
            st.write(f"   ⚠️ Google Scholar search failed: {str(e)}")
        
        # Always try Brave Search as backup/supplement
        if brave_api_key:
            try:
                st.write("   • Querying Brave Search...")
                brave_results = search_brave_search(search_query, brave_api_key, count=10)
                if brave_results:
                    publications.extend(brave_results)
                    st.write(f"   ✓ Found {len(brave_results)} papers via Brave")
            except Exception as e:
                st.write(f"   ⚠️ Brave search failed: {str(e)}")
        
        # If we have no publications at all, offer manual input
        if not publications:
            status.update(label="❌ Search failed", state="error", expanded=True)
            st.error("Could not find publications automatically.")
            st.info("""
            **Options to continue:**
            1. Add a Brave Search API key in the sidebar (get free key at: https://brave.com/search/api/)
            2. Manually enter known Raman peaks below
            3. Skip literature analysis and use automatic peak detection
            """)
            
            # Option for manual peak input
            with st.expander("Manual Peak Input", expanded=True):
                st.write("Enter Raman peaks manually (one per line):")
                st.write("Format: position(cm⁻¹), assignment, intensity")
                st.write("Example: 1350, D band, strong")
                
                manual_peaks_text = st.text_area(
                    "Manual Peaks",
                    placeholder="1350, D band, strong\n1580, G band, strong",
                    height=150
                )
                
                if st.button("Use Manual Peaks") and manual_peaks_text:
                    manual_peaks = []
                    for line in manual_peaks_text.strip().split('\n'):
                        try:
                            parts = [p.strip() for p in line.split(',')]
                            if len(parts) >= 2:
                                manual_peaks.append({
                                    'position': float(parts[0]),
                                    'assignment': parts[1],
                                    'intensity': parts[2] if len(parts) > 2 else 'medium',
                                    'source': 'Manual input'
                                })
                        except:
                            continue
                    
                    if manual_peaks:
                        return "Manual peaks entered by user", manual_peaks, []
            
            return None, [], []
    
        # 2. DOWNLOAD PHASE
        if publications:
            st.write(f"📥 Downloading and extracting text from {len(publications)} papers...")
            extracted_texts = []
            successful_publications = []
            
            sci_hub_mirrors = [
                "https://sci-hub.se",
                "https://sci-hub.st",
                "https://sci-hub.ru",
                "https://sci-hub.red",
                "https://sci-hub.box"
            ]
            
            progress_bar = st.progress(0)
            for i, pub in enumerate(publications):
                # Update status
                title = pub.get('title', 'Unknown paper')[:50] + "..."
                st.write(f"   • Processing: {title}")
                
                try:
                    if pub.get('doi'):
                        text = download_and_extract_pdf(pub.get('url', ''), pub.get('doi'), sci_hub_mirrors)
                    elif pub.get('url'):
                        text = download_and_extract_pdf(pub.get('url', ''))
                    else:
                        text = ""
                    
                    if text:
                        extracted_texts.append(text)
                        successful_publications.append(pub)
                except Exception as e:
                    pass  # Silently skip failed downloads
                
                progress_bar.progress((i + 1) / len(publications))
            
            if not extracted_texts:
                status.update(label="⚠️ Text extraction failed", state="error")
                st.warning("Could not extract text from any publications.")
                st.info("Analysis will proceed with automatic peak detection only.")
                return None, [], []
        
            # 3. ANALYSIS PHASE
            st.write("🧠 Analyzing extracted text with Claude...")
            try:
                if not claude_api_key or len(claude_api_key.strip()) < 10:
                    status.update(label="❌ Invalid API Key", state="error")
                    st.error("Invalid Claude API key. Please check your API key.")
                    return None, [], successful_publications
                
                analysis, peaks = analyze_text_with_claude(
                    material_name, 
                    extracted_texts, 
                    successful_publications, 
                    claude_api_key
                )
                
                if not analysis or not peaks:
                    status.update(label="⚠️ Analysis inconclusive", state="warning")
                    st.warning("Analysis did not produce peak information.")
                    return f"No specific Raman peaks identified for {material_name}", [], successful_publications
                
                status.update(label="✅ Literature Analysis Completed!", state="complete", expanded=False)
                return analysis, peaks, successful_publications
                
            except Exception as e:
                status.update(label="❌ Analysis Error", state="error")
                st.error(f"Claude API error: {str(e)}")
                return f"Analysis error: {str(e)}", [], successful_publications
    
    return None, [], []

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

def fit_multi_peaks(raman_shift, intensity, initial_params, num_peaks, use_rigid_constraints=False, rigid_constraints=None):
    """Fit multiple Lorentzian peaks to a spectrum with advanced robust parameter handling and multi-strategy optimization."""
    # Calculate expected parameters (4 per peak + 1 global baseline)
    expected_params = num_peaks * 4 + 1

    # Apply light smoothing to reduce noise for better peak detection and fitting
    # Use Savitzky-Golay filter which preserves peak shapes better than moving average
    from scipy.signal import savgol_filter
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
    detected_peaks_for_spectrum = detect_peaks(raman_shift, intensity_smoothed, prominence=0.03, adaptive=True)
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

            for i in range(max(0, (len(initial_params) if initial_params is not None else 0) // 4), num_peaks):
                # Use intelligent peak spacing
                pos = np.min(raman_shift) + (i + 1) * (np.max(raman_shift) - np.min(raman_shift)) / (num_peaks + 1)

                # Find local intensity at this position
                pos_idx = np.argmin(np.abs(raman_shift - pos))
                local_intensity = intensity[max(0, pos_idx-5):min(len(intensity), pos_idx+5)]
                amp = np.max(local_intensity) - intensity_min if len(local_intensity) > 0 else intensity_range * 0.5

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
    has_good_peaks = detected_peaks_for_spectrum and len(detected_peaks_for_spectrum) >= num_peaks

    # Use passed arguments if provided, otherwise fallback to session state (for backward compatibility)
    if rigid_constraints is None:
         try:
             use_rigid = st.session_state.get('use_rigid_constraints', False)
             rigid_cons = st.session_state.get('peak_constraints', {})
         except:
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
             bounds_low.append(0)  # Allow down to zero
             bounds_high.append(max(intensity_range * 10, intensity_max * 3))  # Very permissive upper bound

        # Position
        if use_rigid and peak_idx in rigid_cons and 'position' in rigid_cons[peak_idx]:
             pos_min, pos_max = rigid_cons[peak_idx]['position']
             bounds_low.append(pos_min)
             bounds_high.append(pos_max)
        else:
             # Position bounds - MUCH TIGHTER if we detected peaks, to force fitting all peaks
             if has_good_peaks and i < len(detected_peaks_for_spectrum):
                 # We detected this peak - constrain position tightly around detected position
                 detected_pos = detected_peaks_for_spectrum[i]['position']
                 # Allow only ±50 cm⁻¹ deviation from detected position
                 position_tolerance = 50.0
                 bounds_low.append(detected_pos - position_tolerance)
                 bounds_high.append(detected_pos + position_tolerance)
             else:
                 # No detected peak for this index - allow wide exploration
                 margin = (np.max(raman_shift) - np.min(raman_shift)) * 0.1  # 10% margin
                 bounds_low.append(np.min(raman_shift) - margin)
                 bounds_high.append(np.max(raman_shift) + margin)

        # Width
        if use_rigid and peak_idx in rigid_cons and 'width' in rigid_cons[peak_idx]:
             width_min, width_max = rigid_cons[peak_idx]['width']
             # Note: fit_multi_peaks uses width/2 (HWHM) internally for Lorentzian, but constraints are likely FWHM?
             # Let's check: fit_multi_peaks uses lorentzian(x, amp, cent, wid) where wid is HWHM.
             # Constraints from UI are FWHM?
             # UI says "Width Range (cm⁻¹)". Usually FWHM.
             # Let's check how lmfit uses it. lmfit uses sigma (HWHM) or fwhm.
             # In create_lmfit_model, we use LorentzianModel which has sigma. FWHM = 2*sigma.
             # In robust_multi_peak_fit_lmfit, we set params[f'{prefix}sigma'].min = width_min / 2
             # So constraints are FWHM.
             # fit_multi_peaks uses `lorentzian` function. Let's check its definition.
             bounds_low.append(width_min / 2.0)
             bounds_high.append(width_max / 2.0)
        else:
             # Width: reasonable range based on typical Raman peaks
             if has_good_peaks and i < len(detected_peaks_for_spectrum):
                 # Constrain width around detected width
                 detected_width = detected_peaks_for_spectrum[i].get('width', 10.0) / 2
                 bounds_low.append(max(0.1, detected_width * 0.2))  # 20% of detected width
                 bounds_high.append(min(100, detected_width * 5))  # 5x detected width
             else:
                 # Wide range
                 bounds_low.append(0.05)
                 bounds_high.append(min(200, (np.max(raman_shift) - np.min(raman_shift))))

        # Individual baseline: allow negative (for baseline-corrected data)
        bounds_low.append(-intensity_mean)
        bounds_high.append(intensity_mean)

    # Global baseline: very permissive
    bounds_low.append(-intensity_std)  # Can be slightly negative
    bounds_high.append(max(intensity_mean * 2, intensity_max))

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
        {'method': 'trf', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 20000, 'multi_start': 3},  # Try 3 starting points
    ]

    # TIER 3: Robust strategies for difficult cases (only if needed, ~2-4s per spectrum)
    robust_strategies = [
        {'method': 'trf', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 30000, 'relax_bounds': 1.5, 'multi_start': 5},
        {'method': 'dogbox', 'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-6, 'maxfev': 25000, 'relax_bounds': 1.5, 'multi_start': 5},
    ]

    best_popt = None
    best_r_squared = -np.inf
    best_residual = np.inf

    # Thresholds for early stopping and strategy progression
    EXCELLENT_FIT = 0.95  # R² > 0.95 = excellent, stop immediately
    GOOD_FIT = 0.85       # R² > 0.85 = good, try 1-2 more then stop
    ACCEPTABLE_FIT = 0.7  # R² > 0.7 = acceptable, continue to medium strategies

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
                effective_perturb = perturb_factor if start_attempt == 0 else max(perturb_factor, 0.15)

                if effective_perturb > 0 and (start_attempt > 0 or perturb_factor > 0):
                    # Add random perturbation to escape local minima
                    for i in range(num_peaks):
                        # Perturb amplitude (±10-20%)
                        p0[i*4] *= (1 + np.random.uniform(-effective_perturb, effective_perturb))
                        # Perturb position slightly
                        shift_range = np.max(raman_shift) - np.min(raman_shift)
                        p0[i*4+1] += np.random.uniform(-effective_perturb * shift_range * 0.02,
                                                         effective_perturb * shift_range * 0.02)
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
                ss_tot = np.sum((intensity - np.mean(intensity))**2)
                ss_res = np.sum((intensity - fit_intensity)**2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                # Check if this is the best fit so far
                if r_squared > best_r_squared or (r_squared == best_r_squared and ss_res < best_residual):
                    # Validate fit: check for physical impossibilities AND missing peaks
                    valid_fit = True

                    # Check 1: Basic physical constraints
                    for i in range(num_peaks):
                        amp = popt[i*4]
                        pos = popt[i*4+1]
                        width = popt[i*4+2]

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
                    if valid_fit and has_good_peaks and len(detected_peaks_for_spectrum) >= num_peaks:
                        for detected_peak in detected_peaks_for_spectrum[:num_peaks]:
                            detected_pos = detected_peak['position']
                            detected_height = detected_peak['height']

                            has_matching_peak = False
                            for i in range(num_peaks):
                                fitted_pos = popt[i*4+1]
                                fitted_amp = popt[i*4]

                                if abs(fitted_pos - detected_pos) < 100 and fitted_amp >= detected_height * 0.2:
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
    # But mark with low R² so user knows it's not a good fit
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

            return np.array(fallback_params), {
                'success': False,
                'error': 'Using detected peaks (optimization failed)',
                'r_squared': -0.5,  # Slightly better than pure initial params
                'peaks': peaks,
                'baseline': intensity_min,
                'residual': float('inf')
            }
        elif initial_params is not None and len(initial_params) >= expected_params:
            # Fall back to initial params as last resort
            peaks = []
            for i in range(num_peaks):
                peaks.append({
                    'amplitude': initial_params[i*4] if i*4 < len(initial_params) else 0,
                    'position': initial_params[i*4+1] if i*4+1 < len(initial_params) else 0,
                    'width': initial_params[i*4+2] if i*4+2 < len(initial_params) else 1,
                    'fwhm': 2 * abs(initial_params[i*4+2]) if i*4+2 < len(initial_params) else 2
                })

            return initial_params, {
                'success': False,
                'error': 'Using initial parameters (optimization failed)',
                'r_squared': -1.0,  # Negative R² indicates no optimization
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
                'baseline': initial_params[-1] if len(initial_params) > 0 else 0
            }

    # Extract peak information from best fit
    peaks = []
    for i in range(num_peaks):
        amplitude = best_popt[i*4]
        position = best_popt[i*4+1]
        width = best_popt[i*4+2]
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
        marker=dict(size=3, color='black', opacity=0.6)
    ))
    
    # Add total fit
    fig.add_trace(go.Scatter(
        x=raman_shift, 
        y=y_fit, 
        mode='lines', 
        name='Total Fit',
        line=dict(color='red', width=2.5)
    ))
    
    # Calculate and show residuals
    residuals = intensity - y_fit
    normalized_residuals = residuals / np.max(np.abs(residuals)) * 0.1 * np.max(intensity)
    residual_offset = np.min(intensity) - 0.05 * (np.max(intensity) - np.min(intensity))
    
    fig.add_trace(go.Scatter(
        x=raman_shift,
        y=normalized_residuals + residual_offset,
        mode='lines',
        name='Residuals',
        line=dict(color='darkgray', width=1),
        showlegend=True
    ))
    
    # Add horizontal line at residual center
    fig.add_shape(
        type="line",
        x0=min(raman_shift),
        y0=residual_offset,
        x1=max(raman_shift),
        y1=residual_offset,
        line=dict(color="darkgray", width=1, dash="dot"),
    )
    
    # Add individual peak components with filled areas
    colors = ['blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
    for i, component in enumerate(components[:-1]):  # Exclude the baseline
        peak_name = f"Peak {i+1}"
        if peak_assignments and i < len(peak_assignments):
            peak_name = f"Peak {i+1}: {peak_assignments[i]}"
            
        # Check if this is a valid peak with non-zero amplitude
        if component['amplitude'] > 0:
            # Add peak components with fill
            fig.add_trace(go.Scatter(
                x=component['x'], 
                y=component['y'], 
                mode='lines', 
                name=peak_name,
                line=dict(color=colors[i % len(colors)], width=1.5),
                fill='tozeroy',
                fillcolor=f'rgba({",".join(str(int(c * 255)) for c in px.colors.hex_to_rgb(px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)]))},0.2)'
            ))
            
            # Add marker at peak position with position and FWHM annotation
            fig.add_trace(go.Scatter(
                x=[component['position']],
                y=[component['y'][np.abs(component['x'] - component['position']).argmin()]],
                mode='markers',
                marker=dict(
                    symbol='diamond',
                    size=8,
                    color=colors[i % len(colors)],
                    line=dict(width=1, color='black')
                ),
                name=f"{peak_name} Center",
                showlegend=False
            ))
            
            # Add peak parameter information as annotation
            peak_info = f"{peak_name}<br>Pos: {component['position']:.1f} cm⁻¹<br>FWHM: {component['fwhm']:.1f} cm⁻¹"
            fig.add_annotation(
                x=component['position'],
                y=component['y'][np.abs(component['x'] - component['position']).argmin()] + 0.05 * np.max(intensity),
                text=peak_info,
                showarrow=True,
                arrowhead=2,
                arrowcolor=colors[i % len(colors)],
                arrowwidth=1,
                arrowsize=0.4,
                bgcolor=f'rgba(255,255,255,0.8)',
                bordercolor=colors[i % len(colors)],
                borderwidth=1,
                borderpad=2,
                font=dict(size=9, color=colors[i % len(colors)])
            )
    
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
        title={
            'text': "Peak Deconvolution and Analysis",
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title="Raman Shift (cm⁻¹)",
        yaxis_title="Intensity",
        height=500,
        xaxis=dict(
            range=[min(raman_shift), max(raman_shift)],
            showgrid=True, 
            gridwidth=0.5, 
            gridcolor='rgba(230,230,230,0.8)'
        ),
        yaxis=dict(
            showgrid=True, 
            gridwidth=0.5, 
            gridcolor='rgba(230,230,230,0.8)'
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10)
        ),
        plot_bgcolor='rgba(250,250,250,0.9)',
        margin=dict(l=50, r=50, t=70, b=50)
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
    
    # Calculate additional fit quality metrics
    max_residual = np.max(np.abs(residuals))
    mean_residual = np.mean(np.abs(residuals))
    
    # Add fit quality text to the plot with more information
    fig.add_annotation(
        x=0.02, y=0.98,
        xref="paper", yref="paper",
        text=f"<b>Fit Quality</b><br>R² = {r_squared:.4f}<br>RMSE = {rmse:.2f}<br>Max Res = {max_residual:.2f}<br>Mean Res = {mean_residual:.2f}",
        showarrow=False,
        font=dict(size=10),
        align="left",
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="rgba(0,0,0,0.3)",
        borderwidth=1,
        borderpad=4
    )
    
    return fig, components

# -------------------- Analysis Functions for Mapping --------------------

def _process_single_spectrum(args):
    """Helper function to process a single spectrum - designed for parallel processing."""
    x, y, raman_shift, intensity, peak_params, num_peaks, background_params, excluded_regions, use_lmfit, crop_params, use_rigid_constraints, rigid_constraints = args

    try:
        # Remove cosmic rays
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

        # Apply background subtraction if parameters are provided
        if background_params and background_params.get('method') != 'None':
            bg_method = background_params.get('method')
            bg_params = {k: v for k, v in background_params.items() if k != 'method'}
            _, intensity = subtract_background(raman_shift, intensity, bg_method, exclude_regions=excluded_regions, **bg_params)

        # Apply cropping if parameters are provided
        # IMPORTANT: Cropping should happen AFTER background subtraction
        if crop_params:
            min_shift, max_shift = crop_params
            mask = (raman_shift >= min_shift) & (raman_shift <= max_shift)
            raman_shift = raman_shift[mask]
            intensity = intensity[mask]
            
            # Check if we have enough data points left
            if len(raman_shift) < 10:
                # Return zeros for failed fit (not enough data)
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
                return result

        # Fit the peaks using the selected method
        if use_lmfit and LMFIT_AVAILABLE:
            # Use robust lmfit method with 5 optimization algorithms
            popt, fit_info = robust_multi_peak_fit_lmfit(
                raman_shift,
                intensity,
                peak_params,
                num_peaks,
                max_iterations=5,
                use_rigid_constraints=use_rigid_constraints,
                rigid_constraints=rigid_constraints
            )
        else:
            # Use standard scipy method with 3 optimization strategies
            popt, fit_info = fit_multi_peaks(
                raman_shift,
                intensity,
                peak_params,
                num_peaks
            )

        # Check if fit produced usable results
        has_peak_data = fit_info and 'peaks' in fit_info and len(fit_info['peaks']) > 0
        fit_success = fit_info.get('success', True) if fit_info else (popt is not None)

        # Only reject if we have NO usable data at all
        if popt is None or (not fit_success and not has_peak_data):
            # Return zeros for failed fit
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

            return result

        # Extract peak information
        peak_info = {}
        for j in range(num_peaks):
            if 'peaks' in fit_info and j < len(fit_info['peaks']):
                peak_data = fit_info['peaks'][j]
                amplitude = peak_data['amplitude']
                position = peak_data['position']
                fwhm = peak_data['fwhm']
            else:
                amplitude = popt[j*4]
                position = popt[j*4+1]
                width = popt[j*4+2]
                fwhm = 2 * abs(width)

            peak_info[f'peak{j+1}_pos'] = position
            peak_info[f'peak{j+1}_amp'] = amplitude
            peak_info[f'peak{j+1}_fwhm'] = fwhm

        result = {'x': x, 'y': y, **peak_info}

        if 'r_squared' in fit_info:
            result['r_squared'] = fit_info['r_squared']

        # Calculate ratios
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j+1, num_peaks):
                    j_amp = peak_info[f'peak{j+1}_amp']
                    k_amp = peak_info[f'peak{k+1}_amp']
                    if k_amp != 0:
                        result[f'ratio_p{j+1}_p{k+1}'] = j_amp / k_amp
                    else:
                        result[f'ratio_p{j+1}_p{k+1}'] = np.nan

        return result

    except Exception as e:
        # Return zeros on error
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

        return result


def analyze_multi_peak_map(data, peak_params, num_peaks, _progress_callback=None, background_params=None, excluded_regions=None, use_parallel=True, use_lmfit=False, crop_params=None, use_rigid_constraints=False, rigid_constraints=None):
    """Analyze a map using multi-peak fitting with optional parallel processing.

    Args:
        use_lmfit: If True, uses robust_multi_peak_fit_lmfit (5 algorithms), otherwise uses fit_multi_peaks (3 strategies)
    """
    import multiprocessing as mp
    import os

    # Check available CPU cores
    n_cores = mp.cpu_count()
    n_workers = max(1, n_cores - 1)  # Leave one core free for system

    fit_method = "lmfit (5 algorithms)" if use_lmfit and LMFIT_AVAILABLE else "scipy (3 strategies)"
    st.info(f"🖥️ Detected {n_cores} CPU cores. Using {n_workers} workers with {fit_method} fitting.")

    # Prepare data for processing
    total_points = len(data.groupby(['x', 'y']))
    tasks = []

    for (x, y), group in data.groupby(['x', 'y']):
        point_data = group.sort_values('Raman_shift')
        raman_shift = point_data['Raman_shift'].values
        intensity = point_data['Intensity'].values
        tasks.append((x, y, raman_shift, intensity, peak_params, num_peaks, background_params, excluded_regions, use_lmfit, crop_params, use_rigid_constraints, rigid_constraints))

    # Process in parallel if enabled and we have enough data
    if use_parallel and total_points > 10:
        st.info(f"⚡ Processing {total_points} spectra in parallel...")

        with mp.Pool(processes=n_workers) as pool:
            # Use imap for progress tracking
            results_list = []
            for i, result in enumerate(pool.imap(_process_single_spectrum, tasks)):
                results_list.append(result)
                if _progress_callback and i % max(1, total_points // 20) == 0:
                    _progress_callback(i / total_points)
    else:
        st.info(f"Processing {total_points} spectra sequentially...")
        results_list = []
        for i, task in enumerate(tasks):
            result = _process_single_spectrum(task)
            results_list.append(result)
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

# -------------------- Settings Import/Export Functions --------------------

def export_settings_to_json():
    """
    Export current analysis settings to a JSON file.
    Captures background subtraction, peak selection, fitting method, and more.

    Returns:
        dict: Settings dictionary ready for JSON export
    """
    from datetime import datetime

    settings = {
        "metadata": {
            "export_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version": "1.1",  # Updated version to support manual peaks
            "app_name": "Raman Spectra Analysis"
        },
        "background_subtraction": {
            "enabled": st.session_state.get('background_subtracted', False),
            "params": st.session_state.get('background_params', {}),
            "excluded_regions": st.session_state.get('excluded_regions', [])
        },
        "spectrum_cropping": {
            "enabled": st.session_state.get('is_cropped', False),
            "params": st.session_state.get('crop_params', {})
        },
        "fitting": {
            "method": st.session_state.get('fit_method', 'curve_fit'),
            "num_peaks": st.session_state.get('num_peaks', 0)
        },
        "peaks": {
            "literature_peaks": st.session_state.get('literature_peaks', []),
            "filtered_peaks": st.session_state.get('filtered_peaks', []),
            "peak_source": st.session_state.get('peak_source', 'automatic')
        },
        "manual_peaks": {
            "enabled": st.session_state.get('manual_peak_mode', False),
            "peak_data": st.session_state.get('peak_data_preset', []),
            "use_rigid_constraints": st.session_state.get('use_rigid_constraints', False),
            "constraints": st.session_state.get('peak_constraints', {})
        }
    }

    return settings

def import_settings_from_json(settings_dict):
    """
    Import and validate settings from a JSON dictionary.

    Args:
        settings_dict: Dictionary containing settings

    Returns:
        tuple: (success: bool, message: str)
    """
    try:
        # Validate structure (flexible for backward compatibility)
        required_keys = ["metadata", "background_subtraction", "fitting", "peaks"]
        for key in required_keys:
            if key not in settings_dict:
                return False, f"Invalid settings file: missing '{key}' section"

        # Store in a temporary location for user to review before applying
        st.session_state.pending_settings = settings_dict

        return True, "Settings loaded successfully! Review and click 'Apply Settings' to use them."

    except Exception as e:
        return False, f"Error loading settings: {str(e)}"

def apply_pending_settings():
    """
    Apply the pending settings to the current session.
    This is called when user clicks 'Apply Settings' button.
    """
    if 'pending_settings' not in st.session_state:
        return False, "No settings to apply"

    try:
        settings = st.session_state.pending_settings

        # Apply background subtraction settings
        if 'background_subtraction' in settings:
            st.session_state.background_subtracted = settings['background_subtraction'].get('enabled', False)
            st.session_state.background_params = settings['background_subtraction'].get('params', {})
            st.session_state.excluded_regions = settings['background_subtraction'].get('excluded_regions', [])

        # Apply spectrum cropping settings (if present)
        if 'spectrum_cropping' in settings:
            st.session_state.is_cropped = settings['spectrum_cropping'].get('enabled', False)
            st.session_state.crop_params = settings['spectrum_cropping'].get('params', {})

        # Apply fitting settings
        if 'fitting' in settings:
            st.session_state.fit_method = settings['fitting'].get('method', 'curve_fit')
            st.session_state.num_peaks = settings['fitting'].get('num_peaks', 0)

        # Apply peak settings
        if 'peaks' in settings:
            st.session_state.literature_peaks = settings['peaks'].get('literature_peaks', [])
            st.session_state.filtered_peaks = settings['peaks'].get('filtered_peaks', [])
            st.session_state.peak_source = settings['peaks'].get('peak_source', 'automatic')

        # Apply manual peaks settings (if present - v1.1+)
        if 'manual_peaks' in settings:
            manual_data = settings['manual_peaks']
            st.session_state.manual_peak_mode = manual_data.get('enabled', False)
            st.session_state.peak_data_preset = manual_data.get('peak_data', [])
            st.session_state.use_rigid_preset = manual_data.get('use_rigid_constraints', False)
            
            # Convert constraints dict keys back to integers if needed
            constraints_raw = manual_data.get('constraints', {})
            if constraints_raw:
                st.session_state.constraints_preset = {int(k): v for k, v in constraints_raw.items()}
            else:
                st.session_state.constraints_preset = {}
            
            # Also set num_peaks_preset for the number input
            if st.session_state.peak_data_preset:
                st.session_state.num_peaks_preset = len(st.session_state.peak_data_preset)

        # Clear pending settings
        del st.session_state.pending_settings

        return True, "Settings applied successfully!"

    except Exception as e:
        return False, f"Error applying settings: {str(e)}"

def main():
    # Header with icon and description
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0 2rem 0;'>
        <h1 style='margin-bottom: 0.5rem;'>🔬 Advanced Raman Spectra Analysis</h1>
        <p style='font-size: 1.1rem; color: #7f8c8d; margin: 0;'>
            AI-powered spectroscopy analysis with intelligent peak fitting and mapping
        </p>
    </div>
    """, unsafe_allow_html=True)

    # System status indicators in a clean format
    col1, col2, col3 = st.columns(3)
    with col1:
        if LMFIT_AVAILABLE:
            st.success("✅ **Enhanced Fitting**: lmfit available")
        else:
            st.warning("⚠️ **Standard Fitting**: Install lmfit for more robust fitting")
    with col2:
        if LLM_IMPORTS_AVAILABLE:
            st.success("✅ **AI Integration**: Ready")
        else:
            st.info("ℹ️ **AI Integration**: Libraries not installed")
    with col3:
        st.info(f"💻 **System**: {os.cpu_count()} CPU cores detected")
    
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
    if 'excluded_regions' not in st.session_state:
        st.session_state.excluded_regions = []
    if 'refresh_heatmap' not in st.session_state:
        st.session_state.refresh_heatmap = False
    
    st.markdown("---")  # Separator
    
    # Improved Sidebar with better organization
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        # File Format Section
        with st.expander("📁 File Format", expanded=True):
            data_format = st.selectbox(
                "Data format",
                ["Standard", "Leuven"],
                help="Select the format of your Raman spectroscopy data file"
            )

        # AI Integration Section
        with st.expander("🤖 AI Literature Search", expanded=False):
            use_llm = st.checkbox(
                "Enable AI-powered peak identification",
                value=True,
                help="Uses Claude AI to search scientific literature for peak assignments"
            )

            if use_llm:
                if not LLM_IMPORTS_AVAILABLE:
                    st.error("📦 **Missing libraries**\n\nInstall required packages:\n```\npip install anthropic requests scholarly PyPDF2 beautifulsoup4\n```")
                else:
                    # Store API keys in session state
                    if 'claude_api_key' not in st.session_state:
                        st.session_state.claude_api_key = ""
                    if 'brave_api_key' not in st.session_state:
                        st.session_state.brave_api_key = ""

                    # Input fields for API keys
                    claude_api_key = st.text_input(
                        "Claude API Key",
                        value=st.session_state.claude_api_key,
                        type="password",
                        help="Get your API key from https://console.anthropic.com/"
                    )
                    brave_api_key = st.text_input(
                        "Brave Search API Key (optional)",
                        value=st.session_state.brave_api_key,
                        type="password",
                        help="Optional: Enhances literature search capabilities"
                    )

                    if st.button("💾 Save API Keys", use_container_width=True):
                        st.session_state.claude_api_key = claude_api_key
                        st.session_state.brave_api_key = brave_api_key
                        st.session_state.api_keys_set = True
                        st.success("✅ Keys saved!")

        # Quick Visualization Section
        with st.expander("👁️ Quick Spectrum Viewer", expanded=False):
            st.caption("View any spectrum from your loaded map")
            viz_col1, viz_col2 = st.columns(2)
            with viz_col1:
                x_pos = st.number_input("X", min_value=0, step=1, key="viz_x")
            with viz_col2:
                y_pos = st.number_input("Y", min_value=0, step=1, key="viz_y")

            if st.button("📊 Show", use_container_width=True):
                if st.session_state.data is not None:
                    point_data = get_spectrum_from_point(st.session_state.data, x_pos, y_pos)
                    if not point_data.empty:
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(
                            x=point_data['Raman_shift'],
                            y=point_data['Intensity'],
                            mode='lines',
                            name='Spectrum',
                            line=dict(color='#1f77b4', width=2)
                        ))
                        fig.update_layout(
                            title=f"Spectrum at (x={x_pos}, y={y_pos})",
                            xaxis_title="Raman Shift (cm⁻¹)",
                            yaxis_title="Intensity",
                            height=350,
                            template="plotly_white",
                            hovermode='x unified'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error("❌ No data at these coordinates")
                else:
                    st.warning("⚠️ Load data first")

        # Settings Import/Export Section
        st.markdown("---")
        with st.expander("💾 Save/Load Settings", expanded=False):
            st.markdown("**Save your analysis configuration as a preset**")
            st.caption("Includes: background subtraction, spectrum cropping, peak selection, manual peaks, rigid constraints, and fitting method")

            # Export settings
            st.markdown("##### 📤 Export Current Settings")
            col_export1, col_export2 = st.columns([2, 1])
            with col_export1:
                preset_name = st.text_input(
                    "Preset Name",
                    value="raman_preset",
                    help="Name for your settings file",
                    label_visibility="collapsed",
                    placeholder="Enter preset name..."
                )
            with col_export2:
                if st.button("💾 Export", use_container_width=True):
                    settings_dict = export_settings_to_json()
                    settings_json = json.dumps(settings_dict, indent=2)

                    st.download_button(
                        label="⬇️ Download",
                        data=settings_json,
                        file_name=f"{preset_name}.json",
                        mime="application/json",
                        use_container_width=True
                    )
                    st.success("✅ Settings exported!")

            st.markdown("---")

            # Import settings
            st.markdown("##### 📥 Import Settings")
            uploaded_settings = st.file_uploader(
                "Upload settings file",
                type=['json'],
                help="Upload a previously exported settings JSON file",
                label_visibility="collapsed"
            )

            if uploaded_settings is not None:
                try:
                    settings_dict = json.load(uploaded_settings)
                    success, message = import_settings_from_json(settings_dict)

                    if success:
                        st.success(message)

                        # Show preview of loaded settings (no nested expander)
                        st.markdown("**👀 Preview Loaded Settings:**")
                        with st.container():
                            st.json(settings_dict, expanded=False)

                        # Apply button
                        st.markdown("")  # Add spacing
                        col_apply1, col_apply2 = st.columns([1, 1])
                        with col_apply1:
                            if st.button("✅ Apply Settings", use_container_width=True, type="primary"):
                                apply_success, apply_message = apply_pending_settings()
                                if apply_success:
                                    st.success(apply_message)
                                    st.balloons()
                                    # Force rerun to update UI
                                    st.rerun()
                                else:
                                    st.error(apply_message)
                        with col_apply2:
                            if st.button("❌ Cancel", use_container_width=True):
                                if 'pending_settings' in st.session_state:
                                    del st.session_state.pending_settings
                                st.info("Settings cancelled")
                    else:
                        st.error(message)

                except json.JSONDecodeError:
                    st.error("Invalid JSON file")
                except Exception as e:
                    st.error(f"Error loading file: {str(e)}")

            # Quick access to built-in presets
            st.markdown("---")
            st.markdown("##### 🎯 Quick Presets")
            st.caption("Load pre-configured settings for common materials")

            built_in_presets = {
                "Graphene (D+G bands)": {
                    "metadata": {"preset_type": "built-in", "material": "Graphene"},
                    "background_subtraction": {
                        "enabled": True,
                        "params": {"method": "polynomial", "degree": 3},
                        "excluded_regions": []
                    },
                    "fitting": {"method": "lmfit", "num_peaks": 2},
                    "peaks": {
                        "filtered_peaks": [
                            {"position": 1350, "assignment": "D band", "height": 1000, "width": 50},
                            {"position": 1580, "assignment": "G band", "height": 1500, "width": 30}
                        ],
                        "peak_source": "preset"
                    }
                },
                "Silicon (520 cm⁻¹)": {
                    "metadata": {"preset_type": "built-in", "material": "Silicon"},
                    "background_subtraction": {
                        "enabled": True,
                        "params": {"method": "polynomial", "degree": 2},
                        "excluded_regions": []
                    },
                    "fitting": {"method": "lmfit", "num_peaks": 1},
                    "peaks": {
                        "filtered_peaks": [
                            {"position": 520, "assignment": "Si-Si", "height": 2000, "width": 10}
                        ],
                        "peak_source": "preset"
                    }
                },
                "Diamond (1332 cm⁻¹)": {
                    "metadata": {"preset_type": "built-in", "material": "Diamond"},
                    "background_subtraction": {
                        "enabled": True,
                        "params": {"method": "polynomial", "degree": 2},
                        "excluded_regions": []
                    },
                    "fitting": {"method": "lmfit", "num_peaks": 1},
                    "peaks": {
                        "filtered_peaks": [
                            {"position": 1332, "assignment": "C-C", "height": 3000, "width": 5}
                        ],
                        "peak_source": "preset"
                    }
                }
            }

            preset_choice = st.selectbox(
                "Select preset",
                ["-- Select --"] + list(built_in_presets.keys()),
                label_visibility="collapsed"
            )

            if preset_choice != "-- Select --":
                col_preset1, col_preset2 = st.columns([1, 1])
                with col_preset1:
                    if st.button("⚡ Load Preset", use_container_width=True, type="primary"):
                        st.session_state.pending_settings = built_in_presets[preset_choice]
                        apply_success, apply_message = apply_pending_settings()
                        if apply_success:
                            st.success(f"✅ {preset_choice} preset loaded!")
                            st.rerun()
                        else:
                            st.error(apply_message)
                with col_preset2:
                    if st.button("👀 Preview", use_container_width=True):
                        st.json(built_in_presets[preset_choice], expanded=False)

        # Help Section
        st.markdown("---")
        with st.expander("❓ Help & Tips"):
            st.markdown("""
            **Quick Start:**
            1. Upload your Raman data file
            2. Enter material name for AI analysis
            3. Set peak parameters
            4. Run analysis

            **Save/Load Settings:**
            - **Export**: Save current configuration as JSON
            - **Import**: Load previously saved settings
            - **Quick Presets**: Built-in configs for Graphene, Silicon, Diamond
            - Settings include: background method, peaks, fitting method

            **File Size Tips:**
            - Files <200MB: Use upload
            - Files >200MB: Use file path
            - Very large files: Enable downsampling

            **Fitting Methods:**
            - **Standard (scipy)**: Fast, 8 strategies
            - **lmfit**: Very robust, 5 algorithms
            """)
    
    # Main panel - Improved File Input Section
    st.markdown("### 📂 Data Input")

    # Initialize variables with defaults (will be overridden if user selects options)
    downsample = False
    downsample_factor = 2
    limit_points = False
    max_points = 100000

    with st.container():
        # Input method selection with better visual
        tab1, tab2 = st.tabs(["📤 Upload File", "📁 File Path (Large Files)"])

        with tab1:
            st.info("💡 **Recommended for files < 200MB**")
            col1, col2 = st.columns([2, 1])
            with col1:
                uploaded_file = st.file_uploader(
                    "Choose your Raman data file",
                    type=["txt", "csv", "dat"],
                    help="Supported formats: .txt, .csv, .dat"
                )
                file_path = None
            with col2:
                material_name = st.text_input(
                    "Material",
                    placeholder="e.g., Graphene",
                    help="Material name for AI literature search"
                )

        with tab2:
            st.info("💡 **For files > 200MB - Direct file path access**")
            col1, col2 = st.columns([2, 1])
            with col1:
                # Show example based on OS
                if os.name == 'nt':
                    placeholder = "C:\\Users\\username\\Documents\\data.txt"
                else:
                    placeholder = "/home/username/data.txt"

                file_path = st.text_input(
                    "Full file path",
                    placeholder=placeholder,
                    help="Enter the complete path to your data file"
                )
                uploaded_file = None

                # Smart file validation with visual feedback
                if file_path:
                    if not os.path.exists(file_path):
                        st.error("❌ File not found! Please check the path.")
                    else:
                        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                        if file_size > 1000:  # 1GB
                            st.warning(f"⚠️ Very large file ({file_size:.1f} MB) - Consider downsampling")
                        else:
                            st.success(f"✅ File found ({file_size:.1f} MB)")

            with col2:
                material_name = st.text_input(
                    "Material",
                    placeholder="e.g., Graphene",
                    help="Material name for AI literature search",
                    key="material_path"
                )

            # Advanced options for large files
            with st.expander("⚙️ Advanced Options", expanded=False):
                col_a, col_b = st.columns(2)
                with col_a:
                    downsample = st.checkbox(
                        "Downsample map",
                        help="Reduce map resolution for faster processing"
                    )
                    if downsample:
                        downsample_factor = st.slider(
                            "Factor",
                            2, 10, 2,
                            help="Higher = more reduction"
                        )
                with col_b:
                    limit_points = st.checkbox(
                        "Limit points",
                        help="Process only first N points"
                    )
                    if limit_points:
                        max_points = st.number_input(
                            "Max points (k)",
                            10, 1000, 100
                        ) * 1000
    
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
    
    # Process the file (uploaded or from path)
    if uploaded_file is not None or (file_path and os.path.exists(file_path)):
        with custom_spinner("Processing file..."):
            try:
                # Read file content - from upload or file path
                if uploaded_file is not None:
                    file_content = uploaded_file.getvalue().decode('utf-8')
                else:  # file_path
                    st.info(f"Reading file from: {file_path}")
                    file_content = read_large_file(file_path)
                
                # Apply downsampling if enabled
                if downsample:
                    st.info(f"🔄 Downsampling data with factor {downsample_factor}")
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

                # Apply point limit if enabled
                if limit_points and len(data) > max_points:
                    st.warning(f"⚠️ Limiting data from {len(data)} to {max_points} points")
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

                            # EXCLUDE REGIONS SECTION - MOVED BEFORE PREVIEW
                            st.markdown("---")
                            st.markdown("### 🚫 Exclude Peak Regions")

                            # Initialize excluded regions in session state if not present
                            if 'excluded_regions' not in st.session_state:
                                st.session_state.excluded_regions = []

                            # Get the spectrum range
                            if 'data' in st.session_state:
                                min_shift, max_shift = get_spectrum_range(st.session_state.data)
                                shift_range = max_shift - min_shift
                            else:
                                min_shift, max_shift = 0, 2000
                                shift_range = 2000

                            col_excl1, col_excl2 = st.columns([2, 1])

                            with col_excl1:
                                st.info("💡 Exclude spectral regions (e.g., strong peaks) from background calculation for better results")

                                # Add new region with sliders for visual feedback
                                st.markdown("**Define Region to Exclude:**")
                                col_slider1, col_slider2 = st.columns(2)

                                with col_slider1:
                                    new_region_min = st.slider(
                                        "Start (cm⁻¹)",
                                        min_value=float(min_shift),
                                        max_value=float(max_shift),
                                        value=float(min_shift + shift_range * 0.3),
                                        step=1.0,
                                        key="exclude_min_slider"
                                    )
                                with col_slider2:
                                    new_region_max = st.slider(
                                        "End (cm⁻¹)",
                                        min_value=float(min_shift),
                                        max_value=float(max_shift),
                                        value=float(min_shift + shift_range * 0.5),
                                        step=1.0,
                                        key="exclude_max_slider"
                                    )

                                col_btn1, col_btn2 = st.columns(2)
                                with col_btn1:
                                    if st.button("➕ Add Excluded Region", type="primary"):
                                        if new_region_min < new_region_max:
                                            st.session_state.excluded_regions.append((new_region_min, new_region_max))
                                            st.success(f"✓ Added region: {new_region_min:.1f} - {new_region_max:.1f} cm⁻¹")
                                            st.rerun()
                                        else:
                                            st.error("Min must be less than Max!")

                                with col_btn2:
                                    if st.button("🗑️ Clear All Regions") and st.session_state.excluded_regions:
                                        st.session_state.excluded_regions = []
                                        st.success("✓ All regions cleared")
                                        st.rerun()

                            with col_excl2:
                                # Show current excluded regions with delete buttons
                                if st.session_state.excluded_regions:
                                    st.markdown("**Excluded Regions:**")
                                    for i, (region_min, region_max) in enumerate(st.session_state.excluded_regions):
                                        col_reg1, col_reg2 = st.columns([3, 1])
                                        with col_reg1:
                                            st.write(f"{i+1}. {region_min:.1f} - {region_max:.1f} cm⁻¹")
                                        with col_reg2:
                                            if st.button("❌", key=f"delete_region_{i}"):
                                                st.session_state.excluded_regions.pop(i)
                                                st.rerun()
                                else:
                                    st.info("No regions excluded")

                            # LIVE PREVIEW - Show real-time preview of background subtraction
                            st.markdown("---")
                            st.markdown("### 🔍 Live Preview")

                            if 'sample_spectrum' in locals():
                                try:
                                    # Get spectrum data
                                    raman_shift = sample_spectrum['Raman_shift'].values
                                    intensity = sample_spectrum['Intensity'].values

                                    # Apply background subtraction with current parameters
                                    excluded_regions = st.session_state.excluded_regions if 'excluded_regions' in st.session_state else None
                                    background, subtracted = subtract_background(
                                        raman_shift,
                                        intensity,
                                        exclude_regions=excluded_regions,
                                        **bg_params
                                    )

                                    # Create side-by-side subplots
                                    from plotly.subplots import make_subplots
                                    fig = make_subplots(
                                        rows=1, cols=3,
                                        subplot_titles=('Original Spectrum', 'Estimated Background', 'Corrected Spectrum'),
                                        horizontal_spacing=0.08
                                    )

                                    # Plot 1: Original spectrum
                                    fig.add_trace(go.Scatter(
                                        x=raman_shift,
                                        y=intensity,
                                        mode='lines',
                                        name='Original',
                                        line=dict(color='#2c3e50', width=2),
                                        showlegend=False
                                    ), row=1, col=1)

                                    # Plot 2: Original + Background overlay
                                    fig.add_trace(go.Scatter(
                                        x=raman_shift,
                                        y=intensity,
                                        mode='lines',
                                        name='Original',
                                        line=dict(color='#95a5a6', width=1.5),
                                        showlegend=False
                                    ), row=1, col=2)

                                    fig.add_trace(go.Scatter(
                                        x=raman_shift,
                                        y=background,
                                        mode='lines',
                                        name='Background',
                                        line=dict(color='#3498db', width=2.5, dash='dash'),
                                        showlegend=False
                                    ), row=1, col=2)

                                    # Add excluded regions as shaded areas in ALL subplots
                                    if excluded_regions:
                                        for region_min, region_max in excluded_regions:
                                            # Add to all 3 subplots
                                            for col in [1, 2, 3]:
                                                fig.add_vrect(
                                                    x0=region_min,
                                                    x1=region_max,
                                                    fillcolor="red",
                                                    opacity=0.15,
                                                    layer="below",
                                                    line_width=0,
                                                    row=1,
                                                    col=col
                                                )

                                    # Plot 3: Corrected spectrum
                                    fig.add_trace(go.Scatter(
                                        x=raman_shift,
                                        y=subtracted,
                                        mode='lines',
                                        name='Corrected',
                                        line=dict(color='#e74c3c', width=2),
                                        showlegend=False
                                    ), row=1, col=3)

                                    # Update layout with minimal margins
                                    fig.update_xaxes(title_text="Raman Shift (cm⁻¹)", row=1, col=1, automargin=True)
                                    fig.update_xaxes(title_text="Raman Shift (cm⁻¹)", row=1, col=2, automargin=True)
                                    fig.update_xaxes(title_text="Raman Shift (cm⁻¹)", row=1, col=3, automargin=True)

                                    fig.update_yaxes(title_text="Intensity", row=1, col=1, automargin=True)
                                    fig.update_yaxes(title_text="Intensity", row=1, col=2, automargin=True)
                                    fig.update_yaxes(title_text="Intensity", row=1, col=3, automargin=True)

                                    fig.update_layout(
                                        height=400,
                                        showlegend=False,
                                        margin=dict(l=10, r=10, t=40, b=10),
                                        plot_bgcolor='white',
                                        paper_bgcolor='white'
                                    )

                                    st.plotly_chart(fig, use_container_width=True, key="bg_live_preview")

                                    # Show quality metrics
                                    col_m1, col_m2, col_m3 = st.columns(3)
                                    with col_m1:
                                        st.metric("Original Max", f"{np.max(intensity):.0f}")
                                    with col_m2:
                                        st.metric("Background Max", f"{np.max(background):.0f}")
                                    with col_m3:
                                        st.metric("Corrected Max", f"{np.max(subtracted):.0f}")

                                except Exception as e:
                                    st.warning(f"Preview unavailable: {str(e)}")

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

                    # Spectrum Cropping Section
                    with st.expander("✂️ Spectrum Cropping / ROI Selection", expanded=True):
                        st.info("Select a specific region of the spectrum to analyze. This crop will be applied to the entire map.")
                        
                        # Initialize crop params in session state if not present
                        if 'crop_params' not in st.session_state:
                            st.session_state.crop_params = None
                        if 'is_cropped' not in st.session_state:
                            st.session_state.is_cropped = False
                            
                        # Get current range from the FULL data (not the potentially already cropped sample_spectrum)
                        # We use min_shift and max_shift which were calculated from the full dataset earlier
                        
                        # Sliders for crop range
                        col_crop1, col_crop2 = st.columns(2)
                        with col_crop1:
                            crop_min = st.number_input(
                                "Min Raman Shift (cm⁻¹)",
                                min_value=float(min_shift),
                                max_value=float(max_shift),
                                value=float(st.session_state.crop_params[0]) if st.session_state.crop_params else float(min_shift),
                                step=1.0,
                                key="crop_min_input"
                            )
                        with col_crop2:
                            crop_max = st.number_input(
                                "Max Raman Shift (cm⁻¹)",
                                min_value=float(min_shift),
                                max_value=float(max_shift),
                                value=float(st.session_state.crop_params[1]) if st.session_state.crop_params else float(max_shift),
                                step=1.0,
                                key="crop_max_input"
                            )
                            
                        # Apply and Reset buttons
                        col_btn_crop1, col_btn_crop2 = st.columns(2)
                        with col_btn_crop1:
                            if st.button("Apply Crop", type="primary"):
                                if crop_min < crop_max:
                                    st.session_state.crop_params = (crop_min, crop_max)
                                    st.session_state.is_cropped = True
                                    st.success(f"✓ Crop applied: {crop_min:.1f} - {crop_max:.1f} cm⁻¹")
                                    st.rerun()
                                else:
                                    st.error("Min must be less than Max!")
                                    
                        with col_btn_crop2:
                            if st.session_state.is_cropped and st.button("Reset to Full Range"):
                                st.session_state.crop_params = None
                                st.session_state.is_cropped = False
                                st.success("✓ Reset to full range")
                                st.rerun()
                                
                        # Apply crop to sample_spectrum if active
                        if st.session_state.is_cropped and st.session_state.crop_params:
                            c_min, c_max = st.session_state.crop_params
                            mask = (sample_spectrum['Raman_shift'] >= c_min) & (sample_spectrum['Raman_shift'] <= c_max)
                            sample_spectrum = sample_spectrum[mask].copy()
                            
                            # Show preview of cropped spectrum
                            st.markdown("**Preview of Cropped Spectrum:**")
                            fig_crop = go.Figure()
                            fig_crop.add_trace(go.Scatter(
                                x=sample_spectrum['Raman_shift'],
                                y=sample_spectrum['Intensity'],
                                mode='lines',
                                name='Cropped Spectrum',
                                line=dict(color='#e74c3c', width=2)
                            ))
                            fig_crop.update_layout(
                                xaxis_title="Raman Shift (cm⁻¹)",
                                yaxis_title="Intensity",
                                height=300,
                                margin=dict(l=10, r=10, t=30, b=10)
                            )
                            st.plotly_chart(fig_crop, use_container_width=True)
                        elif not st.session_state.is_cropped:
                             # Show preview of selection on full spectrum
                             st.markdown("**Preview of Selection:**")
                             fig_preview = go.Figure()
                             fig_preview.add_trace(go.Scatter(
                                 x=sample_spectrum['Raman_shift'],
                                 y=sample_spectrum['Intensity'],
                                 mode='lines',
                                 name='Full Spectrum',
                                 line=dict(color='gray', width=1)
                             ))
                             # Add shaded region for selection
                             fig_preview.add_vrect(
                                 x0=crop_min,
                                 x1=crop_max,
                                 fillcolor="green",
                                 opacity=0.1,
                                 layer="below",
                                 line_width=0,
                             )
                             fig_preview.update_layout(
                                xaxis_title="Raman Shift (cm⁻¹)",
                                yaxis_title="Intensity",
                                height=300,
                                margin=dict(l=10, r=10, t=30, b=10)
                            )
                             st.plotly_chart(fig_preview, use_container_width=True)

                    # Create placeholder containers for proper ordering
                    # Container 1 will show the graph (but we fill it later)
                    graph_container = st.container()
                    # Container 2 will show the fit method selector
                    fit_method_container = st.container()

                    # Add fit method selector in its container
                    with fit_method_container:
                        pass  # Will be filled below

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

                    # Initialize num_peaks to avoid UnboundLocalError
                    num_peaks = 0

                    with col1:
                        manual_mode = st.checkbox("Manual Peak Selection", value=False)

                        if manual_mode:
                            # Manual peak selection
                            st.markdown("### Peak Configuration")
                            
                            # Note about Save/Load Settings
                            st.info("💡 **Tip:** Use the '💾 Save/Load Settings' section at the top of the page to save and load your manual peak configurations including all parameters and constraints!")

                            # Determine initial values (from preset or default)
                            default_num_peaks = st.session_state.get('num_peaks_preset', 2)
                            
                            num_peaks = st.number_input("Number of Peaks", min_value=1, max_value=10, value=default_num_peaks, key="num_peaks_input")
                            st.session_state.num_peaks = num_peaks # Update session state
                            
                            # Add Rigid Constraint option
                            default_rigid = st.session_state.get('use_rigid_preset', False)
                            use_rigid_constraints = st.checkbox(
                                "🔒 Use Rigid Constraints",
                                value=default_rigid,
                                help="Enforce strict bounds on peak parameters during fitting. Useful for forcing peaks to stay within specific ranges."
                            )
                            
                            # Initialize parameters for each peak
                            peak_params = []
                            peak_constraints = {}  # Store constraints for each peak
                            
                            # Get preset peak data if available
                            preset_peaks = st.session_state.get('peak_data_preset', [])
                            preset_constraints = st.session_state.get('constraints_preset', {})
                            
                            for i in range(num_peaks):
                                st.markdown(f"**Peak {i+1}**")
                                
                                # Determine default values for this peak
                                # If we have a preset for this peak index, use it
                                p_amp = float(np.max(sample_spectrum['Intensity']) * 0.8)
                                p_pos = float(min_shift + (max_shift-min_shift)/(num_peaks+1)*(i+1))
                                p_width = 5.0
                                
                                if i < len(preset_peaks):
                                    p_data = preset_peaks[i]
                                    p_amp = p_data.get('amplitude', p_amp)
                                    p_pos = p_data.get('position', p_pos)
                                    p_width = p_data.get('width', p_width)

                                col_p1, col_p2, col_p3 = st.columns(3)
                                with col_p1:
                                    amp = st.number_input(
                                        f"Amplitude", 
                                        value=float(p_amp), 
                                        key=f"amp_{i}",
                                        min_value=0.0
                                    )
                                with col_p2:
                                    pos = st.number_input(
                                        f"Position", 
                                        value=float(p_pos), 
                                        key=f"pos_{i}",
                                        min_value=float(min_shift),
                                        max_value=float(max_shift)
                                    )
                                    # Clamp pos to ensure it's within current bounds (fixes stale state issues after cropping)
                                    pos = max(float(min_shift), min(float(max_shift), pos))
                                with col_p3:
                                    width = st.number_input(
                                        f"Width", 
                                        value=float(p_width), 
                                        key=f"width_{i}",
                                        min_value=0.1,
                                        max_value=100.0
                                    )
                                
                                # If rigid constraints are enabled, show range inputs
                                if use_rigid_constraints:
                                    with st.expander(f"⚙️ Constraints for Peak {i+1}", expanded=False):
                                        col_c1, col_c2 = st.columns(2)
                                        
                                        # Get preset constraints for this peak if available
                                        c_amp_min, c_amp_max = 0.0, amp * 1.5
                                        c_pos_min, c_pos_max = max(float(min_shift), pos - 10.0), min(float(max_shift), pos + 10.0)
                                        c_width_min, c_width_max = max(0.1, width * 0.5), min(100.0, width * 2.0)
                                        
                                        # Check if we have preset constraints (handle both int and str keys)
                                        pc = None
                                        if i in preset_constraints:
                                            pc = preset_constraints[i]
                                        elif str(i) in preset_constraints:
                                            pc = preset_constraints[str(i)]
                                            
                                        if pc:
                                            if 'amplitude' in pc: c_amp_min, c_amp_max = pc['amplitude']
                                            if 'position' in pc: c_pos_min, c_pos_max = pc['position']
                                            if 'width' in pc: c_width_min, c_width_max = pc['width']
                                        
                                        with col_c1:
                                            st.markdown("**Amplitude Range**")
                                            amp_min = st.number_input(
                                                "Min",
                                                value=float(c_amp_min),
                                                key=f"amp_min_{i}",
                                                min_value=0.0
                                            )
                                            amp_max = st.number_input(
                                                "Max",
                                                value=max(float(c_amp_max), amp_min),
                                                key=f"amp_max_{i}",
                                                min_value=amp_min
                                            )
                                        
                                        with col_c2:
                                            st.markdown("**Position Range (cm⁻¹)**")
                                            pos_min = st.number_input(
                                                "Min",
                                                value=float(c_pos_min),
                                                key=f"pos_min_{i}",
                                                min_value=float(min_shift),
                                                max_value=float(max_shift)
                                            )
                                            pos_max = st.number_input(
                                                "Max",
                                                value=max(float(c_pos_max), pos_min),
                                                key=f"pos_max_{i}",
                                                min_value=pos_min,
                                                max_value=float(max_shift)
                                            )
                                        
                                        st.markdown("**Width Range (cm⁻¹)**")
                                        col_w1, col_w2 = st.columns(2)
                                        with col_w1:
                                            width_min = st.number_input(
                                                "Min",
                                                value=float(c_width_min),
                                                key=f"width_min_{i}",
                                                min_value=0.1
                                            )
                                        with col_w2:
                                            width_max = st.number_input(
                                                "Max",
                                                value=max(float(c_width_max), width_min),
                                                key=f"width_max_{i}",
                                                min_value=width_min,
                                                max_value=100.0
                                            )
                                        
                                        # Store constraints
                                        peak_constraints[i] = {
                                            'amplitude': (amp_min, amp_max),
                                            'position': (pos_min, pos_max),
                                            'width': (width_min, width_max)
                                        }
                                
                                # Add parameters for this peak
                                peak_params.extend([amp, pos, width, 0])
                            
                            # Add global baseline
                            baseline = st.number_input("Baseline", value=float(np.min(sample_spectrum['Intensity'])))
                            peak_params.append(baseline)
                            
                            # Store constraints in session state for use in fitting
                            if use_rigid_constraints:
                                st.session_state.peak_constraints = peak_constraints
                                st.session_state.use_rigid_constraints = True
                            else:
                                st.session_state.peak_constraints = None
                                st.session_state.use_rigid_constraints = False
                                
                            
                            # Store manual peak data in session state for later export via Save/Load Settings
                            # Reconstruct structured peak data
                            current_peaks_data = []
                            for i in range(num_peaks):
                                # Extract from flat peak_params list: [amp, pos, width, 0, ...]
                                idx = i * 4
                                current_peaks_data.append({
                                    "amplitude": peak_params[idx],
                                    "position": peak_params[idx+1],
                                    "width": peak_params[idx+2]
                                })
                            
                            # Store in session state
                            st.session_state.manual_peak_mode = True
                            st.session_state.peak_data_preset = current_peaks_data
                            # peak_constraints and use_rigid_constraints are already set above
                            
                            
                        else:
                            # Automatic peak detection options
                            st.markdown("### Peak Detection Settings")
                            
                            col_sens1, col_sens2 = st.columns(2)
                            with col_sens1:
                                sensitivity = st.slider(
                                    "Detection Sensitivity", 
                                    min_value=0.01, 
                                    max_value=1.0, 
                                    value=0.05, 
                                    step=0.01,
                                    help="Lower values detect smaller peaks (more sensitive). Higher values detect only prominent peaks."
                                )
                            with col_sens2:
                                min_peak_width = st.number_input(
                                    "Min Peak Width (cm⁻¹)",
                                    min_value=1.0,
                                    max_value=50.0,
                                    value=5.0,
                                    help="Minimum width for a peak to be detected."
                                )
                            
                            # Store sensitivity in session state for use in detection functions
                            st.session_state.peak_sensitivity = sensitivity
                            st.session_state.min_peak_width = min_peak_width

                            # Automatic peak detection based on literature with improved validation
                            if 'literature_peaks' in st.session_state and st.session_state.literature_peaks:
                                try:
                                    # Validate literature peaks format (silent validation)
                                    valid_peaks = []
                                    for peak in st.session_state.literature_peaks:
                                        if isinstance(peak, dict) and 'position' in peak:
                                            # Ensure position is a valid number
                                            try:
                                                peak['position'] = float(peak['position'])
                                                valid_peaks.append(peak)
                                            except (ValueError, TypeError):
                                                continue  # Silently skip invalid peaks

                                    if not valid_peaks:
                                        # Fall back to automatic detection
                                        raise ValueError("No valid literature peaks")
                                
                                    # Filter literature peaks based on spectrum range
                                    filtered_peaks_raw = [p for p in valid_peaks
                                                     if min_shift <= p['position'] <= max_shift]

                                    if not filtered_peaks_raw:
                                        # Fall back to automatic detection
                                        raise ValueError("No literature peaks in range")

                                    # Add height and width to filtered peaks from spectrum data
                                    filtered_peaks = []
                                    for p in filtered_peaks_raw:
                                        # Find approximate height from spectrum at this position
                                        idx = np.argmin(np.abs(sample_spectrum['Raman_shift'].values - p['position']))
                                        height = sample_spectrum['Intensity'].values[idx]

                                        # Estimate width based on intensity descriptor or use default
                                        intensity_str = p.get('intensity', 'medium').lower()
                                        if 'sharp' in intensity_str or 'narrow' in intensity_str:
                                            width = 10.0
                                        elif 'broad' in intensity_str or 'wide' in intensity_str:
                                            width = 50.0
                                        else:
                                            width = 25.0

                                        # Create enriched peak dict
                                        enriched_peak = {
                                            'position': p['position'],
                                            'assignment': p.get('assignment', 'Unknown'),
                                            'height': height,
                                            'width': width,
                                            'source': p.get('source', 'Literature'),
                                            'intensity': p.get('intensity', 'medium')
                                        }
                                        filtered_peaks.append(enriched_peak)

                                    # Store peaks in session state for visualization
                                    st.session_state.filtered_peaks = filtered_peaks
                                    st.session_state.peak_source = 'literature'

                                    # Dropdown menu for peak selection
                                    st.markdown("### 🎯 Select Peaks to Fit")

                                    # Create options for multiselect
                                    peak_options = []
                                    peak_dict = {}
                                    for peak in filtered_peaks:
                                        assignment = peak.get('assignment', 'Unknown')
                                        label = f"{peak['position']:.1f} cm⁻¹ - {assignment}"
                                        peak_options.append(label)
                                        peak_dict[label] = peak

                                    st.markdown("**📋 Peak Selection:**")
                                    selected_labels = st.multiselect(
                                        "Choose peaks:",
                                        options=peak_options,
                                        default=[],
                                        help="Start typing to search!",
                                        label_visibility="collapsed",
                                        key="lit_peak_select"
                                    )

                                    # Convert to peak objects
                                    selected_peaks = [peak_dict[label] for label in selected_labels]

                                    # Show the interactive graph in the container ABOVE
                                    with graph_container:
                                        st.markdown("---")
                                        st.markdown("### 📊 Interactive Peak Selection Visualization")
                                        st.info("Select peaks in the dropdown menu below to see them highlighted here")

                                        # Create and show the interactive plot
                                        viz_fig = create_interactive_peak_plot(
                                            sample_spectrum['Raman_shift'].values,
                                            sample_spectrum['Intensity'].values,
                                            detected_peaks=filtered_peaks,
                                            selected_peaks=selected_peaks,
                                            title=""
                                        )
                                        st.plotly_chart(viz_fig, use_container_width=True, key="lit_peak_viz")

                                        # SMART PEAK STATISTICS - Show detailed info about detected peaks
                                        if filtered_peaks:
                                            st.markdown("#### 📈 Peak Statistics & Analysis")

                                            # Create dataframe with peak statistics
                                            peak_stats = []
                                            for i, peak in enumerate(filtered_peaks):
                                                # Calculate additional stats
                                                prominence = peak.get('height', 0) - np.min(sample_spectrum['Intensity'].values)
                                                snr = peak.get('height', 0) / (np.std(sample_spectrum['Intensity'].values) + 1e-10)

                                                peak_stats.append({
                                                    '#': i + 1,
                                                    'Position (cm⁻¹)': f"{peak['position']:.2f}",
                                                    'Assignment': peak.get('assignment', 'Unknown'),
                                                    'Intensity': f"{peak.get('height', 0):.0f}",
                                                    'Width (cm⁻¹)': f"{peak.get('width', 0):.2f}",
                                                    'Prominence': f"{prominence:.0f}",
                                                    'SNR': f"{snr:.1f}",
                                                    'Selected': '✓' if peak in selected_peaks else ''
                                                })

                                            df_stats = pd.DataFrame(peak_stats)

                                            # Color code selected rows
                                            st.dataframe(
                                                df_stats,
                                                use_container_width=True,
                                                hide_index=True,
                                                height=min(400, len(df_stats) * 35 + 50)
                                            )

                                            # Summary metrics
                                            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                                            with col_s1:
                                                st.metric("Total Peaks", len(filtered_peaks))
                                            with col_s2:
                                                st.metric("Selected", len(selected_peaks))
                                            with col_s3:
                                                avg_intensity = np.mean([p.get('height', 0) for p in filtered_peaks])
                                                st.metric("Avg Intensity", f"{avg_intensity:.0f}")
                                            with col_s4:
                                                if selected_peaks:
                                                    avg_width = np.mean([p.get('width', 0) for p in selected_peaks])
                                                    st.metric("Avg Width (Selected)", f"{avg_width:.1f}")
                                                else:
                                                    st.metric("Avg Width (Selected)", "N/A")

                                        st.markdown("---")

                                    # Summary
                                    if selected_peaks:
                                        st.success(f"✓ {len(selected_peaks)} selected")
                                    else:
                                        st.info("Select peaks to fit →")

                                    num_peaks = len(selected_peaks)
                                    if num_peaks > 0:
                                        # Get initial parameters with error handling
                                        try:
                                            peak_params, _ = guess_initial_parameters(
                                                sample_spectrum['Raman_shift'].values,
                                                sample_spectrum['Intensity'].values,
                                                selected_peaks
                                            )
                                        except Exception as e:
                                            raise ValueError(f"Parameter initialization failed: {str(e)}")
                                    else:
                                        raise ValueError("No peaks selected")
                                        
                                except (ValueError, Exception) as e:
                                    # Fall back to automatic detection if literature analysis fails
                                    st.info("Falling back to automatic peak detection from spectrum.")
                            else:
                                # Material Presets + Automatic peak detection
                                st.markdown("### 🎯 Peak Selection")

                                # Add material presets option
                                use_preset = st.checkbox("📋 Use Material Preset", value=False, help="Quick start with common materials")

                                if use_preset:
                                    presets = create_material_presets()
                                    preset_names = list(presets.keys())

                                    selected_material = st.selectbox(
                                        "Select Material",
                                        preset_names,
                                        help="Choose a preset for common materials"
                                    )

                                    st.info(f"ℹ️ {presets[selected_material]['description']}")

                                    if selected_material != "Custom":
                                        preset_peaks = presets[selected_material]['peaks']
                                        st.success(f"✓ Loaded {len(preset_peaks)} peaks from {selected_material} preset")

                                        # Convert preset to detected_peaks format
                                        detected_peaks = []
                                        for p in preset_peaks:
                                            # Find approximate height from spectrum at this position
                                            idx = np.argmin(np.abs(sample_spectrum['Raman_shift'].values - p['position']))
                                            height = sample_spectrum['Intensity'].values[idx]

                                            detected_peaks.append({
                                                'position': p['position'],
                                                'height': height,
                                                'width': p['width'],
                                                'assignment': p['name']
                                            })
                                    else:
                                        detected_peaks = []
                                else:
                                    # Automatic peak detection from spectrum
                                    detected_peaks = detect_peaks(
                                        sample_spectrum['Raman_shift'].values,
                                        sample_spectrum['Intensity'].values
                                    )

                                if detected_peaks:
                                    st.success(f"✅ Found {len(detected_peaks)} peaks")

                                    # Store peaks in session state for visualization
                                    st.session_state.filtered_peaks = detected_peaks
                                    st.session_state.peak_source = 'automatic'

                                    # Create options
                                    peak_options = []
                                    peak_dict = {}
                                    for peak in detected_peaks:
                                        assignment = peak.get('assignment', '')
                                        if assignment:
                                            label = f"{peak['position']:.1f} cm⁻¹ - {assignment}"
                                        else:
                                            label = f"{peak['position']:.1f} cm⁻¹"
                                        peak_options.append(label)
                                        peak_dict[label] = peak

                                    st.markdown("**📋 Peak Selection:**")
                                    selected_labels = st.multiselect(
                                        "Choose peaks:",
                                        options=peak_options,
                                        default=[],
                                        help="Start typing to search!",
                                        label_visibility="collapsed",
                                        key="auto_peak_select"
                                    )

                                    # Convert to peak objects
                                    selected_peaks = [peak_dict[label] for label in selected_labels]

                                    # Show the interactive graph in the container ABOVE
                                    with graph_container:
                                        st.markdown("---")
                                        st.markdown("### 📊 Interactive Peak Selection Visualization")
                                        st.info("Select peaks in the dropdown menu below to see them highlighted here")

                                        # Create and show the interactive plot
                                        viz_fig = create_interactive_peak_plot(
                                            sample_spectrum['Raman_shift'].values,
                                            sample_spectrum['Intensity'].values,
                                            detected_peaks=detected_peaks,
                                            selected_peaks=selected_peaks,
                                            title=""
                                        )
                                        st.plotly_chart(viz_fig, use_container_width=True, key="auto_peak_viz")

                                        # SMART PEAK STATISTICS - Show detailed info about detected peaks
                                        if detected_peaks:
                                            st.markdown("#### 📈 Peak Statistics & Analysis")

                                            # Create dataframe with peak statistics
                                            peak_stats = []
                                            for i, peak in enumerate(detected_peaks):
                                                # Calculate additional stats
                                                prominence = peak.get('height', 0) - np.min(sample_spectrum['Intensity'].values)
                                                snr = peak.get('height', 0) / (np.std(sample_spectrum['Intensity'].values) + 1e-10)

                                                peak_stats.append({
                                                    '#': i + 1,
                                                    'Position (cm⁻¹)': f"{peak['position']:.2f}",
                                                    'Assignment': peak.get('assignment', 'Auto-detected'),
                                                    'Intensity': f"{peak.get('height', 0):.0f}",
                                                    'Width (cm⁻¹)': f"{peak.get('width', 0):.2f}",
                                                    'Prominence': f"{prominence:.0f}",
                                                    'SNR': f"{snr:.1f}",
                                                    'Selected': '✓' if peak in selected_peaks else ''
                                                })

                                            df_stats = pd.DataFrame(peak_stats)

                                            # Color code selected rows
                                            st.dataframe(
                                                df_stats,
                                                use_container_width=True,
                                                hide_index=True,
                                                height=min(400, len(df_stats) * 35 + 50)
                                            )

                                            # Summary metrics
                                            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
                                            with col_s1:
                                                st.metric("Total Peaks", len(detected_peaks))
                                            with col_s2:
                                                st.metric("Selected", len(selected_peaks))
                                            with col_s3:
                                                avg_intensity = np.mean([p.get('height', 0) for p in detected_peaks])
                                                st.metric("Avg Intensity", f"{avg_intensity:.0f}")
                                            with col_s4:
                                                if selected_peaks:
                                                    avg_width = np.mean([p.get('width', 0) for p in selected_peaks])
                                                    st.metric("Avg Width (Selected)", f"{avg_width:.1f}")
                                                else:
                                                    st.metric("Avg Width (Selected)", "N/A")

                                        st.markdown("---")

                                    # Summary
                                    if selected_peaks:
                                        st.success(f"✓ {len(selected_peaks)} selected")
                                    else:
                                        st.info("Select peaks to fit →")

                                    num_peaks = len(selected_peaks)
                                    if num_peaks > 0:
                                        # Generate parameters
                                        peak_params = []
                                        for peak in selected_peaks:
                                            peak_params.extend([peak['height'], peak['position'], peak['width'] / 2, 0])
                                        peak_params.append(np.min(sample_spectrum['Intensity']))
                                else:
                                    st.warning("No peaks detected. Try adjusting parameters or use manual mode.")
                                    num_peaks = 0
                        
                        if num_peaks > 0 and st.button("Fit Peaks"):
                            with custom_spinner("Performing robust peak fitting..."):
                                # Store the fitting method in session state
                                st.session_state.fit_method = 'lmfit' if use_lmfit and LMFIT_AVAILABLE else 'curve_fit'
                                
                                # Use the new robust fitting function
                                popt, fit_info = robust_multi_peak_fit(
                                    sample_spectrum['Raman_shift'].values,
                                    sample_spectrum['Intensity'].values,
                                    peak_params,
                                    num_peaks,
                                    max_iterations=5
                                )
                                
                                # Display fit statistics
                                if fit_info.get('success', False):
                                    if 'r_squared' in fit_info:
                                        quality_metric = f"R²: {fit_info['r_squared']:.4f}"
                                    elif 'stats' in fit_info and 'redchi' in fit_info['stats']:
                                        quality_metric = f"χ²: {fit_info['stats']['redchi']:.4f}"
                                    else:
                                        quality_metric = ""
                                        
                                    st.success(f"Fit completed successfully ({quality_metric})")
                                    
                                    # Show detailed statistics if available
                                    with st.expander("Fit Statistics"):
                                        if 'stats' in fit_info:
                                            st.write(f"- Chi-square: {fit_info['stats'].get('chisqr', 'N/A')}")
                                            st.write(f"- Reduced chi-square: {fit_info['stats'].get('redchi', 'N/A')}")
                                            st.write(f"- AIC: {fit_info['stats'].get('aic', 'N/A')}")
                                            st.write(f"- BIC: {fit_info['stats'].get('bic', 'N/A')}")
                                            st.write(f"- Function evaluations: {fit_info['stats'].get('nfev', 'N/A')}")
                                        elif 'r_squared' in fit_info:
                                            st.write(f"- R-squared: {fit_info['r_squared']:.4f}")
                                            if 'rmse' in fit_info:
                                                st.write(f"- RMSE: {fit_info['rmse']:.4f}")
                                else:
                                    st.warning(f"Fit completed with issues: {fit_info.get('message', 'Unknown error')}")
                                    st.info("Using best available parameters. You might need to adjust them manually.")
                            
                            # Store the parameters and settings
                            st.session_state.fit_params = popt
                            st.session_state.num_peaks = num_peaks
                            st.session_state.fit_info = fit_info  # Store fit_info in session state
                    
                    with col2:
                        # Show fit results with improved validation and error handling
                        if 'fit_params' in st.session_state and st.session_state.fit_params is not None and 'num_peaks' in st.session_state and st.session_state.num_peaks > 0:
                            try:
                                # Ensure sample_spectrum is valid
                                if sample_spectrum is None or len(sample_spectrum) == 0:
                                    st.error("No spectrum data available for fitting.")
                                else:
                                    # Validate fit parameters
                                    if len(st.session_state.fit_params) < st.session_state.num_peaks * 4 + 1:
                                        st.warning(f"Fit parameters length ({len(st.session_state.fit_params)}) does not match expected length for {st.session_state.num_peaks} peaks. Auto-adjusting.")
                                        # Adjust num_peaks to match parameters length if needed
                                        adjusted_num_peaks = (len(st.session_state.fit_params) - 1) // 4
                                        if adjusted_num_peaks > 0:
                                            st.session_state.num_peaks = adjusted_num_peaks
                                        else:
                                            st.error("Invalid fit parameters. Cannot display fit results.")
                                            return
                                    
                                    # Get peak assignments if available
                                    peak_assignments = None
                                    if 'literature_peaks' in st.session_state and st.session_state.literature_peaks and not manual_mode:
                                        peak_assignments = [
                                            p.get('assignment', 'Unknown') 
                                            for p in st.session_state.literature_peaks[:st.session_state.num_peaks]
                                        ]
                                    
                                    # Show the fit plot with error handling
                                    fit_fig, components = show_fit_plot(
                                        sample_spectrum, 
                                        st.session_state.fit_params, 
                                        st.session_state.num_peaks,
                                        peak_assignments,
                                        st.session_state.get('fit_info', None)  # Use stored fit_info from session state
                                    )
                                    
                                    # Check if the figure is valid before displaying
                                    if fit_fig is not None:
                                        st.plotly_chart(fit_fig, use_container_width=True)
                                    else:
                                        st.error("Failed to generate fit plot. Please try adjusting fit parameters.")
                                        
                            except Exception as e:
                                st.error(f"Error displaying fit results: {str(e)}")
                                import traceback
                                st.error(traceback.format_exc())
                            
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

                            # DOWNLOAD FITTED RESULTS
                            st.markdown("---")
                            st.markdown("#### 💾 Download Fit Results")

                            col_fit_dl1, col_fit_dl2, col_fit_dl3 = st.columns(3)

                            with col_fit_dl1:
                                # Download fit parameters as CSV
                                csv_fit = results_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Fit Parameters (CSV)",
                                    data=csv_fit,
                                    file_name="fitted_parameters.csv",
                                    mime="text/csv",
                                    help="Download fitted peak parameters"
                                )

                            with col_fit_dl2:
                                # Download fitted spectrum data
                                if 'fit_params' in st.session_state and st.session_state.fit_params is not None:
                                    # Reconstruct fitted curve using multi_lorentzian
                                    x_data = sample_spectrum['Raman_shift'].values
                                    y_fit = multi_lorentzian(x_data, *st.session_state.fit_params)

                                    fitted_spectrum_df = pd.DataFrame({
                                        'Raman_shift': x_data,
                                        'Original_Intensity': sample_spectrum['Intensity'].values,
                                        'Fitted_Intensity': y_fit,
                                        'Residual': sample_spectrum['Intensity'].values - y_fit
                                    })

                                    csv_spectrum = fitted_spectrum_df.to_csv(index=False)
                                    st.download_button(
                                        label="📥 Download Fitted Spectrum (CSV)",
                                        data=csv_spectrum,
                                        file_name="fitted_spectrum.csv",
                                        mime="text/csv",
                                        help="Download original, fitted, and residual data"
                                    )

                            with col_fit_dl3:
                                # Download fit plot as image
                                if fit_fig is not None:
                                    try:
                                        import plotly.io as pio
                                        img_fit = pio.to_image(fit_fig, format='png', width=1920, height=1080, scale=2)
                                        st.download_button(
                                            label="📥 Download Fit Plot (PNG)",
                                            data=img_fit,
                                            file_name="fit_plot.png",
                                            mime="image/png",
                                            help="Download high-resolution fit visualization"
                                        )
                                    except (ValueError, ImportError, Exception) as e:
                                        st.warning(f"⚠️ PNG export error: {str(e)}")
                                        st.info("💡 Try: `pip install -U kaleido` or reinstall: `pip uninstall kaleido && pip install kaleido`")
                                        # Offer HTML download as alternative
                                        import plotly.io as pio
                                        html_str = pio.to_html(fit_fig, include_plotlyjs='cdn')
                                        st.download_button(
                                            label="📥 Download Fit Plot (HTML)",
                                            data=html_str,
                                            file_name="fit_plot.html",
                                            mime="text/html",
                                            help="Download interactive HTML plot (viewable in browser)"
                                        )

                            # PUBLICATION-QUALITY FIGURE WITH BACKGROUND AND INDIVIDUAL PEAKS
                            st.markdown("---")
                            st.markdown("### 📊 Publication-Quality Fit Visualization")

                            # Custom labels for publication figure
                            with st.expander("📝 Customize Publication Figure Labels & Font Sizes", expanded=False):
                                pub_title = st.text_input(
                                    "Figure Title",
                                    value="Raman Spectrum Deconvolution",
                                    key="pub_fig_title",
                                    help="Supports LaTeX: use $...$ for math (e.g., $D/G$ ratio, $\\omega_{D}$)"
                                )

                                col_pub1, col_pub2 = st.columns(2)
                                with col_pub1:
                                    pub_xlabel = st.text_input(
                                        "X-axis Label",
                                        value="Raman Shift (cm⁻¹)",
                                        key="pub_fig_xlabel",
                                        help="Supports LaTeX"
                                    )
                                with col_pub2:
                                    pub_ylabel = st.text_input(
                                        "Y-axis Label",
                                        value="Intensity (a.u.)",
                                        key="pub_fig_ylabel",
                                        help="Supports LaTeX"
                                    )

                                st.markdown("**Font Sizes:**")
                                col_pfs1, col_pfs2, col_pfs3, col_pfs4 = st.columns(4)
                                with col_pfs1:
                                    pub_title_fs = st.number_input(
                                        "Title",
                                        min_value=8,
                                        max_value=48,
                                        value=20,
                                        step=2,
                                        key="pub_fig_title_fs"
                                    )
                                with col_pfs2:
                                    pub_axes_fs = st.number_input(
                                        "Axes Labels",
                                        min_value=8,
                                        max_value=32,
                                        value=16,
                                        step=2,
                                        key="pub_fig_axes_fs"
                                    )
                                with col_pfs3:
                                    pub_tick_fs = st.number_input(
                                        "Tick Labels",
                                        min_value=6,
                                        max_value=24,
                                        value=12,
                                        step=2,
                                        key="pub_fig_tick_fs"
                                    )
                                with col_pfs4:
                                    pub_legend_fs = st.number_input(
                                        "Legend",
                                        min_value=6,
                                        max_value=20,
                                        value=11,
                                        step=1,
                                        key="pub_fig_legend_fs"
                                    )
                                
                                st.markdown("**Legend Names:**")
                                st.info("💡 Customize the names shown in the legend")
                                
                                col_leg1, col_leg2 = st.columns(2)
                                with col_leg1:
                                    legend_data = st.text_input(
                                        "Experimental Data",
                                        value="Experimental Data",
                                        key="legend_data"
                                    )
                                    legend_fit = st.text_input(
                                        "Total Fit",
                                        value="Total Fit",
                                        key="legend_fit"
                                    )
                                    if st.session_state.background_subtracted:
                                        legend_bg = st.text_input(
                                            "Background",
                                            value="Polynomial Background",
                                            key="legend_bg"
                                        )
                                
                                with col_leg2:
                                    # Peak legend names
                                    legend_peaks = {}
                                    for i in range(min(st.session_state.num_peaks, 5)):  # Limit to 5 for UI space
                                        peak_legend = st.text_input(
                                            f"Peak {i+1}",
                                            value=f"Peak {i+1}",
                                            key=f"legend_peak_{i}"
                                        )
                                        legend_peaks[i] = peak_legend

                            try:
                                # Get spectrum data
                                x_data = sample_spectrum['Raman_shift'].values

                                # Check if we have original data with background
                                if 'original_spectrum' in st.session_state and st.session_state.background_subtracted:
                                    # Use ORIGINAL data (with background)
                                    orig_df = st.session_state.original_spectrum
                                    
                                    # Handle cropping for original data
                                    if st.session_state.get('is_cropped', False) and st.session_state.get('crop_params'):
                                        c_min, c_max = st.session_state.crop_params
                                        mask = (orig_df['Raman_shift'] >= c_min) & (orig_df['Raman_shift'] <= c_max)
                                        y_data_original = orig_df.loc[mask, 'Intensity'].values
                                        
                                        # Also filter background
                                        if 'background_spectrum' in st.session_state:
                                            bg_df = st.session_state.background_spectrum
                                            # Ensure we filter background using its own Raman shift column to be safe
                                            bg_mask = (bg_df['Raman_shift'] >= c_min) & (bg_df['Raman_shift'] <= c_max)
                                            background_y = bg_df.loc[bg_mask, 'Intensity'].values
                                        else:
                                            background_y = np.zeros_like(x_data)
                                    else:
                                        # No cropping
                                        y_data_original = orig_df['Intensity'].values
                                        
                                        if 'background_spectrum' in st.session_state:
                                            background_y = st.session_state.background_spectrum['Intensity'].values
                                        else:
                                            background_y = np.zeros_like(x_data)
                                            
                                    has_background_subtraction = True
                                else:
                                    # No background subtraction was applied, use current data (which is already cropped if needed)
                                    y_data_original = sample_spectrum['Intensity'].values
                                    has_background_subtraction = False
                                    background_y = np.zeros_like(x_data)

                                # Calculate fit and components (fit is on background-subtracted data)
                                y_data_subtracted = sample_spectrum['Intensity'].values
                                y_fit = multi_lorentzian(x_data, *st.session_state.fit_params)
                                components = generate_peak_components(x_data, st.session_state.fit_params, st.session_state.num_peaks)

                                # Create figure
                                pub_fig = go.Figure()

                                # 1. Add POLYNOMIAL BACKGROUND as filled area (more visible)
                                if has_background_subtraction:
                                    bg_name = legend_bg if 'legend_bg' in locals() else 'Polynomial Background'
                                    pub_fig.add_trace(go.Scatter(
                                        x=x_data,
                                        y=background_y,
                                        fill='tozeroy',
                                        fillcolor='rgba(220, 220, 220, 0.5)',  # Lighter gray, more opaque
                                        line=dict(color='rgba(100, 100, 100, 1.0)', width=2.5, dash='dot'),  # Darker for visibility
                                        name=bg_name,
                                        showlegend=True,
                                        hovertemplate='<b>Background:</b> %{y:.1f}<extra></extra>'
                                    ))

                                # 2. Add INDIVIDUAL PEAKS - NOT STACKED, each from baseline
                                # Colorblind-friendly palette (Okabe-Ito + extras)
                                peak_colors = [
                                    'rgba(0, 114, 178, 0.35)',      # Blue
                                    'rgba(230, 159, 0, 0.35)',      # Orange
                                    'rgba(86, 180, 233, 0.35)',     # Sky Blue
                                    'rgba(204, 121, 167, 0.35)',    # Reddish Purple
                                    'rgba(213, 94, 0, 0.35)',       # Vermillion
                                    'rgba(0, 158, 115, 0.35)',      # Bluish Green
                                    'rgba(240, 228, 66, 0.35)',     # Yellow
                                    'rgba(100, 100, 100, 0.35)',    # Gray
                                    'rgba(180, 120, 200, 0.35)',    # Purple
                                    'rgba(0, 180, 180, 0.35)'       # Cyan
                                ]

                                # Get baseline (Lorentzian baseline OR polynomial background)
                                baseline_lorentz = components[-1]['y'] if len(components) > st.session_state.num_peaks else np.zeros_like(x_data)
                                base_level = background_y.copy() if has_background_subtraction else baseline_lorentz.copy()

                                # Add each peak individually from baseline (NO STACKING)
                                # Use invisible baseline traces to enable fill for each peak
                                for i in range(st.session_state.num_peaks):
                                    if i < len(components):
                                        peak_component = components[i]
                                        peak_y = peak_component['y']

                                        # Each peak starts from base_level, not stacked
                                        color_idx = i % len(peak_colors)
                                        edge_color = peak_colors[color_idx].replace('0.35', '0.9')

                                        # Create y values: background + this peak only
                                        y_peak_from_base = base_level + (peak_y - baseline_lorentz)

                                        # Add invisible baseline trace to enable fill
                                        pub_fig.add_trace(go.Scatter(
                                            x=x_data,
                                            y=base_level,
                                            mode='lines',
                                            line=dict(width=0),  # Invisible
                                            showlegend=False,
                                            hoverinfo='skip'
                                        ))

                                        # Add peak with fill to previous trace (the invisible baseline)
                                        peak_name = legend_peaks.get(i, f'Peak {i+1} ({peak_component["position"]:.1f} cm⁻¹)') if 'legend_peaks' in locals() else f'Peak {i+1} ({peak_component["position"]:.1f} cm⁻¹)'
                                        pub_fig.add_trace(go.Scatter(
                                            x=x_data,
                                            y=y_peak_from_base,
                                            fill='tonexty',  # Fill from previous trace (baseline)
                                            fillcolor=peak_colors[color_idx],
                                            mode='lines',
                                            line=dict(color=edge_color, width=2.5, dash='dash'),
                                            name=peak_name,
                                            showlegend=True,
                                            hovertemplate=f'<b>{peak_name}:</b> %{{y:.1f}}<br><b>Position:</b> {peak_component["position"]:.1f} cm⁻¹<extra></extra>'
                                        ))

                                # 3. Add ORIGINAL DATA as scatter points (on top)
                                data_name = legend_data if 'legend_data' in locals() else 'Experimental Data'
                                pub_fig.add_trace(go.Scatter(
                                    x=x_data,
                                    y=y_data_original,
                                    mode='markers',
                                    name=data_name,
                                    marker=dict(
                                        size=4,
                                        color='black',
                                        opacity=0.6,  # Slightly more opaque for visibility
                                        symbol='circle'
                                    ),
                                    showlegend=True,
                                    hovertemplate='<b>Data:</b> %{y:.1f}<extra></extra>'
                                ))

                                # 4. Add TOTAL FIT as thick solid line (on top of everything)
                                # Total fit = background + fitted peaks
                                fit_name = legend_fit if 'legend_fit' in locals() else 'Total Fit'
                                y_fit_total = background_y + y_fit if has_background_subtraction else y_fit
                                pub_fig.add_trace(go.Scatter(
                                    x=x_data,
                                    y=y_fit_total,
                                    mode='lines',
                                    name=fit_name,
                                    line=dict(color='rgb(213, 94, 0)', width=3.5),  # Vermillion (colorblind-safe)
                                    showlegend=True,
                                    hovertemplate='<b>Fit:</b> %{y:.1f}<extra></extra>'
                                ))

                                # Update layout for publication quality with custom labels and font sizes
                                # Get base layout without spreading to avoid conflicts
                                layout_config = create_enhanced_plot_layout(
                                    title=pub_title,
                                    height=600,
                                    show_legend=True
                                )

                                # Override with custom font sizes and labels (with LaTeX support)
                                layout_config['title'] = dict(
                                    text=format_latex_for_plotly(pub_title),
                                    font=dict(size=pub_title_fs, family='Arial, sans-serif', color='#000000'),  # Black text
                                    x=0.5,
                                    xanchor='center'
                                )
                                layout_config['xaxis']['title'] = dict(
                                    text=format_latex_for_plotly(pub_xlabel),
                                    font=dict(size=pub_axes_fs, family='Arial, sans-serif', color='#000000')  # Black text
                                )
                                layout_config['yaxis']['title'] = dict(
                                    text=format_latex_for_plotly(pub_ylabel),
                                    font=dict(size=pub_axes_fs, family='Arial, sans-serif', color='#000000')  # Black text
                                )
                                layout_config['xaxis']['tickfont'] = dict(size=pub_tick_fs, family='Arial, sans-serif', color='#000000')  # Black ticks
                                layout_config['yaxis']['tickfont'] = dict(size=pub_tick_fs, family='Arial, sans-serif', color='#000000')  # Black ticks
                                
                                # Ensure grid lines are visible but subtle
                                layout_config['xaxis']['gridcolor'] = '#E0E0E0'
                                layout_config['yaxis']['gridcolor'] = '#E0E0E0'

                                # Override legend position to be outside (right side)
                                layout_config['legend'] = dict(
                                    x=1.02,
                                    y=1,
                                    xanchor='left',
                                    yanchor='top',
                                    bgcolor='rgba(255, 255, 255, 0.95)',  # More opaque background
                                    bordercolor='#000000',  # Black border
                                    borderwidth=1.5,
                                    font=dict(size=pub_legend_fs, family='Arial, sans-serif', color='#000000')  # Black text
                                )
                                layout_config['hovermode'] = 'x unified'

                                pub_fig.update_layout(**layout_config)

                                # Show the publication figure
                                st.plotly_chart(pub_fig, use_container_width=True, key="publication_fit_plot")

                                # Add download buttons for publication figure
                                import plotly.io as pio

                                st.markdown("#### 💾 Download Publication Figure")

                                col_dl1, col_dl2, col_dl3 = st.columns(3)

                                with col_dl1:
                                    # HTML (always works)
                                    html_str = pio.to_html(pub_fig, include_plotlyjs='cdn')
                                    st.download_button(
                                        label="📥 HTML Interactive",
                                        data=html_str,
                                        file_name="publication_fit_deconvolution.html",
                                        mime="text/html",
                                        help="Interactive plot (zoomable, open in browser)",
                                        type="primary"
                                    )

                                with col_dl2:
                                    # Try SVG export
                                    try:
                                        svg_bytes = pio.to_image(pub_fig, format='svg', width=1200, height=800)
                                        st.download_button(
                                            label="📥 SVG Vector",
                                            data=svg_bytes,
                                            file_name="publication_fit_deconvolution.svg",
                                            mime="image/svg+xml",
                                            help="Vector format (infinitely scalable)"
                                        )
                                    except:
                                        st.caption("⚠️ SVG needs kaleido")
                                        st.caption("Use HTML + screenshot")

                                with col_dl3:
                                    # Data export (CSV)
                                    # Prepare data for export
                                    export_data = pd.DataFrame({
                                        'Raman_shift': x_data,
                                        'Experimental_Data': y_data_original,
                                        'Polynomial_Background': background_y if has_background_subtraction else np.zeros_like(x_data),
                                        'Total_Fit': y_fit_total
                                    })

                                    # Add individual peaks
                                    baseline_lorentz_export = baseline_lorentz
                                    for i in range(st.session_state.num_peaks):
                                        if i < len(components):
                                            peak_component = components[i]
                                            peak_y = peak_component['y']
                                            y_peak = base_level + (peak_y - baseline_lorentz_export)
                                            export_data[f'Peak_{i+1}'] = y_peak

                                    csv_pub = export_data.to_csv(index=False)
                                    st.download_button(
                                        label="📥 Data (CSV)",
                                        data=csv_pub,
                                        file_name="publication_fit_data.csv",
                                        mime="text/csv",
                                        help="All curves data (Data, Background, Peaks, Fit)"
                                    )

                            except Exception as e:
                                st.error(f"Error creating publication figure: {str(e)}")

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
                                try:
                                    # Validate data and parameters before proceeding
                                    if 'data' not in st.session_state or st.session_state.data is None or st.session_state.data.empty:
                                        st.error("No mapping data available. Please load a dataset first.")
                                        return
                                    
                                    if 'fit_params' not in st.session_state or st.session_state.fit_params is None:
                                        st.error("No fit parameters available. Please perform a fit on a single spectrum first.")
                                        return
                                    
                                    if 'num_peaks' not in st.session_state or st.session_state.num_peaks <= 0:
                                        st.error("Invalid number of peaks. Please perform a fit on a single spectrum first.")
                                        return
                                    
                                    # Use adjusted parameters if available, otherwise use original fit
                                    map_params = st.session_state.adjusted_params if 'adjusted_params' in st.session_state else st.session_state.fit_params
                                    
                                    # Validate parameters length against number of peaks
                                    expected_params_length = st.session_state.num_peaks * 4 + 1
                                    if len(map_params) != expected_params_length:
                                        st.warning(f"Parameter length mismatch. Expected {expected_params_length} for {st.session_state.num_peaks} peaks, but got {len(map_params)}. Auto-adjusting.")
                                        # Try to adjust num_peaks to match parameters
                                        adjusted_num_peaks = (len(map_params) - 1) // 4
                                        if adjusted_num_peaks > 0:
                                            st.session_state.num_peaks = adjusted_num_peaks
                                            st.info(f"Adjusted to {adjusted_num_peaks} peaks based on parameter length.")
                                        else:
                                            st.error("Cannot determine a valid number of peaks from parameters.")
                                            return
                                    
                                    # Create a progress bar
                                    progress_bar = st.progress(0)
                                    
                                    # Use the stored fitting method if available
                                    use_lmfit = st.session_state.get('fit_method', 'curve_fit') == 'lmfit'
                                    if not LMFIT_AVAILABLE:
                                        use_lmfit = False
                                    
                                    # Always pass background subtraction parameters regardless of whether background subtraction is active
                                    # This ensures consistency between individual spectrum analysis and map analysis
                                    bg_params = st.session_state.get('background_params', None)
                                    
                                    # Get excluded regions if they exist
                                    excluded_regions = st.session_state.get('excluded_regions', None)
                                    
                                    # Ensure the user knows what's happening
                                    fit_method_name = "lmfit" if use_lmfit else "curve_fit"
                                    st.info(f"Analyzing map with {st.session_state.num_peaks} peaks using {fit_method_name}...")
                                    
                                    if bg_params and bg_params.get('method') != 'None':
                                        bg_info = f"Applying {bg_params.get('method')} background subtraction to the entire map"
                                        if excluded_regions:
                                            bg_info += f" with {len(excluded_regions)} excluded region(s)"
                                        st.info(bg_info)
                                    
                                    # Get crop params if active
                                    crop_params = st.session_state.crop_params if st.session_state.get('is_cropped', False) else None
                                    
                                    if crop_params:
                                        st.info(f"✂️ Applying crop: {crop_params[0]:.1f} - {crop_params[1]:.1f} cm⁻¹")

                                    # Get rigid constraints if enabled
                                    use_rigid = st.session_state.get('use_rigid_constraints', False)
                                    rigid_cons = st.session_state.get('peak_constraints', {})
                                    
                                    if use_rigid:
                                        st.info("🔒 Applying rigid parameter constraints to all spectra")

                                    # Analyze the map
                                    results = analyze_peak_map(
                                        st.session_state.data,
                                        map_params,
                                        st.session_state.num_peaks,
                                        progress_bar,
                                        use_lmfit=use_lmfit,
                                        background_params=bg_params,
                                        excluded_regions=excluded_regions,
                                        crop_params=crop_params,
                                        use_rigid_constraints=use_rigid,
                                        rigid_constraints=rigid_cons
                                    )
                                    
                                    # Check if we got valid results
                                    if results and len(results) > 0:
                                        st.session_state.map_results = results
                                        st.success("Map analysis completed successfully! You can view the results in the Map Analysis tab.")
                                    else:
                                        st.error("Map analysis did not produce valid results. Please check your fit parameters.")
                                        
                                except Exception as e:
                                    st.error(f"Error applying fit to map: {str(e)}")
                                    import traceback
                                    st.error(traceback.format_exc())
                
                # Tab 2: Map Analysis
                with tab2:
                    st.subheader("Raman Map Analysis")
                    
                    if st.session_state.map_results is not None:
                        # Create a dropdown to select the parameter to visualize
                        map_params = list(st.session_state.map_results.keys())
                        selected_param = st.selectbox("Select parameter to visualize", map_params)
                        
                        # Get the data for the selected parameter
                        map_data = st.session_state.map_results[selected_param]

                        # ENHANCED CONTROLS
                        st.markdown("#### 🎨 Heatmap Configuration")

                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            min_val = st.number_input("Min value",
                                                   value=float(np.nanmin(map_data.values)),
                                                   key=f"min_{selected_param}")
                        with col2:
                            max_val = st.number_input("Max value",
                                                   value=float(np.nanmax(map_data.values)),
                                                   key=f"max_{selected_param}")

                        with col3:
                            # Semantic color scales based on parameter type
                            colorscale_options = {
                                'Viridis (Sequential)': 'viridis',
                                'Plasma (Sequential)': 'plasma',
                                'Inferno (Hot)': 'inferno',
                                'Turbo (Rainbow)': 'turbo',
                                'RdYlGn (Diverging)': 'RdYlGn',
                                'Spectral (Diverging)': 'Spectral',
                                'Blues (Monochrome)': 'Blues',
                                'Reds (Intensity)': 'Reds',
                                'Jet (Classic)': 'jet'
                            }

                            # Suggest color scale based on parameter name
                            if 'width' in selected_param.lower() or 'fwhm' in selected_param.lower():
                                default_scale = 'Blues (Monochrome)'
                            elif 'intensity' in selected_param.lower() or 'amplitude' in selected_param.lower():
                                default_scale = 'Reds (Intensity)'
                            elif 'position' in selected_param.lower() or 'shift' in selected_param.lower():
                                default_scale = 'RdYlGn (Diverging)'
                            else:
                                default_scale = 'Viridis (Sequential)'

                            colorscale = st.selectbox(
                                "Color Scale",
                                list(colorscale_options.keys()),
                                index=list(colorscale_options.keys()).index(default_scale),
                                key=f"colorscale_{selected_param}"
                            )

                        with col4:
                            interpolation = st.selectbox(
                                "Interpolation",
                                ['None', 'Smooth (Bicubic)', 'Smooth (Gaussian)'],
                                key=f"interp_{selected_param}"
                            )

                        # Publication-ready customization
                        with st.expander("📝 Customize Labels, Titles & Font Sizes", expanded=False):
                            # Labels and titles
                            heatmap_title = st.text_input(
                                "Heatmap Title",
                                value=f"{selected_param} Map",
                                key=f"heatmap_title_{selected_param}",
                                help="Math formatting: Use I_{D}/I_{G} for subscripts, cm^{-1} for superscripts, \\omega for Greek"
                            )

                            col_ht1, col_ht2, col_ht3 = st.columns(3)
                            with col_ht1:
                                heatmap_xlabel = st.text_input(
                                    "X-axis Label",
                                    value="X Position (μm)",
                                    key=f"heatmap_xlabel_{selected_param}",
                                    help="Math formatting: subscripts with _{text}, superscripts with ^{text}"
                                )
                            with col_ht2:
                                heatmap_ylabel = st.text_input(
                                    "Y-axis Label",
                                    value="Y Position (μm)",
                                    key=f"heatmap_ylabel_{selected_param}",
                                    help="Math formatting: subscripts with _{text}, superscripts with ^{text}"
                                )
                            with col_ht3:
                                colorbar_label = st.text_input(
                                    "Colorbar Label",
                                    value=selected_param,
                                    key=f"colorbar_label_{selected_param}",
                                    help="Supports LaTeX"
                                )

                            st.markdown("**Font Sizes:**")
                            col_fs1, col_fs2, col_fs3, col_fs4 = st.columns(4)
                            with col_fs1:
                                title_fontsize = st.number_input(
                                    "Title",
                                    min_value=8,
                                    max_value=48,
                                    value=20,
                                    step=2,
                                    key=f"heatmap_title_fs_{selected_param}"
                                )
                            with col_fs2:
                                axes_fontsize = st.number_input(
                                    "Axes Labels",
                                    min_value=8,
                                    max_value=32,
                                    value=16,
                                    step=2,
                                    key=f"heatmap_axes_fs_{selected_param}"
                                )
                            with col_fs3:
                                tick_fontsize = st.number_input(
                                    "Tick Labels",
                                    min_value=6,
                                    max_value=24,
                                    value=12,
                                    step=2,
                                    key=f"heatmap_tick_fs_{selected_param}"
                                )
                            with col_fs4:
                                colorbar_fontsize = st.number_input(
                                    "Colorbar",
                                    min_value=8,
                                    max_value=24,
                                    value=14,
                                    step=2,
                                    key=f"heatmap_cb_fs_{selected_param}"
                                )

                        # Advanced options
                        with st.expander("⚙️ Advanced Options"):
                            col_a1, col_a2, col_a3 = st.columns(3)
                            with col_a1:
                                show_grid = st.checkbox("Show Grid Overlay", value=True)
                            with col_a2:
                                show_values = st.checkbox("Show Values on Hover", value=True)
                            with col_a3:
                                high_res_export = st.checkbox("High-Res Export Mode", value=False,
                                                             help="Increases resolution for publication-quality figures")

                        # Apply interpolation if selected
                        plot_data = map_data.copy()
                        if interpolation == 'Smooth (Bicubic)':
                            from scipy.ndimage import zoom
                            zoom_factor = 3
                            plot_data = pd.DataFrame(
                                zoom(map_data.values, zoom_factor, order=3),
                                index=np.linspace(0, len(map_data)-1, len(map_data)*zoom_factor),
                                columns=np.linspace(0, len(map_data.columns)-1, len(map_data.columns)*zoom_factor)
                            )
                        elif interpolation == 'Smooth (Gaussian)':
                            from scipy.ndimage import gaussian_filter
                            smoothed = gaussian_filter(map_data.values, sigma=1.0)
                            plot_data = pd.DataFrame(smoothed, index=map_data.index, columns=map_data.columns)

                        # Create the enhanced heatmap
                        fig = px.imshow(
                            plot_data,
                            aspect='equal',
                            color_continuous_scale=colorscale_options[colorscale],
                            range_color=[min_val, max_val],
                            labels={'color': selected_param}
                        )

                        # Update layout with custom labels and font sizes (with LaTeX support)
                        height = 800 if high_res_export else 600
                        fig.update_layout(
                            title={
                                'text': format_latex_for_plotly(heatmap_title),
                                'font': {'size': title_fontsize, 'family': 'Arial, sans-serif'},
                                'x': 0.5,
                                'xanchor': 'center'
                            },
                            xaxis_title=dict(
                                text=format_latex_for_plotly(heatmap_xlabel),
                                font=dict(size=axes_fontsize, family='Arial, sans-serif')
                            ),
                            yaxis_title=dict(
                                text=format_latex_for_plotly(heatmap_ylabel),
                                font=dict(size=axes_fontsize, family='Arial, sans-serif')
                            ),
                            xaxis=dict(
                                tickfont=dict(size=tick_fontsize, family='Arial, sans-serif')
                            ),
                            yaxis=dict(
                                tickfont=dict(size=tick_fontsize, family='Arial, sans-serif')
                            ),
                            coloraxis_colorbar=dict(
                                title=dict(
                                    text=format_latex_for_plotly(colorbar_label),
                                    font=dict(size=colorbar_fontsize, family='Arial, sans-serif')
                                ),
                                len=0.8,
                                yanchor="middle",
                                y=0.5,
                                xanchor="right",
                                x=1.15,
                                thickness=20,
                                tickfont=dict(size=tick_fontsize, family='Arial, sans-serif')
                            ),
                            height=height,
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            font=dict(size=14, family='Arial, sans-serif')
                        )

                        # Add grid overlay
                        if show_grid:
                            fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.3)')
                            fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(128,128,128,0.3)')

                        # Configure hover display
                        if show_values:
                            fig.update_traces(
                                hovertemplate='<b>X:</b> %{x}<br><b>Y:</b> %{y}<br><b>' + selected_param + ':</b> %{z:.2f}<extra></extra>'
                            )
                        else:
                            fig.update_traces(hoverinfo='skip')
                        
                        # Show the map with MathJax enabled for LaTeX rendering
                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"heatmap_{selected_param}_{st.session_state.get('refresh_count', 0)}",
                            config={'displayModeBar': True, 'displaylogo': False}
                        )

                        # Check if the heatmap needs to be refreshed
                        if st.session_state.get('refresh_heatmap', False):
                            st.info("Map has been updated with the new fitted parameters. You might need to reselect the same parameter to see changes if they're subtle.")
                            # Reset the refresh flag
                            st.session_state.refresh_heatmap = False

                            # Increment a refresh counter to force new keys for plotly charts
                            if 'refresh_count' not in st.session_state:
                                st.session_state.refresh_count = 0
                            st.session_state.refresh_count += 1

                        # DOWNLOAD SECTION
                        st.markdown("---")
                        st.markdown("#### 💾 Download Data")
                        col_dl1, col_dl2, col_dl3 = st.columns(3)

                        with col_dl1:
                            # Download current parameter as CSV
                            csv_data = map_data.to_csv(index=True)
                            st.download_button(
                                label=f"📥 Download {selected_param} (CSV)",
                                data=csv_data,
                                file_name=f"raman_map_{selected_param}.csv",
                                mime="text/csv",
                                help="Download current parameter heatmap data"
                            )

                        with col_dl2:
                            # Download ALL parameters as Excel
                            import io
                            buffer = io.BytesIO()
                            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                                for param, data in st.session_state.map_results.items():
                                    data.to_excel(writer, sheet_name=param[:31])  # Excel sheet name limit
                            buffer.seek(0)

                            st.download_button(
                                label="📥 Download ALL Parameters (Excel)",
                                data=buffer,
                                file_name="raman_map_all_parameters.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                help="Download all fitted parameters in separate sheets"
                            )

                        with col_dl3:
                            # Download plot as high-res image
                            import plotly.io as pio
                            try:
                                img_bytes = pio.to_image(fig, format='png', width=1920, height=1440, scale=2)
                                st.download_button(
                                    label="📥 Download Plot (PNG)",
                                    data=img_bytes,
                                    file_name=f"raman_map_{selected_param}.png",
                                    mime="image/png",
                                    help="Download publication-quality figure"
                                )
                            except (ValueError, ImportError, Exception) as e:
                                st.warning(f"⚠️ PNG export error: {str(e)[:80]}...")
                                st.info("💡 Try: `pip install -U kaleido`")
                                # Offer HTML as alternative
                                html_str = pio.to_html(fig, include_plotlyjs='cdn')
                                st.download_button(
                                    label="📥 Download Plot (HTML)",
                                    data=html_str,
                                    file_name=f"raman_map_{selected_param}.html",
                                    mime="text/html",
                                    help="Download interactive HTML (no kaleido needed)"
                                )

                        # INTELLIGENT PARAMETER CALCULATOR
                        st.markdown("---")
                        st.markdown("### 🧮 Advanced Parameter Calculator")
                        st.info("Create custom parameters by combining peak properties with mathematical operations")

                        # Extract available peaks and their parameters
                        available_params = list(st.session_state.map_results.keys())

                        # Parse peak info from parameter names
                        peak_params_dict = {}
                        for param in available_params:
                            # Examples: "peak_1_position", "peak_2_amplitude", etc.
                            parts = param.split('_')
                            if len(parts) >= 3 and parts[0] == 'peak':
                                peak_num = parts[1]
                                param_type = '_'.join(parts[2:])  # Handle multi-word params

                                if peak_num not in peak_params_dict:
                                    peak_params_dict[peak_num] = []
                                peak_params_dict[peak_num].append(param_type)

                        if available_params:
                            st.markdown("#### Build Custom Expression")

                            # Show available peaks and parameters
                            with st.expander("📋 Available Parameters", expanded=True):
                                if peak_params_dict:
                                    for peak, params in sorted(peak_params_dict.items()):
                                        st.write(f"**Peak {peak}:** {', '.join(params)}")
                                else:
                                    st.write("**All Available Parameters:**")
                                    st.write(", ".join(available_params))

                            col_calc1, col_calc2 = st.columns([2, 1])

                            with col_calc1:
                                # Expression builder
                                st.markdown("**Quick Templates:**")
                                template_col1, template_col2, template_col3 = st.columns(3)

                                with template_col1:
                                    if st.button("Ratio P1/P2 (Intensity)"):
                                        st.session_state.calc_expression = "peak_1_amplitude / peak_2_amplitude"
                                with template_col2:
                                    if st.button("Sum All Intensities"):
                                        peaks = sorted(peak_params_dict.keys())
                                        expr = " + ".join([f"peak_{p}_amplitude" for p in peaks])
                                        st.session_state.calc_expression = expr
                                with template_col3:
                                    if st.button("Position Difference P1-P2"):
                                        st.session_state.calc_expression = "peak_1_position - peak_2_position"

                                # Manual expression input
                                expression = st.text_area(
                                    "Custom Expression:",
                                    value=st.session_state.get('calc_expression', "peak_1_amplitude / peak_2_amplitude"),
                                    height=100,
                                    help="Use parameter names like 'peak_1_amplitude', 'peak_2_position', etc. Supports +, -, *, /, (), sqrt(), abs(), log()"
                                )
                                st.session_state.calc_expression = expression

                                # Operation examples
                                st.caption("**Examples:**")
                                st.caption("• `peak_1_amplitude / peak_2_amplitude` - Intensity ratio")
                                st.caption("• `peak_1_position - peak_2_position` - Peak shift")
                                st.caption("• `(peak_1_amplitude + peak_2_amplitude) / 2` - Average intensity")
                                st.caption("• `sqrt(peak_1_amplitude * peak_2_amplitude)` - Geometric mean")
                                st.caption("• `abs(peak_1_fwhm - peak_2_fwhm)` - Width difference")

                            with col_calc2:
                                # Result naming
                                result_name = st.text_input(
                                    "Result Name:",
                                    value="custom_parameter",
                                    help="Name for the calculated parameter"
                                )

                                # Calculate button
                                if st.button("🚀 Calculate", type="primary"):
                                    try:
                                        # Create a safe namespace with numpy functions (np already imported globally)
                                        safe_dict = {
                                            'sqrt': np.sqrt,
                                            'abs': np.abs,
                                            'log': np.log,
                                            'log10': np.log10,
                                            'exp': np.exp,
                                            'sin': np.sin,
                                            'cos': np.cos,
                                            'tan': np.tan,
                                            'pi': np.pi,
                                            'e': np.e
                                        }

                                        # Add all available parameters to namespace
                                        for param in available_params:
                                            safe_dict[param] = st.session_state.map_results[param]

                                        # Evaluate expression
                                        result = eval(expression, {"__builtins__": {}}, safe_dict)

                                        # Convert to DataFrame if needed
                                        if isinstance(result, (int, float, np.ndarray)):
                                            if isinstance(result, (int, float)):
                                                # Scalar - broadcast to map size
                                                template = st.session_state.map_results[available_params[0]]
                                                result = pd.DataFrame(np.full_like(template.values, result),
                                                                     index=template.index,
                                                                     columns=template.columns)
                                            else:
                                                # Array - use same structure as first parameter
                                                template = st.session_state.map_results[available_params[0]]
                                                result = pd.DataFrame(result,
                                                                     index=template.index,
                                                                     columns=template.columns)

                                        # Store result
                                        st.session_state.map_results[result_name] = result

                                        # Show preview first (before rerun)
                                        st.success(f"✅ Calculated '{result_name}' successfully!")
                                        st.markdown("**Preview (first 5x5):**")
                                        st.dataframe(result.iloc[:5, :5])
                                        st.info(f"💡 '{result_name}' is now available in the heatmap dropdown above. The page will refresh automatically.")

                                        # Force a rerun to update the dropdown
                                        st.rerun()

                                    except Exception as e:
                                        st.error(f"❌ Calculation error: {str(e)}")
                                        st.info("Check your expression syntax and parameter names")
                        else:
                            st.warning("⚠️ No fitted parameters available yet. Complete the peak fitting step first to use the calculator.")

                        # Add spectrum viewer by coordinates
                        st.subheader("View Spectrum at Coordinates")

                        # Create columns for coordinate inputs
                        coord_col1, coord_col2, coord_col3 = st.columns([2, 2, 1])

                        with coord_col1:
                            # Get valid X coordinates from the data
                            if 'data' in st.session_state and st.session_state.data is not None and 'x' in st.session_state.data.columns:
                                valid_x = sorted(list(st.session_state.data['x'].unique()))
                                if valid_x:
                                    x_coord = st.selectbox("X Coordinate", valid_x, index=len(valid_x)//2, key="viewer_x")
                                else:
                                    x_coord = st.number_input("X Coordinate", value=0, step=1, key="viewer_x")
                            else:
                                x_coord = st.number_input("X Coordinate", value=0, step=1, key="viewer_x")

                        with coord_col2:
                            # Get valid Y coordinates from the data
                            if 'data' in st.session_state and st.session_state.data is not None and 'y' in st.session_state.data.columns:
                                valid_y = sorted(list(st.session_state.data['y'].unique()))
                                if valid_y:
                                    y_coord = st.selectbox("Y Coordinate", valid_y, index=len(valid_y)//2, key="viewer_y")
                                else:
                                    y_coord = st.number_input("Y Coordinate", value=0, step=1, key="viewer_y")
                            else:
                                y_coord = st.number_input("Y Coordinate", value=0, step=1, key="viewer_y")

                        with coord_col3:
                            # Button to view the spectrum
                            view_spectrum = st.button("View Spectrum", key="view_spectrum_btn")

                        # Container for spectrum display
                        spectrum_container = st.container()

                        with spectrum_container:
                            # Check if coordinates changed and clear stale state
                            if st.session_state.get('last_viewed_coords') != (x_coord, y_coord):
                                # Clear stale state to ensure we load fresh data for the new point
                                keys_to_clear = ['point_fit_params', 'point_fit_result', 'point_background_params', 'point_excluded_regions']
                                for key in keys_to_clear:
                                    if key in st.session_state:
                                        del st.session_state[key]
                            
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

                                                            # Skip if any values are NaN or zero (failed fit)
                                                            if (np.isnan(pos_value) or np.isnan(amp_value) or np.isnan(fwhm_value) or
                                                                pos_value == 0 or amp_value == 0 or fwhm_value == 0):
                                                                has_valid_params = False
                                                                continue
                                                                
                                                            # Ensure width is at least 0.1
                                                            width_value = max(0.1, fwhm_value / 2)  # Convert FWHM to width parameter with minimum validation
                                                            
                                                            peak_info[i] = {
                                                                'position': pos_value,
                                                                'amplitude': amp_value,
                                                                'width': width_value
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
                                                                    # Add reasonable default values for missing peaks
                                                                    # Instead of 0 for position, use a value in the middle of the Raman shift range
                                                                    if 'processed_point_data' in st.session_state:
                                                                        raman_data = st.session_state.processed_point_data
                                                                    else:
                                                                        raman_data = original_point_data
                                                                    
                                                                    shift_min = np.min(raman_data['Raman_shift'].values)
                                                                    shift_max = np.max(raman_data['Raman_shift'].values)
                                                                    intensity_max = np.max(raman_data['Intensity'].values)
                                                                    
                                                                    # Use the mean position for the i-th peak
                                                                    default_position = shift_min + (i+1) * (shift_max - shift_min) / (num_peaks + 1)
                                                                    
                                                                    point_fit_params.extend([
                                                                        intensity_max * 0.5,  # Default amplitude at 50% of max
                                                                        default_position,     # Position spread across the spectrum 
                                                                        5.0,                  # Reasonable default width
                                                                        0                     # No individual baseline
                                                                    ])
                                                            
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
                                                        # Ensure the position value is within valid range
                                                        position_value = float(st.session_state.point_fit_params[base_idx + 1])
                                                        if position_value < shift_min:
                                                            position_value = float(shift_min)
                                                        elif position_value > shift_max:
                                                            position_value = float(shift_max)
                                                        
                                                        pos = st.number_input(
                                                            f"Position {i+1}",
                                                            min_value=float(shift_min),
                                                            max_value=float(shift_max),
                                                            value=position_value,
                                                            key=f"point_pos_{i}"
                                                        )
                                                        # Ensure width value is within valid range
                                                        width_value = float(st.session_state.point_fit_params[base_idx + 2])
                                                        if width_value < 0.1:
                                                            width_value = 0.1  # Ensure minimum valid width
                                                        
                                                        width = st.number_input(
                                                            f"Width {i+1}",
                                                            min_value=0.1,
                                                            max_value=100.0,
                                                            value=width_value,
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
                                                                popt, fit_info = robust_multi_peak_fit_lmfit(
                                                                    raman_shift,
                                                                    intensity,
                                                                    edited_fit_params,
                                                                    st.session_state.num_peaks,
                                                                    max_iterations=5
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

                        # Handle both NaN values and zeros (from failed fits)
                        # First, replace zeros with NaN so they're treated uniformly
                        z_zero_mask = (z == 0)
                        z[z_zero_mask] = np.nan

                        # Now handle all NaN values (original NaNs + zeros)
                        nan_mask = np.isnan(z)

                        if np.any(nan_mask):
                            # Count invalid values
                            invalid_percentage = np.sum(nan_mask) / z.size * 100
                            st.warning(f"Dataset contains {invalid_percentage:.1f}% invalid values (NaN or zero from failed fits) that will be interpolated for visualization.")

                            # Check if we have enough valid data
                            valid_data = z[~nan_mask]
                            if len(valid_data) == 0:
                                st.error("All values are invalid (NaN or zero). Cannot create 3D plot.")
                                st.info("Please check your fitting results. All fits may have failed.")
                                z = None  # Signal to skip plot creation
                            elif len(valid_data) < 3:
                                st.warning("Very few valid data points. 3D visualization may not be meaningful.")
                                # Fill with mean
                                z_mean = np.nanmean(z)
                                z[nan_mask] = z_mean
                            elif np.std(valid_data) < 1e-10:
                                # All values are essentially the same
                                st.warning(f"All valid values are essentially the same ({np.mean(valid_data):.6f}). This may indicate fitting issues.")
                                # Still show the plot but warn the user
                                z_mean = np.nanmean(z)
                                z[nan_mask] = z_mean
                            else:
                                # Good data - interpolate NaNs
                                z_mean = np.nanmean(z)
                                z[nan_mask] = z_mean

                        # Only continue with plot if we have valid data
                        if z is not None:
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
                            
                            # Colorscale will be selected later in the publication controls
                            # (placeholder - will be overwritten)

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

                                # PUBLICATION-QUALITY 3D VISUALIZATION CONTROLS (MOVED HERE)
                                st.markdown("#### 🎬 3D Visualization Controls")

                                col_3d1, col_3d2 = st.columns(2)

                                with col_3d1:
                                    # Camera presets
                                    camera_preset = st.selectbox(
                                        "Camera View",
                                        ["Publication (45°)", "Top View", "Side View", "Front View", "Isometric", "Custom"],
                                        key=f"camera_preset_{surface_param}"
                                    )

                                    # Define preset values optimized for publication
                                    camera_presets = {
                                        "Publication (45°)": {'x': 1.5, 'y': 1.5, 'z': 1.2},
                                        "Top View": {'x': 0.0, 'y': 0.0, 'z': 2.5},
                                        "Side View": {'x': 2.5, 'y': 0.0, 'z': 0.5},
                                        "Front View": {'x': 0.0, 'y': 2.5, 'z': 0.5},
                                        "Isometric": {'x': 1.7, 'y': 1.7, 'z': 1.7},
                                        "Custom": {'x': 1.25, 'y': 1.25, 'z': 0.5}
                                    }

                                with col_3d2:
                                    # Colorscale optimized for publication
                                    publication_colorscales = {
                                        'Viridis (Recommended)': 'viridis',
                                        'Plasma': 'plasma',
                                        'Inferno': 'inferno',
                                        'Turbo': 'turbo',
                                        'Blues': 'Blues',
                                        'Greys': 'Greys'
                                    }

                                    selected_colorscale_name = st.selectbox(
                                        "Color Scale",
                                        list(publication_colorscales.keys()),
                                        key=f"pub_colorscale_{surface_param}"
                                    )
                                    surface_colorscale = publication_colorscales[selected_colorscale_name]

                                # Custom camera controls (only if Custom is selected)
                                if camera_preset == "Custom":
                                    st.write("**Custom Camera Position:**")
                                    col_cam1, col_cam2, col_cam3 = st.columns(3)
                                    with col_cam1:
                                        eye_x = st.slider("Camera X", -2.5, 2.5, 1.25, 0.05, key=f"eye_x_{surface_param}")
                                    with col_cam2:
                                        eye_y = st.slider("Camera Y", -2.5, 2.5, 1.25, 0.05, key=f"eye_y_{surface_param}")
                                    with col_cam3:
                                        eye_z = st.slider("Camera Z", -2.5, 2.5, 0.5, 0.05, key=f"eye_z_{surface_param}")
                                else:
                                    eye_x = camera_presets[camera_preset]['x']
                                    eye_y = camera_presets[camera_preset]['y']
                                    eye_z = camera_presets[camera_preset]['z']

                                # Advanced 3D options (simplified for publication)
                                with st.expander("⚙️ Advanced Options"):
                                    col_adv1, col_adv2 = st.columns(2)
                                    with col_adv1:
                                        show_contours_3d = st.checkbox("Show Contour Lines", value=False, help="Project contour lines on the base plane")
                                    with col_adv2:
                                        surface_opacity = st.slider("Surface Opacity", 0.7, 1.0, 1.0, 0.05, help="Transparency of the 3D surface")

                                # Publication-ready: Custom labels, titles and font sizes
                                with st.expander("📝 Customize Labels, Titles & Font Sizes", expanded=False):
                                    plot_title_3d = st.text_input(
                                        "Plot Title",
                                        value=f"{surface_param}",
                                        key=f"plot_title_3d_{surface_param}",
                                        help="Supports LaTeX: use $...$ for math (e.g., $I_D/I_G$)"
                                    )

                                    col_label1, col_label2, col_label3 = st.columns(3)
                                    with col_label1:
                                        xlabel_3d = st.text_input(
                                            "X-axis Label",
                                            value="X Position (μm)",
                                            key=f"xlabel_3d_{surface_param}",
                                            help="Supports LaTeX"
                                        )
                                    with col_label2:
                                        ylabel_3d = st.text_input(
                                            "Y-axis Label",
                                            value="Y Position (μm)",
                                            key=f"ylabel_3d_{surface_param}",
                                            help="Supports LaTeX"
                                        )
                                    with col_label3:
                                        zlabel_3d = st.text_input(
                                            "Z-axis Label",
                                            value=surface_param,
                                            key=f"zlabel_3d_{surface_param}",
                                            help="Supports LaTeX"
                                        )

                                    st.markdown("**Font Sizes:**")
                                    col_3dfs1, col_3dfs2, col_3dfs3 = st.columns(3)
                                    with col_3dfs1:
                                        title_3d_fs = st.number_input(
                                            "Title",
                                            min_value=8,
                                            max_value=48,
                                            value=22,
                                            step=2,
                                            key=f"title_3d_fs_{surface_param}"
                                        )
                                    with col_3dfs2:
                                        axes_3d_fs = st.number_input(
                                            "Axes Labels",
                                            min_value=8,
                                            max_value=32,
                                            value=16,
                                            step=2,
                                            key=f"axes_3d_fs_{surface_param}"
                                        )
                                    with col_3dfs3:
                                        tick_3d_fs = st.number_input(
                                            "Tick Labels",
                                            min_value=6,
                                            max_value=24,
                                            value=12,
                                            step=2,
                                            key=f"tick_3d_fs_{surface_param}"
                                        )

                                # NOW CREATE THE PLOT WITH THE DEFINED COLORSCALE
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
                                        # NOTE: contours will be set later based on user checkbox
                                        fig = go.Figure(data=[go.Surface(
                                            z=z_interp,
                                            x=x_new,
                                            y=y_new,
                                            colorscale=surface_colorscale,
                                            cmin=surface_cmin,
                                            cmax=surface_cmax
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
                                    # NOTE: contours will be set later based on user checkbox
                                    fig = go.Figure(data=[go.Surface(
                                        z=z,
                                        x=x,
                                        y=y,
                                        colorscale=surface_colorscale,
                                        cmin=surface_cmin,
                                        cmax=surface_cmax
                                    )])

                                # NO LIGHTING - flat rendering for publication (as requested)
                                lighting = dict(
                                    ambient=1.0,
                                    diffuse=0.0,
                                    specular=0.0,
                                    roughness=1.0,
                                    fresnel=0.0
                                )

                                # Update surface properties with fixed contour handling
                                if show_contours_3d:
                                    fig.update_traces(
                                        colorscale=surface_colorscale,
                                        lighting=lighting,
                                        opacity=surface_opacity,
                                        contours=dict(
                                            z=dict(
                                                show=True,
                                                usecolormap=True,
                                                highlightcolor="rgba(50, 50, 50, 0.6)",
                                                project=dict(z=True),
                                                width=1.5
                                            )
                                        )
                                    )
                                else:
                                    fig.update_traces(
                                        colorscale=surface_colorscale,
                                        lighting=lighting,
                                        opacity=surface_opacity,
                                        contours=dict(z=dict(show=False))
                                    )

                                # Publication-quality layout styling with custom labels and font sizes (with LaTeX support)
                                fig.update_layout(
                                    title={
                                        'text': format_latex_for_plotly(plot_title_3d),
                                        'font': {'size': title_3d_fs, 'family': 'Arial, sans-serif', 'color': 'black'},
                                        'x': 0.5,
                                        'xanchor': 'center',
                                        'y': 0.98,
                                        'yanchor': 'top'
                                    },
                                    scene=dict(
                                        xaxis=dict(
                                            range=[x_axis_min, x_axis_max],
                                            title=dict(
                                                text=format_latex_for_plotly(xlabel_3d),
                                                font=dict(size=axes_3d_fs, family='Arial, sans-serif', color='black')
                                            ),
                                            backgroundcolor="rgb(250, 250, 250)",
                                            gridcolor="rgb(220, 220, 220)",
                                            showbackground=True,
                                            zerolinecolor="rgb(200, 200, 200)",
                                            tickfont=dict(size=tick_3d_fs, family='Arial, sans-serif', color='black')
                                        ),
                                        yaxis=dict(
                                            range=[y_axis_min, y_axis_max],
                                            title=dict(
                                                text=format_latex_for_plotly(ylabel_3d),
                                                font=dict(size=axes_3d_fs, family='Arial, sans-serif', color='black')
                                            ),
                                            backgroundcolor="rgb(250, 250, 250)",
                                            gridcolor="rgb(220, 220, 220)",
                                            showbackground=True,
                                            zerolinecolor="rgb(200, 200, 200)",
                                            tickfont=dict(size=tick_3d_fs, family='Arial, sans-serif', color='black')
                                        ),
                                        zaxis=dict(
                                            range=[z_axis_min, z_axis_max],
                                            title=dict(
                                                text=format_latex_for_plotly(zlabel_3d),
                                                font=dict(size=axes_3d_fs, family='Arial, sans-serif', color='black')
                                            ),
                                            backgroundcolor="rgb(250, 250, 250)",
                                            gridcolor="rgb(220, 220, 220)",
                                            showbackground=True,
                                            zerolinecolor="rgb(200, 200, 200)",
                                            tickfont=dict(size=tick_3d_fs, family='Arial, sans-serif', color='black')
                                        ),
                                        aspectmode='manual',
                                        aspectratio=dict(x=1, y=1, z=0.7),
                                        camera=dict(
                                            eye=dict(x=eye_x, y=eye_y, z=eye_z),
                                            center=dict(x=0, y=0, z=0),
                                            up=dict(x=0, y=0, z=1)
                                        )
                                    ),
                                    height=800,
                                    paper_bgcolor='white',
                                    plot_bgcolor='white',
                                    font=dict(size=14, family='Arial, sans-serif', color='black'),
                                    margin=dict(l=0, r=0, t=50, b=0)
                                )
    
                                # Show 3D plot
                                st.plotly_chart(fig, use_container_width=True)

                                # Download 3D plot
                                st.markdown("##### 💾 Download 3D Visualization")
                                col_3ddl1, col_3ddl2, col_3ddl3 = st.columns(3)

                                with col_3ddl1:
                                    # HTML download (always works)
                                    import plotly.io as pio
                                    html_3d = pio.to_html(fig, include_plotlyjs='cdn', config={'displayModeBar': True, 'displaylogo': False})
                                    st.download_button(
                                        label="📥 HTML Interactive",
                                        data=html_3d,
                                        file_name=f"3D_surface_{surface_param}.html",
                                        mime="text/html",
                                        help="Interactive 3D plot - open in browser for full rotation and zoom",
                                        type="primary"
                                    )

                                with col_3ddl2:
                                    # Try SVG export (vector graphics for publication)
                                    try:
                                        svg_3d = pio.to_image(fig, format='svg', width=1600, height=1200)
                                        st.download_button(
                                            label="📥 SVG Vector",
                                            data=svg_3d,
                                            file_name=f"3D_surface_{surface_param}.svg",
                                            mime="image/svg+xml",
                                            help="Scalable vector graphics - best for publications"
                                        )
                                    except Exception as e:
                                        st.info("💡 SVG export requires kaleido: `pip install -U kaleido`")

                                with col_3ddl3:
                                    # Try PNG export
                                    try:
                                        img_3d = pio.to_image(fig, format='png', width=1600, height=1200, scale=2)
                                        st.download_button(
                                            label="📥 PNG Image",
                                            data=img_3d,
                                            file_name=f"3D_surface_{surface_param}.png",
                                            mime="image/png",
                                            help="Static high-resolution image (3200x2400px)"
                                        )
                                    except Exception as e:
                                        st.info("💡 PNG export requires kaleido: `pip install -U kaleido`")
                            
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
