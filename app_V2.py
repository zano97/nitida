import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import tempfile
from typing import Tuple, Dict, Any, Optional
import json
import os
from streamlit_plotly_events import plotly_events

# Set page configuration for wide layout
st.set_page_config(page_title="Raman Spectra Analysis", layout="wide")

# Utility functions
def lorentzian(x: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Lorentzian function for peak fitting."""
    return a / (1 + ((x - b) / c) ** 2) + d

def remove_cosmic_rays(raman_shift: np.ndarray, intensity: np.ndarray, threshold: float = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Remove cosmic rays from Raman spectrum."""
    median = np.median(intensity)
    diff = np.abs(intensity - median)
    mad = np.median(diff) if np.median(diff) != 0 else 1.0
    modified_z_score = 0.6745 * diff / mad
    mask = modified_z_score < threshold
    return raman_shift[mask], intensity[mask]

def show_fit_plot(point_data: pd.DataFrame, params: Dict, title: str):
    """Show fitting results for a specific point."""
    raman_shift = point_data['Raman_shift'].values
    intensity = point_data['Intensity'].values
    
    # Remove cosmic rays
    raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
    
    # Fit peak
    mask = (raman_shift >= params['start']) & (raman_shift <= params['end'])
    raman_shift_peak = raman_shift[mask]
    intensity_peak = intensity[mask]
    
    peak_guess = [max(intensity_peak), params['position'], 1.0, min(intensity_peak)]
    popt, _ = curve_fit(lorentzian, raman_shift_peak, intensity_peak, p0=peak_guess)
    
    # Create fine mesh for smooth curve
    x_fine = np.linspace(params['start'], params['end'], 200)
    y_fit = lorentzian(x_fine, *popt)
    
    # Plot results
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raman_shift, y=intensity, mode='markers', name='Data'))
    fig.add_trace(go.Scatter(x=x_fine, y=y_fit, mode='lines', name='Fit'))
    
    fig.update_layout(
        title=title,
        xaxis_title='Raman Shift (cm^-1)',
        yaxis_title='Intensity',
        height=300
    )
    
    return fig, popt

@st.cache_data
def process_standard_format(file_path: str) -> pd.DataFrame:
    """Process standard format data."""
    data = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.strip():
                try:
                    values = line.strip().split('\t')
                    if len(values) == 4:
                        data.append([float(val) for val in values])
                except ValueError:
                    continue
    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])

@st.cache_data
def process_leuven_format(file_path: str) -> pd.DataFrame:
    """Process Leuven format data."""
    data = []
    current_position = None
    
    with open(file_path, 'r') as file:
        for line in file:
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
        st.plotly_chart(fig, use_container_width=True)
        return True
    return False

# Modified analysis functions to handle caching and progress properly
@st.cache_data
def analyze_ratio_cached(data: pd.DataFrame, d_params: Dict, g_params: Dict) -> Dict:
    """Cached version of ratio analysis without progress updates."""
    results_list = []
    
    for (x, y), group in data.groupby(['x', 'y']):
        try:
            raman_shift = group['Raman_shift'].values
            intensity = group['Intensity'].values
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            # D peak fitting
            mask_d = (raman_shift >= d_params['start']) & (raman_shift <= d_params['end'])
            raman_shift_d = raman_shift[mask_d]
            intensity_d = intensity[mask_d]
            d_guess = [max(intensity_d), d_params['position'], 1.0, min(intensity_d)]
            popt_d, _ = curve_fit(lorentzian, raman_shift_d, intensity_d, p0=d_guess)
            
            # G peak fitting
            mask_g = (raman_shift >= g_params['start']) & (raman_shift <= g_params['end'])
            raman_shift_g = raman_shift[mask_g]
            intensity_g = intensity[mask_g]
            g_guess = [max(intensity_g), g_params['position'], 1.0, min(intensity_g)]
            popt_g, _ = curve_fit(lorentzian, raman_shift_g, intensity_g, p0=g_guess)
            
            ratio = popt_d[0] / popt_g[0]
            results_list.append({'ratio': ratio, 'x': x, 'y': y})
        except:
            results_list.append({'ratio': np.nan, 'x': x, 'y': y})
    
    results_df = pd.DataFrame(results_list)
    pivot_data = results_df.pivot(index='y', columns='x', values='ratio')
    return {'data': pivot_data}

def analyze_ratio(data: pd.DataFrame, d_params: Dict, g_params: Dict) -> Dict:
    """Wrapper function that shows progress bar and uses cached results."""
    progress_text = "Calculating D/G ratio..."
    progress_bar = st.progress(0, text=progress_text)
    
    try:
        # Get cached results
        results = analyze_ratio_cached(data, d_params, g_params)
        progress_bar.progress(1.0, text="Calculation complete!")
        return results
    finally:
        progress_bar.empty()

@st.cache_data
def analyze_shift_cached(data: pd.DataFrame, peak_params: Dict, pristine_position: float) -> Dict:
    """Cached version of shift analysis."""
    results_list = []
    for (x, y), group in data.groupby(['x', 'y']):
        try:
            raman_shift = group['Raman_shift'].values
            intensity = group['Intensity'].values
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            mask = (raman_shift >= peak_params['start']) & (raman_shift <= peak_params['end'])
            raman_shift_peak = raman_shift[mask]
            intensity_peak = intensity[mask]
            peak_guess = [max(intensity_peak), peak_params['position'], 1.0, min(intensity_peak)]
            popt, _ = curve_fit(lorentzian, raman_shift_peak, intensity_peak, p0=peak_guess)
            shift = popt[1] - pristine_position
            results_list.append({'shift': shift, 'x': x, 'y': y})
        except:
            results_list.append({'shift': np.nan, 'x': x, 'y': y})
    
    results_df = pd.DataFrame(results_list)
    pivot_data = results_df.pivot(index='y', columns='x', values='shift')
    return {'data': pivot_data}

def analyze_shift(data: pd.DataFrame, peak_params: Dict, pristine_position: float) -> Dict:
    """Wrapper function that shows progress bar."""
    progress_text = "Calculating peak shift..."
    progress_bar = st.progress(0, text=progress_text)
    
    try:
        results = analyze_shift_cached(data, peak_params, pristine_position)
        progress_bar.progress(1.0, text="Calculation complete!")
        return results
    finally:
        progress_bar.empty()

@st.cache_data
def analyze_parameters_cached(data: pd.DataFrame, peak_params: Dict) -> Dict:
    """Cached version of parameters analysis."""
    results_list = []
    total = len(data.groupby(['x', 'y']))
    for i, ((x, y), group) in enumerate(data.groupby(['x', 'y'])):
        try:
            raman_shift = group['Raman_shift'].values
            intensity = group['Intensity'].values
            raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
            
            mask = (raman_shift >= peak_params['start']) & (raman_shift <= peak_params['end'])
            raman_shift_peak = raman_shift[mask]
            intensity_peak = intensity[mask]
            peak_guess = [max(intensity_peak), peak_params['position'], 1.0, min(intensity_peak)]
            popt, _ = curve_fit(lorentzian, raman_shift_peak, intensity_peak, p0=peak_guess)
            
            fwhm = 2 * abs(popt[2])
            peak_pos = popt[1]
            intensity = popt[0]
            results_list.append({
                'fwhm': fwhm,
                'peak_pos': peak_pos,
                'intensity': intensity,
                'x': x,
                'y': y
            })
        except:
            results_list.append({
                'fwhm': np.nan,
                'peak_pos': np.nan,
                'intensity': np.nan,
                'x': x,
                'y': y
            })
    
    results_df = pd.DataFrame(results_list)
    return {
        'fwhm': results_df.pivot(index='y', columns='x', values='fwhm'),
        'peak_pos': results_df.pivot(index='y', columns='x', values='peak_pos'),
        'intensity': results_df.pivot(index='y', columns='x', values='intensity')
    }

def analyze_parameters(data: pd.DataFrame, peak_params: Dict) -> Dict:
    """Wrapper function that shows progress bar."""
    progress_text = "Calculating peak parameters..."
    progress_bar = st.progress(0, text=progress_text)
    
    try:
        results = analyze_parameters_cached(data, peak_params)
        progress_bar.progress(1.0, text="Calculation complete!")
        return results
    finally:
        progress_bar.empty()

def main():
    st.title("Raman Spectra Analysis")

    # Initialize session state
    if 'data' not in st.session_state:
        st.session_state.data = None
        st.session_state.file_loaded = False
        
    # File selection interface
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        file_path = st.text_input("Enter the full path to your Raman spectra file:")
    with col2:
        data_format = st.selectbox("Select data format", ["Standard", "Leuven"])
    with col3:
        process_button = st.button("Load and Process File")

    if process_button:
        if not file_path:
            st.error("Please enter a file path.")
            return
            
        if not os.path.isfile(file_path):
            st.error(f"File not found: {file_path}")
            return

        try:
            with st.spinner("Loading and processing file..."):
                if data_format == "Leuven":
                    data = process_leuven_format(file_path)
                else:
                    data = process_standard_format(file_path)
                st.session_state.data = data
                st.session_state.file_loaded = True
                st.success("File loaded successfully!")
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            st.exception(e)
            return

    if st.session_state.file_loaded and st.session_state.data is not None:
        data = st.session_state.data
        
        # Show initial spectrum
        show_initial_spectrum(data)
        
        # Create analysis tabs
        tab1, tab2, tab3 = st.tabs(["D/G Ratio", "Peak Shift", "Peak Parameters"])
        
        # D/G Ratio Analysis Tab
        with tab1:
            st.subheader("D/G Ratio Analysis")
            
            # Create main containers for the section
            params_container = st.container()
            viz_container = st.container()
            
            # Parameters section
            with params_container:
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    d_start = st.number_input("D Start", value=1300.0, key="d_start")
                    d_end = st.number_input("D End", value=1400.0, key="d_end")
                    d_pos = st.number_input("D Position", value=1350.0, key="d_pos")
                    g_start = st.number_input("G Start", value=1500.0, key="g_start")
                    g_end = st.number_input("G End", value=1600.0, key="g_end")
                    g_pos = st.number_input("G Position", value=1580.0, key="g_pos")
                    
                    d_params = {'start': d_start, 'end': d_end, 'position': d_pos}
                    g_params = {'start': g_start, 'end': g_end, 'position': g_pos}
                    
                    colorbar_min = st.number_input("Colorbar Min", value=0.0, key="ratio_cmin")
                    colorbar_max = st.number_input("Colorbar Max", value=3.0, key="ratio_cmax")
                    
                    # Initialize session state for ratio analysis
                    if 'ratio_results' not in st.session_state:
                        st.session_state.ratio_results = None
                    if 'ratio_params' not in st.session_state:
                        st.session_state.ratio_params = None

                    if st.button("Calculate Ratio"):
                        with st.spinner("Calculating D/G ratio..."):
                            results = analyze_ratio(data, d_params, g_params)
                            st.session_state.ratio_results = results['data']
                            st.session_state.ratio_params = {'d': d_params, 'g': g_params}
            
            # Visualization section
            with viz_container:
                # Split into two columns for heatmap and fitting
                map_col, fit_col = st.columns([1, 1])
                
                # Heatmap column
                with map_col:
                    if st.session_state.ratio_results is not None:
                        fig = px.imshow(
                            st.session_state.ratio_results,
                            aspect='equal',
                            color_continuous_scale='viridis',
                            range_color=[colorbar_min, colorbar_max]
                        )
                        fig.update_layout(
                            title="D/G Ratio Map",
                            xaxis_title="X Position",
                            yaxis_title="Y Position",
                            coloraxis_colorbar=dict(
                                title="D/G Ratio",
                                len=0.8,
                                yanchor="middle",
                                y=0.5,
                                xanchor="right",
                                x=1.1
                            ),
                            height=500
                        )
                        st.plotly_chart(fig, use_container_width=True)
                
                # Fitting column
                with fit_col:
                    if st.session_state.ratio_results is not None:
                        st.subheader("Peak Fitting")
                        coord_col1, coord_col2, coord_col3 = st.columns([1, 1, 1])
                        with coord_col1:
                            x_coord = st.number_input("X Coordinate", min_value=int(min(data['x'])), 
                                                    max_value=int(max(data['x'])), step=1, key="dg_x_coord")
                        with coord_col2:
                            y_coord = st.number_input("Y Coordinate", min_value=int(min(data['y'])), 
                                                    max_value=int(max(data['y'])), step=1, key="dg_y_coord")
                        with coord_col3:
                            show_fit = st.button("Show Fit", key="dg_show_fit")
                        
                        if show_fit and st.session_state.ratio_params is not None:
                            point_data = data[(data['x'] == x_coord) & (data['y'] == y_coord)]
                            if not point_data.empty:
                                fig_d, popt_d = show_fit_plot(point_data, d_params, "D Peak Fit")
                                st.plotly_chart(fig_d, use_container_width=True)
                                
                                fig_g, popt_g = show_fit_plot(point_data, g_params, "G Peak Fit")
                                st.plotly_chart(fig_g, use_container_width=True)
                                
                                ratio = popt_d[0] / popt_g[0]
                                st.info(f"D/G Ratio at this point: {ratio:.3f}")
                            else:
                                st.warning("No data found at selected coordinates")
        
        # Peak Shift Analysis Tab
        with tab2:
            st.subheader("Peak Shift Analysis")
            col1, col2 = st.columns([1, 2])
            
            with col1:
                peak_start = st.number_input("Peak Start", value=1500.0, key="shift_start")
                peak_end = st.number_input("Peak End", value=1600.0, key="shift_end")
                peak_pos = st.number_input("Peak Position", value=1580.0, key="shift_pos")
                pristine_pos = st.number_input("Pristine Position", value=1580.0, key="pristine_pos")
                
                peak_params = {'start': peak_start, 'end': peak_end, 'position': peak_pos}
                
                colorbar_min = st.number_input("Colorbar Min", value=-10.0, key="shift_cmin")
                colorbar_max = st.number_input("Colorbar Max", value=10.0, key="shift_cmax")
                
                if st.button("Calculate Shift"):
                    with st.spinner("Calculating peak shift..."):
                        results = analyze_shift(data, peak_params, pristine_pos)
                        plot_data = results['data']
                        
                        with col2:
                            fig = px.imshow(
                                plot_data,
                                aspect='equal',
                                color_continuous_scale='viridis',
                                range_color=[colorbar_min, colorbar_max]
                            )
                            fig.update_layout(
                                title="Peak Shift Map",
                                xaxis_title="X Position",
                                yaxis_title="Y Position",
                                coloraxis_colorbar=dict(
                                    title="Shift (cm⁻¹)",
                                    len=0.8,
                                    yanchor="middle",
                                    y=0.5,
                                    xanchor="right",
                                    x=1.1
                                ),
                                width=800,
                                height=600
                            )
                            
                            # Display the heatmap
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Add coordinate selection
                            coord_col1, coord_col2, coord_col3 = st.columns([1, 1, 1])
                            with coord_col1:
                                x_coord = st.number_input("X Coordinate", min_value=int(min(data['x'])), 
                                                        max_value=int(max(data['x'])), step=1, key="shift_x_coord")
                            with coord_col2:
                                y_coord = st.number_input("Y Coordinate", min_value=int(min(data['y'])), 
                                                        max_value=int(max(data['y'])), step=1, key="shift_y_coord")
                            with coord_col3:
                                show_fit = st.button("Show Fit", key="shift_show_fit")
                            
                            # Handle fit display
                            if show_fit:
                                point_data = data[(data['x'] == x_coord) & (data['y'] == y_coord)]
                                
                                if not point_data.empty:
                                    st.subheader(f"Fit at (x={x_coord}, y={y_coord})")
                                    fig_fit, popt = show_fit_plot(point_data, peak_params, "Peak Fit")
                                    st.plotly_chart(fig_fit, use_container_width=True)
                                    
                                    shift = popt[1] - pristine_pos
                                    st.info(f"Peak shift at this point: {shift:.3f} cm⁻¹")
                                else:
                                    st.warning("No data found at selected coordinates")
                                    
        # Peak Parameters Analysis Tab
        with tab3:
            st.subheader("Peak Parameters Analysis")
            
            # Create three columns: parameters, fitting controls, and heatmaps
            param_col, fit_col, map_col = st.columns([1, 1, 2])
            
            # Parameters column
            with param_col:
                param_start = st.number_input("Peak Start", value=1500.0, key="param_start")
                param_end = st.number_input("Peak End", value=1600.0, key="param_end")
                param_pos = st.number_input("Peak Position", value=1580.0, key="param_pos")
                
                peak_params = {'start': param_start, 'end': param_end, 'position': param_pos}
                
                # Separate colorbar controls for each parameter
                st.subheader("Colorbar Settings")
                st.write("FWHM")
                fwhm_min = st.number_input("Min", value=0.0, key="fwhm_cmin")
                fwhm_max = st.number_input("Max", value=50.0, key="fwhm_cmax")
                
                st.write("Peak Position")
                peak_min = st.number_input("Min", value=1500.0, key="peak_cmin")
                peak_max = st.number_input("Max", value=1600.0, key="peak_cmax")
                
                st.write("Intensity")
                intensity_min = st.number_input("Min", value=0.0, key="intensity_cmin")
                intensity_max = st.number_input("Max", value=1000.0, key="intensity_cmax")

                # Calculate button moved here
                if st.button("Calculate Parameters"):
                    with st.spinner("Calculating peak parameters..."):
                        results = analyze_parameters(data, peak_params)
                        # Store results in session state
                        st.session_state.param_results = results
            
            # Fitting controls column
            with fit_col:
                st.subheader("Peak Fitting")
                x_coord = st.number_input("X Coordinate", min_value=int(min(data['x'])), 
                                        max_value=int(max(data['x'])), step=1, key="param_x_coord")
                y_coord = st.number_input("Y Coordinate", min_value=int(min(data['y'])), 
                                        max_value=int(max(data['y'])), step=1, key="param_y_coord")
                show_fit = st.button("Show Fit", key="param_show_fit")
                
                if show_fit:
                    point_data = data[(data['x'] == x_coord) & (data['y'] == y_coord)]
                    
                    if not point_data.empty:
                        fig_fit, popt = show_fit_plot(point_data, peak_params, "Peak Fit")
                        st.plotly_chart(fig_fit, use_container_width=True)
                        
                        fwhm = 2 * abs(popt[2])
                        peak_pos = popt[1]
                        intensity = popt[0]
                        st.info(
                            f"Parameters at this point:\n"
                            f"FWHM: {fwhm:.3f} cm⁻¹\n"
                            f"Peak Position: {peak_pos:.3f} cm⁻¹\n"
                            f"Intensity: {intensity:.3f}"
                        )
                    else:
                        st.warning("No data found at selected coordinates")
            
            # Heatmaps column
            with map_col:
                if 'param_results' in st.session_state and st.session_state.param_results is not None:
                    results = st.session_state.param_results
                    for param_name, plot_data in results.items():
                        st.subheader(f"{param_name.replace('_', ' ').title()} Map")
                        
                        # Set appropriate colorbar range for each parameter
                        if param_name == 'fwhm':
                            vmin, vmax = fwhm_min, fwhm_max
                        elif param_name == 'peak_pos':
                            vmin, vmax = peak_min, peak_max
                        else:  # intensity
                            vmin, vmax = intensity_min, intensity_max
                        
                        fig = px.imshow(
                            plot_data,
                            aspect='equal',
                            color_continuous_scale='viridis',
                            range_color=[vmin, vmax]
                        )
                        fig.update_layout(
                            xaxis_title="X Position",
                            yaxis_title="Y Position",
                            coloraxis_colorbar=dict(
                                title=param_name.replace('_', ' ').title(),
                                len=0.8,
                                yanchor="middle",
                                y=0.5,
                                xanchor="right",
                                x=1.1
                            ),
                            height=400,
                            margin=dict(l=50, r=50, t=50, b=50)
                        )
                        st.plotly_chart(fig, use_container_width=True)

        # Add spectrum visualization in sidebar
        st.sidebar.header("Spectrum Visualization")
        
        # Get unique x and y coordinates for the dropdown
        x_coords = sorted(data['x'].unique())
        y_coords = sorted(data['y'].unique())
        
        x_pos = st.sidebar.selectbox("X Position", x_coords)
        y_pos = st.sidebar.selectbox("Y Position", y_coords)
        
        if st.sidebar.button("Show Spectrum"):
            point_data = data[(data['x'] == x_pos) & (data['y'] == y_pos)]
            if not point_data.empty:
                # Sort the data by Raman shift to ensure proper line plotting
                point_data = point_data.sort_values('Raman_shift')
                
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
                    height=400
                )
                st.sidebar.plotly_chart(fig, use_container_width=True)
            else:
                st.sidebar.warning("No data found at selected position")

if __name__ == "__main__":
    main()