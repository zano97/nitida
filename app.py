import matplotlib
matplotlib.use('Agg')

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from tqdm import tqdm
import os
from io import BytesIO
import base64
import tempfile
import json
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder
import tempfile
from functools import lru_cache

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)

leuven_cache = {}

def make_json_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

# Conversion function for Leuven format to Brescia format
def convert_raman_spectra(input_path, output_path):
    with open(input_path, 'r') as file:
        lines = file.readlines()
    
    data = []
    current_position = None
    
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
                    print(f"Skipping line due to ValueError in position: {line.strip()}")
                    current_position = None
        elif line.strip() and current_position:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    wavelength = float(parts[0])
                    intensity = float(parts[1])
                    data.append([current_position[0], current_position[1], wavelength, intensity])
                except ValueError:
                    print(f"Skipping line due to ValueError in data: {line.strip()}")
    
    with open(output_path, 'w') as file:
        for record in data:
            file.write(f"{record[0]}\t{record[1]}\t{record[2]}\t{record[3]}\n")

@lru_cache(maxsize=None)
def get_converted_file_path(original_path):
    if original_path in leuven_cache:
        return leuven_cache[original_path]
    
    with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.txt') as temp_file:
        convert_raman_spectra(original_path, temp_file.name)
        leuven_cache[original_path] = temp_file.name
    
    return leuven_cache[original_path]

def get_file_path(file_path, spectra_origin):
    if spectra_origin == 'leuven':
        return get_converted_file_path(file_path)
    return file_path



# Lorentzian function definition
def lorentzian(x, a, b, c, d):
    return a / (1 + ((x - b) / c) ** 2) + d

def remove_cosmic_rays(raman_shift, intensity, threshold=5):
    # Calcola il valore mediano e la deviazione assoluta
    median = np.median(intensity)
    diff = np.abs(intensity - median)
    mad = np.median(diff) if np.median(diff) != 0 else 1.0
    modified_z_score = 0.6745 * diff / mad
    mask = modified_z_score < threshold
    return raman_shift[mask], intensity[mask]

# Function to fit individual peaks and calculate intensity ratios
def fit_peaks_and_calculate_ratio(group, D_start, D_end, D_peak_position, G_start, G_end, G_peak_position):
    raman_shift = group['Raman_shift'].values
    intensity = group['Intensity'].values
    # Applica la rimozione dei raggi cosmici
    raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

    D_intensity = G_intensity = np.nan
    raman_shift_D = raman_shift_G = intensity_D = intensity_G = popt_D = popt_G = None

    try:
        mask_D = (raman_shift >= D_start) & (raman_shift <= D_end)
        raman_shift_D = raman_shift[mask_D]
        intensity_D = intensity[mask_D]

        D_guess = [max(intensity_D), D_peak_position, 1.0, min(intensity_D)]
        popt_D, _ = curve_fit(lorentzian, raman_shift_D, intensity_D, p0=D_guess)
        D_intensity = popt_D[0]

        mask_G = (raman_shift >= G_start) & (raman_shift <= G_end)
        raman_shift_G = raman_shift[mask_G]
        intensity_G = intensity[mask_G]

        G_guess = [max(intensity_G), G_peak_position, 1.0, min(intensity_G)]
        popt_G, _ = curve_fit(lorentzian, raman_shift_G, intensity_G, p0=G_guess)
        G_intensity = popt_G[0]

        ratio = D_intensity / G_intensity
    except Exception as e:
        ratio = np.nan
        print(f"Fit error at (x={group['x'].iloc[0]}, y={group['y'].iloc[0]}): {e}")

    return pd.Series({'ratio': ratio, 'x': group['x'].iloc[0], 'y': group['y'].iloc[0]}), (raman_shift_D, intensity_D, popt_D), (raman_shift_G, intensity_G, popt_G)

# Function to fit individual peaks and calculate peak shifts
def fit_peaks_and_calculate_shift(group, peak_start, peak_end, pristine_peak_position, fitting_peak_position):
    raman_shift = group['Raman_shift'].values
    intensity = group['Intensity'].values
    # Applica la rimozione dei raggi cosmici
    raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

    peak_shift = np.nan
    raman_shift_peak = intensity_peak = popt_peak = None

    try:
        mask_peak = (raman_shift >= peak_start) & (raman_shift <= peak_end)
        raman_shift_peak = raman_shift[mask_peak]
        intensity_peak = intensity[mask_peak]

        peak_guess = [max(intensity_peak), fitting_peak_position, 1.0, min(intensity_peak)]
        popt_peak, _ = curve_fit(lorentzian, raman_shift_peak, intensity_peak, p0=peak_guess)

        peak_shift = popt_peak[1] - pristine_peak_position
    except Exception as e:
        peak_shift = np.nan
        print(f"Fit error at (x={group['x'].iloc[0]}, y={group['y'].iloc[0]}): {e}")

    return pd.Series({'shift': peak_shift, 'x': group['x'].iloc[0], 'y': group['y'].iloc[0]}), (raman_shift_peak, intensity_peak, popt_peak)

# Function to fit individual peaks and calculate FWHM, peak position, and intensity
def fit_peaks_and_calculate_parameters(group, peak_start, peak_end, peak_position):
    raman_shift = group['Raman_shift'].values
    intensity = group['Intensity'].values
    # Applica la rimozione dei raggi cosmici
    raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
    
    fwhm = peak_pos = intensity_peak_value = np.nan
    raman_shift_peak = intensity_peak = popt_peak = None

    try:
        mask_peak = (raman_shift >= peak_start) & (raman_shift <= peak_end)
        raman_shift_peak = raman_shift[mask_peak]
        intensity_peak = intensity[mask_peak]

        peak_guess = [max(intensity_peak), peak_position, 1.0, min(intensity_peak)]
        popt_peak, _ = curve_fit(lorentzian, raman_shift_peak, intensity_peak, p0=peak_guess)

        fwhm = 2 * popt_peak[2]
        peak_pos = popt_peak[1]
        intensity_peak_value = popt_peak[0]
    except Exception as e:
        fwhm = peak_pos = intensity_peak_value = np.nan
        print(f"Fit error at (x={group['x'].iloc[0]}, y={group['y'].iloc[0]}): {e}")

    if isinstance(raman_shift_peak, np.ndarray) and isinstance(intensity_peak, np.ndarray) and len(raman_shift_peak) == len(intensity_peak):
        return pd.Series({'fwhm': fwhm, 'peak_pos': peak_pos, 'intensity': intensity_peak_value, 'x': group['x'].iloc[0], 'y': group['y'].iloc[0]}), (raman_shift_peak, intensity_peak, popt_peak)
    else:
        return pd.Series({'fwhm': np.nan, 'peak_pos': np.nan, 'intensity': np.nan, 'x': group['x'].iloc[0], 'y': group['y'].iloc[0]}), (None, None, None)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get_spectrum', methods=['POST'])
def get_spectrum():
    file_path = request.form['file_path']
    spectra_origin = request.form['spectra_origin']
    
    if not os.path.exists(file_path):
        return jsonify({'error': 'File not found'})

    try:
        file_path = get_file_path(file_path, spectra_origin)
        data = pd.read_csv(file_path, sep='\t', header=None, names=['y', 'x', 'Raman_shift', 'Intensity'])
        
        unique_x = data['x'].unique()
        unique_y = data['y'].unique()
        mid_x = unique_x[len(unique_x) // 2]
        mid_y = unique_y[len(unique_y) // 2]
        
        mid_spectrum = data[(data['x'] == mid_x) & (data['y'] == mid_y)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=mid_spectrum['Raman_shift'], y=mid_spectrum['Intensity'],
                                 mode='lines', name='Spectrum'))
        fig.update_layout(
            title=f'Spectrum at (x={mid_x}, y={mid_y})',
            xaxis_title='Raman Shift (cm^-1)',
            yaxis_title='Intensity',
            height=600,  # Set a specific height
            width=800,   # Set a specific width
            margin=dict(l=50, r=50, t=50, b=50)  # Adjust margins if needed
        )
        
        plot_json = json.dumps(fig, cls=PlotlyJSONEncoder)
        
        return jsonify({
            'plot': plot_json,
            'x': int(mid_x),
            'y': int(mid_y)
        })
    except Exception as e:
        return jsonify({'error': f'Error reading file: {str(e)}'})

@app.route('/get_fitting', methods=['POST'])
def get_fitting():
    file_path = request.form['file_path']
    x_position = float(request.form['x_position'])
    y_position = float(request.form['y_position'])
    calculation_type = request.form['calculation_type']
    spectra_origin = request.form['spectra_origin']
    
    if not os.path.exists(file_path):
        return jsonify({'error': 'File not found'})

    try:
        file_path = get_file_path(file_path, spectra_origin)
        data = pd.read_csv(file_path, sep='\t', header=None, names=['y', 'x', 'Raman_shift', 'Intensity'])

        
        point_spectrum = data[(data['x'] == x_position) & (data['y'] == y_position)]

        if point_spectrum.empty:
            return jsonify({'error': 'No data point found at the selected coordinates'})

        plt.figure(figsize=(10, 6))
        plt.plot(point_spectrum['Raman_shift'], point_spectrum['Intensity'], label='Original Data')

        if calculation_type == 'ratio':
            D_start = float(request.form['D_start'])
            D_end = float(request.form['D_end'])
            G_start = float(request.form['G_start'])
            G_end = float(request.form['G_end'])
            D_peak_position = float(request.form['D_peak_position'])
            G_peak_position = float(request.form['G_peak_position'])
            
            ratio, (raman_shift_D, intensity_D, popt_D), (raman_shift_G, intensity_G, popt_G) = fit_peaks_and_calculate_ratio(
                point_spectrum, D_start, D_end, D_peak_position, G_start, G_end, G_peak_position
            )
            
            plt.plot(raman_shift_D, lorentzian(raman_shift_D, *popt_D), 'r--', label='D Peak Fit')
            plt.plot(raman_shift_G, lorentzian(raman_shift_G, *popt_G), 'g--', label='G Peak Fit')
            plt.title(f'Spectrum and Peak Fits at (x={x_position:.2f}, y={y_position:.2f})')
            
            result = {'ratio': float(ratio['ratio'])}

        elif calculation_type == 'shift':
            pristine_peak_position = float(request.form['pristine_peak_position'])
            fitting_peak_position = float(request.form['fitting_peak_position'])
            shift_peak_start = float(request.form['shift_peak_start'])
            shift_peak_end = float(request.form['shift_peak_end'])
            
            shift, (raman_shift_peak, intensity_peak, popt_peak) = fit_peaks_and_calculate_shift(
                point_spectrum, shift_peak_start, shift_peak_end, pristine_peak_position, fitting_peak_position
            )
            
            plt.plot(raman_shift_peak, lorentzian(raman_shift_peak, *popt_peak), 'r--', label='Peak Fit')
            plt.title(f'Spectrum and Peak Fit at (x={x_position:.2f}, y={y_position:.2f})')
            
            result = {'shift': float(shift['shift'])}

        elif calculation_type == 'parameters':
            peak_position = float(request.form['peak_position'])
            param_peak_start = float(request.form['param_peak_start'])
            param_peak_end = float(request.form['param_peak_end'])
            
            params, (raman_shift_peak, intensity_peak, popt_peak) = fit_peaks_and_calculate_parameters(
                point_spectrum, param_peak_start, param_peak_end, peak_position
            )
            
            plt.plot(raman_shift_peak, lorentzian(raman_shift_peak, *popt_peak), 'r--', label='Peak Fit')
            plt.title(f'Spectrum and Peak Fit at (x={x_position:.2f}, y={y_position:.2f})')
            
            result = {
                'fwhm': float(params['fwhm']),
                'peak_pos': float(params['peak_pos']),
                'intensity': float(params['intensity'])
            }

        else:
            return jsonify({'error': 'Invalid calculation type'})

        plt.xlabel('Raman Shift (cm^-1)')
        plt.ylabel('Intensity')
        plt.legend()
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png')
        buffer.seek(0)
        result['image'] = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        plt.close()  # Close the figure to free up memory
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Error processing spectrum: {str(e)}'})

@socketio.on('connect')
def test_connect():
    emit('my response', {'data': 'Connected'})

@app.route('/analyze', methods=['POST'])
def analyze():
    calculation_type = request.form['calculation_type']
    file_path = request.form['file_path']
    spectra_origin = request.form['spectra_origin']
    
    if not os.path.exists(file_path):
        return jsonify({'error': 'File not found'})
    
    try:
        file_path = get_file_path(file_path, spectra_origin)
        data = pd.read_csv(file_path, sep='\t', header=None, names=['y', 'x', 'Raman_shift', 'Intensity'])

    except Exception as e:
        return jsonify({'error': f'Error reading file: {str(e)}'})

    images = {}
    
    if calculation_type == 'ratio':
        D_peak_position = float(request.form['D_peak_position'])
        D_start = float(request.form['D_start'])
        D_end = float(request.form['D_end'])
        G_peak_position = float(request.form['G_peak_position'])
        G_start = float(request.form['G_start'])
        G_end = float(request.form['G_end'])
        
        grouped = data.groupby(['x', 'y'])
        ratios = []
        total = len(grouped)
        for i, (_, group) in enumerate(grouped):
            ratio, _, _ = fit_peaks_and_calculate_ratio(group, D_start, D_end, D_peak_position, G_start, G_end, G_peak_position)
            ratios.append(ratio)
            socketio.emit('analysis_progress', {'progress': (i + 1) / total * 100})
        
        ratios_df = pd.DataFrame(ratios)
        heatmap_data = ratios_df.pivot(index='y', columns='x', values='ratio')
        
        vmin = float(request.form.get('ratio_colorbar_min', 0))
        vmax = float(request.form.get('ratio_colorbar_max', 3))
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax,
                        extent=[heatmap_data.columns.min(), heatmap_data.columns.max(), 
                                heatmap_data.index.min(), heatmap_data.index.max()])
        plt.colorbar(label='D/G Intensity Ratio')
        plt.title('Intensity Ratio of D Peak to G Peak')
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight', pad_inches=0.1)
        buffer.seek(0)
        images['ratio_heatmap'] = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        images['x_coords'] = heatmap_data.columns.tolist()
        images['y_coords'] = heatmap_data.index.tolist()
        images['x_min'] = float(heatmap_data.columns.min())
        images['x_max'] = float(heatmap_data.columns.max())
        images['y_min'] = float(heatmap_data.index.min())
        images['y_max'] = float(heatmap_data.index.max())
        
    elif calculation_type == 'shift':
        pristine_peak_position = float(request.form['pristine_peak_position'])
        fitting_peak_position = float(request.form['fitting_peak_position'])
        shift_peak_start = float(request.form['shift_peak_start'])
        shift_peak_end = float(request.form['shift_peak_end'])
        
        grouped = data.groupby(['x', 'y'])
        shifts = []
        total = len(grouped)
        for i, (_, group) in enumerate(grouped):
            shift, _ = fit_peaks_and_calculate_shift(group, shift_peak_start, shift_peak_end, pristine_peak_position, fitting_peak_position)
            shifts.append(shift)
            socketio.emit('analysis_progress', {'progress': (i + 1) / total * 100})
        
        shifts_df = pd.DataFrame(shifts)
        heatmap_data = shifts_df.pivot(index='y', columns='x', values='shift')
        
        vmin = float(request.form.get('shift_colorbar_min', -10))
        vmax = float(request.form.get('shift_colorbar_max', 10))
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax,
                        extent=[heatmap_data.columns.min(), heatmap_data.columns.max(), 
                                heatmap_data.index.min(), heatmap_data.index.max()])
        plt.colorbar(label='Peak Shift (cm^-1)')
        plt.title('Peak Shift with Respect to Pristine Peak Position')
        plt.xlabel('X Position')
        plt.ylabel('Y Position')
        
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight', pad_inches=0.1)
        buffer.seek(0)
        images['shift_heatmap'] = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        images['x_coords'] = heatmap_data.columns.tolist()
        images['y_coords'] = heatmap_data.index.tolist()
        images['x_min'] = float(heatmap_data.columns.min())
        images['x_max'] = float(heatmap_data.columns.max())
        images['y_min'] = float(heatmap_data.index.min())
        images['y_max'] = float(heatmap_data.index.max())
        
    elif calculation_type == 'parameters':
        peak_position = float(request.form['peak_position'])
        param_peak_start = float(request.form['param_peak_start'])
        param_peak_end = float(request.form['param_peak_end'])
        
        grouped = data.groupby(['x', 'y'])
        parameters = []
        total = len(grouped)
        for i, (_, group) in enumerate(grouped):
            parameter, _ = fit_peaks_and_calculate_parameters(group, param_peak_start, param_peak_end, peak_position)
            parameters.append(parameter)
            socketio.emit('analysis_progress', {'progress': (i + 1) / total * 100})
        
        parameters_df = pd.DataFrame(parameters)
        
        for param in ['fwhm', 'peak_pos', 'intensity']:
            heatmap_data = parameters_df.pivot(index='y', columns='x', values=param)
            plt.figure(figsize=(10, 8))
            
            vmin = float(request.form.get(f'{param}_colorbar_min', 0))
            vmax = float(request.form.get(f'{param}_colorbar_max', heatmap_data.max()))
            
            im = plt.imshow(heatmap_data, origin='lower', aspect='auto', cmap='viridis', vmin=vmin, vmax=vmax,
                            extent=[heatmap_data.columns.min(), heatmap_data.columns.max(), 
                                    heatmap_data.index.min(), heatmap_data.index.max()])
            plt.colorbar(label=f'{param.upper()} (cm^-1)')
            plt.title(f'{param.upper()} of the Peak')
            plt.xlabel('X Position')
            plt.ylabel('Y Position')
            
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight', pad_inches=0.1)
            buffer.seek(0)
            images[f'{param}_heatmap'] = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        images['x_coords'] = heatmap_data.columns.tolist()
        images['y_coords'] = heatmap_data.index.tolist()
        images['x_min'] = float(heatmap_data.columns.min())
        images['x_max'] = float(heatmap_data.columns.max())
        images['y_min'] = float(heatmap_data.index.min())
        images['y_max'] = float(heatmap_data.index.max())
    
    else:
        return jsonify({'error': 'Invalid calculation type'})
    
    images = {k: make_json_serializable(v) for k, v in images.items()}
    return jsonify(images)

if __name__ == '__main__':
    socketio.run(app, debug=True)