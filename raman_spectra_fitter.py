import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
from scipy import sparse
from scipy.sparse.linalg import spsolve
from lmfit import Parameters, minimize, report_fit, models, Model
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Input, Conv1D, MaxPooling1D, UpSampling1D, Flatten, Reshape, LSTM, BatchNormalization, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

class RamanSpectraFitter:
    """
    A comprehensive class for Raman spectra fitting combining classical methods and ML/AI approaches.
    """
    
    def __init__(self, file_path=None, data=None):
        """Initialize with either a file path or data directly."""
        if file_path:
            self.data = self.load_spectra(file_path)
        elif data is not None:
            self.data = data
        else:
            raise ValueError("Either file_path or data must be provided")
        
        self.data_processed = None
        self.baseline = None
        self.peaks = None
        self.fit_result = None
        self.fit_metrics = None
        self.ml_model = None
        self.ml_scaler = None
        
    @staticmethod
    def load_spectra(file_path):
        """Load Raman spectra from a file."""
        try:
            data = pd.read_csv(file_path, sep='\t', header=None, names=['wavenumber', 'intensity'])
            # Sort by wavenumber if not already sorted
            data = data.sort_values(by='wavenumber', ascending=True)
            return data
        except Exception as e:
            print(f"Error loading file: {e}")
            raise
    
    def plot_spectra(self, data=None, title="Raman Spectra", ax=None):
        """Plot the spectra."""
        if data is None:
            data = self.data
        
        if ax is None:    
            fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(data['wavenumber'], data['intensity'], 'b-')
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity')
        ax.set_title(title)
        ax.grid(True)
        
        if ax is None:
            plt.show()
            
        return ax
    
    # ============================
    # Classical Methods
    # ============================
    
    def polynomial_baseline_correction(self, order=4):
        """Classical polynomial baseline correction."""
        # Fit polynomial to the data
        coefficients = np.polyfit(self.data['wavenumber'], self.data['intensity'], order)
        baseline = np.polyval(coefficients, self.data['wavenumber'])
        
        # Subtract baseline
        corrected_intensity = self.data['intensity'] - baseline
        
        # Create new dataframe with corrected intensity
        data_corrected = pd.DataFrame({
            'wavenumber': self.data['wavenumber'],
            'intensity': corrected_intensity
        })
        
        self.data_processed = data_corrected
        self.baseline = baseline
        
        return data_corrected, baseline
    
    def asymmetric_least_squares_baseline(self, lam=1e7, p=0.001, niter=10):
        """
        Asymmetric Least Squares Smoothing baseline correction.
        Better for complex baseline shapes than polynomial methods.
        
        Parameters:
        - lam: smoothness parameter
        - p: asymmetry parameter (0 < p < 1)
        - niter: number of iterations
        """
        y = self.data['intensity'].values
        L = len(y)
        D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L-2))
        w = np.ones(L)
        
        for i in range(niter):
            W = sparse.spdiags(w, 0, L, L)
            Z = W + lam * D.dot(D.transpose())
            z = spsolve(Z, w * y)
            w = p * (y > z) + (1-p) * (y <= z)
        
        baseline = z
        corrected_intensity = y - baseline
        
        # Create new dataframe with corrected intensity
        data_corrected = pd.DataFrame({
            'wavenumber': self.data['wavenumber'],
            'intensity': corrected_intensity
        })
        
        self.data_processed = data_corrected
        self.baseline = baseline
        
        return data_corrected, baseline
    
    def savgol_smoothing(self, window_length=15, polyorder=3):
        """Savitzky-Golay smoothing."""
        if self.data_processed is None:
            raise ValueError("Run baseline correction first")
            
        smoothed_intensity = savgol_filter(self.data_processed['intensity'], window_length, polyorder)
        
        # Create new dataframe with smoothed intensity
        data_smoothed = pd.DataFrame({
            'wavenumber': self.data_processed['wavenumber'],
            'intensity': smoothed_intensity
        })
        
        self.data_processed = data_smoothed
        return data_smoothed
    
    def find_peaks_classical(self, height=None, threshold=None, distance=10, prominence=None, width=None, estimate_params=True):
        """
        Find peaks using scipy's find_peaks with enhanced parameter estimation.
        
        Parameters:
        -----------
        height, threshold, distance, prominence, width:
            Parameters for scipy.signal.find_peaks
        estimate_params : bool
            Whether to estimate peak parameters (width, area) after finding peaks
            
        Returns:
        --------
        dict
            Dictionary containing peak information
        """
        if self.data_processed is None:
            raise ValueError("Run data processing first")
            
        peaks, properties = find_peaks(
            self.data_processed['intensity'], 
            height=height, 
            threshold=threshold, 
            distance=distance,
            prominence=prominence,
            width=width
        )
        
        peak_wavenumbers = self.data_processed['wavenumber'].iloc[peaks]
        peak_intensities = self.data_processed['intensity'].iloc[peaks]
        
        self.peaks = {'indices': peaks, 'wavenumbers': peak_wavenumbers, 'intensities': peak_intensities, 'properties': properties}
        
        # Estimate additional peak parameters if requested
        if estimate_params:
            peak_params = self.estimate_peak_parameters()
            self.peaks.update(peak_params)
        
        return self.peaks
    
    def fit_with_hybrid_approach(self, bg_order=2):
        """
        Hybrid approach combining classical methods with ML/AI.
        1. Use ML to denoise the spectrum
        2. Use enhanced classical methods to find and fit peaks
        
        Returns:
        --------
        lmfit.model.ModelResult
            The fit result object
        """
        # Step 1: Train autoencoder for denoising
        self.train_neural_network_autoencoder(epochs=50)
        
        # Step 2: Denoise the spectrum
        denoised_data = self.denoise_with_autoencoder()
        
        # Step 3: Temporarily store original processed data
        original_data = self.data_processed.copy()
        
        # Step 4: Set the denoised data as the processed data
        self.data_processed = denoised_data
        
        # Step 5: Find peaks in the denoised data with enhanced peak parameter estimation
        self.find_peaks_classical(prominence=0.1, width=3, estimate_params=True)
        
        # Step 6: Fit peaks using improved lmfit approach
        fit_result = self.fit_peaks_lmfit(profile='voigt', adaptive_constraints=True, bg_order=bg_order)
        
        # Step 7: Restore original processed data
        self.data_processed = original_data
        
        return fit_result
    
    def estimate_peak_parameters(self):
        """
        Estimate peak parameters more accurately using the detected peaks.
        This function should be called after finding peaks but before fitting.
        
        Returns:
        --------
        dict
            Dictionary of estimated peak parameters
        """
        if self.peaks is None:
            raise ValueError("Run peak finding first")
        
        x = self.data_processed['wavenumber'].values
        y = self.data_processed['intensity'].values
        peak_indices = self.peaks['indices']
        
        # Estimate peak widths
        from scipy.signal import peak_widths
        widths_result = peak_widths(y, peak_indices, rel_height=0.5)
        
        # Extract width information
        widths = widths_result[0]  # Width in data points
        width_heights = widths_result[1]  # Height at which the width is measured
        left_ips = widths_result[2]  # Left interpolated positions
        right_ips = widths_result[3]  # Right interpolated positions
        
        # Convert widths from indices to wavenumber units
        wavenumber_range = x.max() - x.min()
        widths_wavenumber = widths * wavenumber_range / len(x)
        
        # Calculate actual wavenumbers for left and right positions
        left_positions = np.interp(left_ips, np.arange(len(x)), x)
        right_positions = np.interp(right_ips, np.arange(len(x)), x)
        
        # Store peak width information
        self.peak_widths = widths_wavenumber
        self.peak_width_points = {
            'widths': widths_wavenumber,
            'width_heights': width_heights,
            'left_positions': left_positions,
            'right_positions': right_positions
        }
        
        # Calculate peak areas (rough approximation)
        peak_heights = self.peaks['intensities'].values
        peak_areas = peak_heights * widths_wavenumber
        
        return {
            'widths': widths_wavenumber,
            'areas': peak_areas,
            'left_positions': left_positions,
            'right_positions': right_positions
        }
    
    def fit_peaks_lmfit(self, profile='voigt', adaptive_constraints=True, bg_order=2):
        """
        Fit peaks using lmfit with improved parameter estimation and constraints.
        
        Parameters:
        -----------
        profile : str
            Profile type to use ('voigt', 'gaussian', 'lorentzian', or 'auto')
        adaptive_constraints : bool
            Whether to use adaptive constraints based on peak characteristics
        bg_order : int
            Order of the polynomial background (0=constant, 1=linear, 2=quadratic)
        
        Returns:
        --------
        lmfit.model.ModelResult
            The fit result object
        """
        if self.data_processed is None or self.peaks is None:
            raise ValueError("Run data processing and peak finding first")
            
        x = self.data_processed['wavenumber'].values
        y = self.data_processed['intensity'].values
        peak_indices = self.peaks['indices']
        peak_centers = self.peaks['wavenumbers'].values
        peak_heights = self.peaks['intensities'].values
        
        # Estimate peak widths if not already available
        if hasattr(self, 'peak_widths') and self.peak_widths is not None:
            peak_widths = self.peak_widths
        else:
            # Estimate peak widths from the data
            from scipy.signal import peak_widths
            peak_widths_result = peak_widths(y, peak_indices, rel_height=0.5)
            peak_widths = peak_widths_result[0]  # Width in data points
            # Convert to wavenumber units
            wavenumber_range = x.max() - x.min()
            peak_widths = peak_widths * wavenumber_range / len(x)
            self.peak_widths = peak_widths
        
        # Initialize the model
        composite_model = None
        params = Parameters()
        
        # Sort peaks by intensity for step-wise fitting (fit largest peaks first)
        sort_idx = np.argsort(peak_heights)[::-1]
        peak_centers = peak_centers[sort_idx]
        peak_heights = peak_heights[sort_idx]
        peak_widths = peak_widths[sort_idx] if hasattr(self, 'peak_widths') else np.ones_like(peak_centers) * 2.0
        
        # Auto-select best profile based on peak shape if 'auto' is selected
        if profile.lower() == 'auto':
            # In a full implementation, you'd analyze each peak shape
            # For now, just default to Voigt which is often good for Raman
            profile = 'voigt'
        
        # Define minimum allowed distance between peaks for constraint purposes
        if adaptive_constraints:
            # Calculate distances between adjacent peaks
            sorted_centers = np.sort(peak_centers)
            distances = np.diff(sorted_centers)
            min_distance = np.min(distances) if len(distances) > 0 else 10.0
            # Use this to set constraints - narrower for crowded spectra
            center_constraint = min(min_distance / 2, 10.0)
        else:
            center_constraint = 10.0  # Default constraint
        
        # Add each peak to the model with improved initial guesses and constraints
        for i, (center, height, width) in enumerate(zip(peak_centers, peak_heights, peak_widths)):
            # Choose profile model based on input
            if profile.lower() == 'lorentzian':
                model = models.LorentzianModel(prefix=f'l{i}_')
            elif profile.lower() == 'gaussian':
                model = models.GaussianModel(prefix=f'g{i}_')
            elif profile.lower() == 'voigt':
                model = models.VoigtModel(prefix=f'v{i}_')
            else:
                raise ValueError(f"Unknown profile model: {profile}")
            
            # Add peak parameters with better initial guesses
            params.update(model.make_params())
            
            # Set better initial values and constraints
            if profile.lower() == 'lorentzian':
                # Lorentzian sigma is actually the HWHM (half width at half max)
                estimated_sigma = width / 2.0
                params[f'l{i}_center'].set(center, min=center-center_constraint, max=center+center_constraint)
                params[f'l{i}_amplitude'].set(height * np.pi * estimated_sigma, min=0)
                params[f'l{i}_sigma'].set(estimated_sigma, min=0.1, max=width*2)
            elif profile.lower() == 'gaussian':
                # Gaussian sigma is the standard deviation
                estimated_sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
                params[f'g{i}_center'].set(center, min=center-center_constraint, max=center+center_constraint)
                params[f'g{i}_amplitude'].set(height * np.sqrt(2 * np.pi) * estimated_sigma, min=0)
                params[f'g{i}_sigma'].set(estimated_sigma, min=0.1, max=width*2)
            elif profile.lower() == 'voigt':
                # For Voigt, set both Gaussian and Lorentzian components
                estimated_sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
                # Start with more Gaussian character (smaller gamma)
                estimated_gamma = estimated_sigma * 0.4
                params[f'v{i}_center'].set(center, min=center-center_constraint, max=center+center_constraint)
                params[f'v{i}_amplitude'].set(height, min=0)
                params[f'v{i}_sigma'].set(estimated_sigma, min=0.1, max=width*2)
                params[f'v{i}_gamma'].set(estimated_gamma, min=0.01, max=width)
            
            # Add model to composite model
            if composite_model is None:
                composite_model = model
            else:
                composite_model = composite_model + model
        
        # Add polynomial background model with appropriate order
        if bg_order == 0:
            # Constant background
            bg_model = models.ConstantModel(prefix='bg_')
            params.update(bg_model.make_params())
            params['bg_c'].set(np.min(y) if np.min(y) > 0 else 0)
        elif bg_order == 1:
            # Linear background
            bg_model = models.LinearModel(prefix='bg_')
            params.update(bg_model.make_params())
            params['bg_slope'].set(0)
            params['bg_intercept'].set(np.min(y) if np.min(y) > 0 else 0)
        else:
            # Polynomial background
            bg_model = models.PolynomialModel(degree=bg_order, prefix='bg_')
            params.update(bg_model.make_params())
            # Set initial values for polynomial coefficients
            for i in range(bg_order + 1):
                params[f'bg_c{i}'].set(0.0)
            # Set the constant term to min intensity
            params['bg_c0'].set(np.min(y) if np.min(y) > 0 else 0)
        
        composite_model = composite_model + bg_model
        
        # Implement a two-step fitting approach
        # 1. First, fit with stricter constraints to get a good starting point
        result = composite_model.fit(y, params, x=x)
        
        # 2. Then, relax constraints slightly and refine the fit
        refined_params = result.params.copy()
        for name, param in refined_params.items():
            if 'center' in name:
                # Keep center constraints relatively tight
                continue
            elif 'sigma' in name or 'gamma' in name:
                # Relax width parameters a bit
                if param.min is not None:
                    param.set(min=param.min * 0.5)
                if param.max is not None:
                    param.set(max=param.max * 1.5)
        
        # Perform the refined fit
        result = composite_model.fit(y, refined_params, x=x)
        
        self.fit_result = result
        self.fit_metrics = self.evaluate_fit(result)
        
        return result
    
    def evaluate_fit(self, fit_result=None):
        """Evaluate the quality of the fit."""
        if fit_result is None:
            fit_result = self.fit_result
            
        if fit_result is None:
            raise ValueError("No fit result to evaluate")
            
        # Calculate R-squared
        y = self.data_processed['intensity'].values
        y_fit = fit_result.best_fit
        ss_total = np.sum((y - np.mean(y))**2)
        ss_residual = np.sum((y - y_fit)**2)
        r_squared = 1 - (ss_residual / ss_total)
        
        # Calculate RMSE
        rmse = np.sqrt(np.mean((y - y_fit)**2))
        
        # Calculate Akaike Information Criterion (AIC)
        # AIC = 2k - 2ln(L)
        # where k is the number of parameters and L is the likelihood
        n = len(y)
        k = len(fit_result.params)
        aic = n * np.log(ss_residual/n) + 2*k
        
        # Calculate Bayesian Information Criterion (BIC)
        # BIC = k*ln(n) - 2ln(L)
        bic = n * np.log(ss_residual/n) + k*np.log(n)
        
        metrics = {
            'r_squared': r_squared,
            'rmse': rmse,
            'aic': aic,
            'bic': bic,
            'redchi': fit_result.redchi
        }
        
        return metrics
    
    def plot_fit_result(self, fit_result=None, show_components=True):
        """Plot the fit result."""
        if fit_result is None:
            fit_result = self.fit_result
            
        if fit_result is None:
            raise ValueError("No fit result to plot")
            
        fig, ax = plt.subplots(figsize=(12, 8))
        x = self.data_processed['wavenumber'].values
        y = self.data_processed['intensity'].values
        
        # Plot original data
        ax.plot(x, y, 'o', markersize=2, alpha=0.5, label='Original Data')
        
        # Plot the fit
        ax.plot(x, fit_result.best_fit, 'r-', linewidth=2, label='Best Fit')
        
        # Plot the components (individual peaks)
        if show_components:
            components = fit_result.eval_components()
            for name, component in components.items():
                if name != 'bg_':  # Skip background component in the plot
                    ax.plot(x, component, '--', linewidth=1, label=name)
                
        # Plot the residuals
        ax.plot(x, y - fit_result.best_fit, 'g-', linewidth=1, alpha=0.5, label='Residuals')
        
        # Add metrics to the plot
        if self.fit_metrics:
            text = f"R²: {self.fit_metrics['r_squared']:.4f}\n"
            text += f"RMSE: {self.fit_metrics['rmse']:.4f}\n"
            text += f"Red. χ²: {self.fit_metrics['redchi']:.4f}"
            ax.text(0.02, 0.95, text, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        
        ax.set_xlabel('Wavenumber (cm$^{-1}$)')
        ax.set_ylabel('Intensity')
        ax.set_title('Raman Spectra Fitting Result')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax
    
    # ============================
    # Advanced AI/ML Methods
    # ============================
    
    def train_gaussian_process_model(self, test_size=0.2, random_state=42):
        """
        Train a Gaussian Process model for spectrum fitting.
        Good for smoothing and prediction with uncertainty estimates.
        """
        if self.data_processed is None:
            raise ValueError("Run data processing first")
        
        # Prepare the data
        X = self.data_processed['wavenumber'].values.reshape(-1, 1)
        y = self.data_processed['intensity'].values
        
        # Scale the data
        X_scaler = StandardScaler()
        y_scaler = StandardScaler()
        
        X_scaled = X_scaler.fit_transform(X)
        y_scaled = y_scaler.fit_transform(y.reshape(-1, 1)).ravel()
        
        # Split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_scaled, test_size=test_size, random_state=random_state
        )
        
        # Define the kernel
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1e-5)
        
        # Create and train the model
        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=random_state)
        gp.fit(X_train, y_train)
        
        # Evaluate the model
        y_pred = gp.predict(X_test)
        mse = np.mean((y_pred - y_test) ** 2)
        r2 = 1 - mse / np.var(y_test)
        
        print(f"Gaussian Process Model - Test MSE: {mse:.4f}, R²: {r2:.4f}")
        
        # Store the model and scalers
        self.ml_model = gp
        self.ml_scaler = {'X': X_scaler, 'y': y_scaler}
        
        return gp, {'mse': mse, 'r2': r2}
    
    def train_neural_network_autoencoder(self, test_size=0.2, random_state=42, epochs=100, batch_size=32):
        """
        Train a neural network autoencoder for spectrum denoising and feature extraction.
        Good for removing noise and extracting meaningful features.
        """
        if self.data_processed is None:
            raise ValueError("Run data processing first")
        
        # Prepare the data
        X = self.data_processed['intensity'].values.reshape(-1, 1)
        
        # Scale the data
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Reshape for 1D convolutional layers (samples, timesteps, features)
        X_scaled_reshaped = X_scaled.reshape(-1, X_scaled.shape[0], 1)
        
        # Split data into training and testing sets
        X_train, X_test = train_test_split(
            X_scaled_reshaped, test_size=test_size, random_state=random_state
        )
        
        # Build the autoencoder model
        input_shape = (X_scaled_reshaped.shape[1], 1)
        
        # Encoder
        input_layer = Input(shape=input_shape)
        x = Conv1D(16, 3, activation='relu', padding='same')(input_layer)
        x = MaxPooling1D(2, padding='same')(x)
        x = Conv1D(8, 3, activation='relu', padding='same')(x)
        x = MaxPooling1D(2, padding='same')(x)
        x = Conv1D(8, 3, activation='relu', padding='same')(x)
        encoded = MaxPooling1D(2, padding='same')(x)
        
        # Decoder
        x = Conv1D(8, 3, activation='relu', padding='same')(encoded)
        x = UpSampling1D(2)(x)
        x = Conv1D(8, 3, activation='relu', padding='same')(x)
        x = UpSampling1D(2)(x)
        x = Conv1D(16, 3, activation='relu', padding='same')(x)
        x = UpSampling1D(2)(x)
        decoded = Conv1D(1, 3, activation='sigmoid', padding='same')(x)
        
        # Autoencoder model
        autoencoder = Model(input_layer, decoded)
        autoencoder.compile(optimizer='adam', loss='mse')
        
        # Train the model
        history = autoencoder.fit(
            X_train, X_train, 
            epochs=epochs, 
            batch_size=batch_size, 
            shuffle=True, 
            validation_data=(X_test, X_test),
            verbose=1
        )
        
        # Evaluate the model
        mse = autoencoder.evaluate(X_test, X_test, verbose=0)
        print(f"Autoencoder - Test MSE: {mse:.4f}")
        
        # Store the model and scaler
        self.ml_model = autoencoder
        self.ml_scaler = {'X': scaler}
        
        return autoencoder, {'mse': mse, 'history': history}
    
    def denoise_with_autoencoder(self, autoencoder=None):
        """Denoise the spectra using the trained autoencoder."""
        if autoencoder is None:
            autoencoder = self.ml_model
            
        if autoencoder is None or 'X' not in self.ml_scaler:
            raise ValueError("Train the autoencoder first")
        
        # Prepare the data
        X = self.data_processed['intensity'].values.reshape(-1, 1)
        
        # Scale the data
        X_scaled = self.ml_scaler['X'].transform(X)
        
        # Reshape for 1D convolutional layers
        X_scaled_reshaped = X_scaled.reshape(-1, X_scaled.shape[0], 1)
        
        # Get the denoised output
        denoised_scaled = autoencoder.predict(X_scaled_reshaped)
        
        # Reshape and inverse transform
        denoised_scaled = denoised_scaled.reshape(-1, 1)
        denoised = self.ml_scaler['X'].inverse_transform(denoised_scaled)
        
        # Create new dataframe with denoised intensity
        data_denoised = pd.DataFrame({
            'wavenumber': self.data_processed['wavenumber'],
            'intensity': denoised.flatten()
        })
        
        return data_denoised
    
    def fit_with_hybrid_approach(self):
        """
        Hybrid approach combining classical methods with ML/AI.
        1. Use ML to denoise the spectrum
        2. Use classical methods to find and fit peaks
        """
        # Step 1: Train autoencoder for denoising
        self.train_neural_network_autoencoder(epochs=50)
        
        # Step 2: Denoise the spectrum
        denoised_data = self.denoise_with_autoencoder()
        
        # Step 3: Temporarily store original processed data
        original_data = self.data_processed.copy()
        
        # Step 4: Set the denoised data as the processed data
        self.data_processed = denoised_data
        
        # Step 5: Find peaks in the denoised data
        self.find_peaks_classical(prominence=0.1, width=3)
        
        # Step 6: Fit peaks using lmfit
        fit_result = self.fit_peaks_lmfit(profile='voigt')
        
        # Step 7: Restore original processed data
        self.data_processed = original_data
        
        return fit_result
    
    def export_results(self, filepath, include_components=True):
        """Export fitting results to CSV."""
        if self.fit_result is None:
            raise ValueError("Run peak fitting first")
        
        # Create dataframe for the results
        results = pd.DataFrame({
            'wavenumber': self.data_processed['wavenumber'],
            'original_intensity': self.data_processed['intensity'],
            'fitted_intensity': self.fit_result.best_fit,
            'residuals': self.data_processed['intensity'] - self.fit_result.best_fit
        })
        
        # Add components (individual peaks) if requested
        if include_components:
            components = self.fit_result.eval_components()
            for name, component in components.items():
                results[name] = component
        
        # Export to CSV
        results.to_csv(filepath, index=False)
        print(f"Results exported to {filepath}")
        
        return results

# Example usage function
def process_raman_spectra(file_path, export_path=None):
    """Example usage of the RamanSpectraFitter class."""
    # Initialize the fitter
    raman_fitter = RamanSpectraFitter(file_path)
    
    # Plot original spectra
    plt.figure(figsize=(12, 6))
    raman_fitter.plot_spectra(title="Original Raman Spectra")
    plt.tight_layout()
    plt.show()
    
    # Step 1: Baseline correction using asymmetric least squares
    data_corrected, baseline = raman_fitter.asymmetric_least_squares_baseline(lam=1e7, p=0.001, niter=10)
    
    # Plot baseline correction result
    plt.figure(figsize=(12, 6))
    plt.plot(raman_fitter.data['wavenumber'], raman_fitter.data['intensity'], 'b-', label='Original')
    plt.plot(raman_fitter.data['wavenumber'], baseline, 'r--', label='Baseline')
    plt.plot(data_corrected['wavenumber'], data_corrected['intensity'], 'g-', label='Corrected')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Intensity')
    plt.title('Baseline Correction Result')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Step 2: Smoothing using Savitzky-Golay filter
    data_smoothed = raman_fitter.savgol_smoothing(window_length=11, polyorder=3)
    
    # Plot smoothing result
    plt.figure(figsize=(12, 6))
    plt.plot(data_corrected['wavenumber'], data_corrected['intensity'], 'b-', alpha=0.5, label='Baseline Corrected')
    plt.plot(data_smoothed['wavenumber'], data_smoothed['intensity'], 'r-', label='Smoothed')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Intensity')
    plt.title('Smoothing Result (Savitzky-Golay)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Step 3: Find peaks
    peaks = raman_fitter.find_peaks_classical(prominence=0.5, width=3)
    
    # Plot peaks
    plt.figure(figsize=(12, 6))
    plt.plot(data_smoothed['wavenumber'], data_smoothed['intensity'], 'b-')
    plt.plot(peaks['wavenumbers'], peaks['intensities'], 'ro', label='Detected Peaks')
    plt.xlabel('Wavenumber (cm$^{-1}$)')
    plt.ylabel('Intensity')
    plt.title(f'Peak Detection Result ({len(peaks["wavenumbers"])} peaks)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Step 4: Fit peaks using Voigt profiles
    fit_result = raman_fitter.fit_peaks_lmfit(profile='voigt')
    
    # Print fit metrics
    print("Fit Metrics:")
    for metric, value in raman_fitter.fit_metrics.items():
        print(f"{metric}: {value:.6f}")
    
    # Plot fit result
    raman_fitter.plot_fit_result(show_components=True)
    
    # Step 5: Try hybrid approach with ML
    print("\nTrying hybrid approach with ML/AI...")
    hybrid_result = raman_fitter.fit_with_hybrid_approach()
    
    # Print hybrid approach metrics
    print("\nHybrid Approach Fit Metrics:")
    hybrid_metrics = raman_fitter.fit_metrics
    for metric, value in hybrid_metrics.items():
        print(f"{metric}: {value:.6f}")
    
    # Plot hybrid approach fit result
    raman_fitter.plot_fit_result(fit_result=hybrid_result, show_components=True)
    
    # Export results if path is provided
    if export_path:
        results = raman_fitter.export_results(export_path)
        
    return raman_fitter

# Main execution
if __name__ == "__main__":
    # Example usage
    file_path = "12V_2_single_spectra.txt"  # Replace with your file path
    raman_fitter = process_raman_spectra(file_path, export_path="raman_fit_results.csv")