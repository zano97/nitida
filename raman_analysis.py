import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from raman_spectra_fitter import RamanSpectraFitter

# Load the data file
file_path = "12V_2_single_spectra.txt"
print(f"Analyzing Raman spectrum from {file_path}")

# Create the fitter object
fitter = RamanSpectraFitter(file_path)
print(f"Loaded data with {len(fitter.data)} points")

# Display the first few rows
print("\nFirst few rows of the data:")
print(fitter.data.head())

# Plot original spectrum
plt.figure(figsize=(12, 6))
fitter.plot_spectra(title="Raw Raman Spectrum")
plt.tight_layout()
plt.savefig("1_raw_spectrum.png")
plt.show()

# ===== ANALYSIS WORKFLOW =====
print("\n===== STARTING ANALYSIS WORKFLOW =====")

# Step 1: Apply baseline correction using asymmetric least squares
# This is better than polynomial for complex baselines
print("\nStep 1: Applying baseline correction...")
# Increase lambda for a stiffer baseline that follows the general trend but not local fluctuations
# Decrease p for more asymmetry (makes baseline stick to the bottom of peaks)
data_corrected, baseline = fitter.asymmetric_least_squares_baseline(lam=1e8, p=0.0005, niter=20)

# Plot baseline correction result
plt.figure(figsize=(12, 6))
plt.plot(fitter.data['wavenumber'], fitter.data['intensity'], 'b-', label='Original')
plt.plot(fitter.data['wavenumber'], baseline, 'r--', label='Baseline')
plt.plot(data_corrected['wavenumber'], data_corrected['intensity'], 'g-', label='Corrected')
plt.xlabel('Wavenumber (cm$^{-1}$)')
plt.ylabel('Intensity')
plt.title('Baseline Correction Result')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("2_baseline_correction.png")
plt.show()

# Step 2: Apply smoothing using Savitzky-Golay filter
print("\nStep 2: Applying Savitzky-Golay smoothing...")
# Use a smaller window length to preserve peak shapes better
data_smoothed = fitter.savgol_smoothing(window_length=11, polyorder=3)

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
plt.savefig("3_smoothed_spectrum.png")
plt.show()

# Step 3: Find peaks with enhanced parameter estimation
print("\nStep 3: Finding peaks with enhanced parameter estimation...")
# Adjust parameters for better peak detection
peaks = fitter.find_peaks_classical(prominence=15, width=3, distance=10, estimate_params=True)

# Plot peaks
plt.figure(figsize=(12, 6))
plt.plot(data_smoothed['wavenumber'], data_smoothed['intensity'], 'b-')
plt.plot(peaks['wavenumbers'], peaks['intensities'], 'ro', label='Detected Peaks')

# Optionally visualize peak widths
if 'left_positions' in peaks:
    for i, (left, right) in enumerate(zip(peaks['left_positions'], peaks['right_positions'])):
        height = peaks['intensities'].iloc[i] / 2  # half-max height
        plt.plot([left, right], [height, height], 'g-', linewidth=1)

plt.xlabel('Wavenumber (cm$^{-1}$)')
plt.ylabel('Intensity')
plt.title(f'Peak Detection Result ({len(peaks["wavenumbers"])} peaks)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("4_peak_detection.png")
plt.show()

print(f"\nDetected {len(peaks['wavenumbers'])} peaks:")
peak_data = pd.DataFrame({
    'wavenumber': peaks['wavenumbers'].values,
    'intensity': peaks['intensities'].values
})
if 'widths' in peaks:
    peak_data['width'] = peaks['widths']
print(peak_data.sort_values(by='intensity', ascending=False).head(10))

# Step 4: Fit peaks using improved Voigt profiles fit method
print("\nStep 4: Fitting peaks using improved Voigt profiles fit...")
# Try different background order (0=constant, 1=linear, 2=quadratic)
fit_result = fitter.fit_peaks_lmfit(profile='voigt', adaptive_constraints=True, bg_order=2)

# Print fit metrics
print("\nImproved Classical Fit Metrics:")
for metric, value in fitter.fit_metrics.items():
    print(f"{metric}: {value:.6f}")

# Plot fit result with residuals
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [3, 1]})

# Plot the data and fit on the first subplot
x = fitter.data_processed['wavenumber'].values
y = fitter.data_processed['intensity'].values
ax1.plot(x, y, 'o', markersize=2, alpha=0.5, label='Data')
ax1.plot(x, fit_result.best_fit, 'r-', linewidth=2, label='Best Fit')

# Plot individual components
components = fit_result.eval_components()
for name, component in components.items():
    if not name.startswith('bg_'):  # Skip background
        ax1.plot(x, component, '--', linewidth=1, alpha=0.7)

ax1.set_xlabel('Wavenumber (cm$^{-1}$)')
ax1.set_ylabel('Intensity')
ax1.set_title('Improved Raman Spectra Fitting Result')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Plot residuals on the second subplot
residuals = y - fit_result.best_fit
ax2.plot(x, residuals, 'k-')
ax2.axhline(y=0, color='r', linestyle='-', alpha=0.3)
ax2.set_xlabel('Wavenumber (cm$^{-1}$)')
ax2.set_ylabel('Residuals')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("5_improved_classical_fit.png")
plt.show()

# Step 5: Try hybrid approach with ML - use quadratic background
print("\nStep 5: Applying improved hybrid ML/classical approach...")
hybrid_result = fitter.fit_with_hybrid_approach(bg_order=2)

# Print hybrid approach metrics
print("\nImproved Hybrid Approach Fit Metrics:")
hybrid_metrics = fitter.fit_metrics
for metric, value in hybrid_metrics.items():
    print(f"{metric}: {value:.6f}")

# Plot hybrid approach fit result with residuals
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [3, 1]})

# Plot the data and fit on the first subplot
ax1.plot(x, y, 'o', markersize=2, alpha=0.5, label='Data')
ax1.plot(x, hybrid_result.best_fit, 'r-', linewidth=2, label='Hybrid Fit')

# Plot individual components
components = hybrid_result.eval_components()
for name, component in components.items():
    if not name.startswith('bg_'):  # Skip background
        ax1.plot(x, component, '--', linewidth=1, alpha=0.7)

ax1.set_xlabel('Wavenumber (cm$^{-1}$)')
ax1.set_ylabel('Intensity')
ax1.set_title('Improved Hybrid Fitting Result')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Plot residuals on the second subplot
hybrid_residuals = y - hybrid_result.best_fit
ax2.plot(x, hybrid_residuals, 'k-')
ax2.axhline(y=0, color='r', linestyle='-', alpha=0.3)
ax2.set_xlabel('Wavenumber (cm$^{-1}$)')
ax2.set_ylabel('Residuals')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("6_improved_hybrid_fit.png")
plt.show()

# Compare the two approaches
classical_rmse = fitter.evaluate_fit(fit_result)['rmse']
hybrid_rmse = fitter.evaluate_fit(hybrid_result)['rmse']
improvement = (classical_rmse - hybrid_rmse) / classical_rmse * 100

print(f"\nComparison of improved approaches:")
print(f"Classical RMSE: {classical_rmse:.4f}")
print(f"Hybrid RMSE: {hybrid_rmse:.4f}")
print(f"Improvement: {improvement:.2f}%")

# Export final results
results = fitter.export_results("improved_raman_fit_results.csv", include_components=True)
print("\nResults exported to improved_raman_fit_results.csv")

# Extract peak parameters from the fit result with more detail
print("\nExtracted peak parameters:")
peak_params = []
for name, param in hybrid_result.params.items():
    if 'center' in name:
        prefix = name.split('_')[0]
        center = param.value
        amplitude = hybrid_result.params[f'{prefix}_amplitude'].value
        sigma = hybrid_result.params[f'{prefix}_sigma'].value
        if 'v' in prefix:  # Voigt profile
            gamma = hybrid_result.params[f'{prefix}_gamma'].value
            # Voigt FWHM calculation (more accurate)
            fwhm = 0.5346 * 2 * gamma + np.sqrt(0.2166 * (2 * gamma)**2 + 2 * sigma**2)
            # Calculate the approximate area under a Voigt profile
            area = amplitude * (sigma * np.sqrt(2 * np.pi) + gamma * np.pi)
        else:  # Gaussian profile
            gamma = 0
            fwhm = 2 * sigma * np.sqrt(2 * np.log(2))
            area = amplitude * sigma * np.sqrt(2 * np.pi)
        
        peak_params.append({
            'peak_id': prefix,
            'center': center,
            'amplitude': amplitude,
            'sigma': sigma,
            'gamma': gamma,
            'fwhm': fwhm,
            'area': area,
            'center_stderr': param.stderr if param.stderr is not None else 0,
            'amplitude_stderr': hybrid_result.params[f'{prefix}_amplitude'].stderr if hybrid_result.params[f'{prefix}_amplitude'].stderr is not None else 0
        })

peak_df = pd.DataFrame(peak_params)
peak_df = peak_df.sort_values(by='center')
print(peak_df)
peak_df.to_csv("improved_peak_parameters.csv", index=False)
print("Peak parameters exported to improved_peak_parameters.csv")

print("\n===== ANALYSIS COMPLETE =====")