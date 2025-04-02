import os

func_str = """
def analyze_single_point(data, x_coord, y_coord, peak_params, num_peaks, background_params=None, excluded_regions=None):
    \"\"\"
    Analyze a single point and update its values in the map_results.
    \"\"\"
    try:
        # Get spectrum at this point
        point_data = get_spectrum_from_point(data, x_coord, y_coord)
        if point_data.empty:
            st.error(f\"No data found at coordinates (x={x_coord}, y={y_coord})\")
            return None
            
        raman_shift = point_data[\"Raman_shift\"].values
        intensity = point_data[\"Intensity\"].values
        
        # Remove cosmic rays
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
        
        # Apply background subtraction if parameters are provided
        if background_params and background_params.get(\"method\") != \"None\":
            bg_method = background_params.get(\"method\")
            bg_params = {k: v for k, v in background_params.items() if k != \"method\"}
            _, intensity = subtract_background(raman_shift, intensity, bg_method, exclude_regions=excluded_regions, **bg_params)
        
        # Fit the peaks with improved function
        popt, fit_info = fit_multi_peaks(
            raman_shift, 
            intensity, 
            peak_params,
            num_peaks
        )
        
        # Extract peak information
        peak_info = {}
        for j in range(num_peaks):
            amplitude = popt[j*4]
            position = popt[j*4+1]
            width = popt[j*4+2]
            fwhm = 2 * abs(width)
            
            # Add to peak info dictionary
            peak_info[f\"peak{j+1}_pos\"] = position
            peak_info[f\"peak{j+1}_amp\"] = amplitude
            peak_info[f\"peak{j+1}_fwhm\"] = fwhm
        
        # Calculate R-squared
        r_squared = fit_info.get(\"r_squared\", 0.0)
        peak_info[\"r_squared\"] = r_squared
        
        # Add ratios for multiple peaks
        if num_peaks > 1:
            for j in range(num_peaks):
                for k in range(j+1, num_peaks):
                    j_amp = peak_info[f\"peak{j+1}_amp\"]
                    k_amp = peak_info[f\"peak{j+1}_amp\"]
                    if k_amp != 0:  # Avoid division by zero
                        ratio_key = f\"ratio_p{j+1}_p{k+1}\"
                        peak_info[ratio_key] = j_amp / k_amp  # amplitude ratio
                    else:
                        peak_info[f\"ratio_p{j+1}_p{k+1}\"] = np.nan
        
        return {\"popt\": popt, \"info\": peak_info, \"fit_info\": fit_info}
        
    except Exception as e:
        st.error(f\"Error analyzing point (x={x_coord}, y={y_coord}): {str(e)}\")
        return None
"""

# Read the file
with open('app_V7.py', 'r') as f:
    content = f.read()

# Find the line with def main
lines = content.split('\n')
for i, line in enumerate(lines):
    if line.startswith('def main():'):
        lines.insert(i, func_str)
        break

# Write the updated content back to file
with open('app_V7.py', 'w') as f:
    f.write('\n'.join(lines))

print('Function added successfully!')