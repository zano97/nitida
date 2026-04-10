"""
Peak tracking module for Raman mapping analysis.
Provides robust peak position tracking and parameter propagation across maps.
"""

import numpy as np
import pandas as pd
from lmfit import Parameters
from typing import Dict, List, Tuple, Any, Optional, Union

class PeakTracker:
    """Class for tracking and propagating peak parameters across a Raman map."""
    
    def __init__(self, num_peaks: int, initial_params: Optional[np.ndarray] = None):
        """Initialize the peak tracker.
        
        Args:
            num_peaks: Number of peaks to track
            initial_params: Initial parameters (optional)
        """
        self.num_peaks = num_peaks
        self.initial_params = initial_params
        self.peak_positions = {i: [] for i in range(num_peaks)}
        self.fit_results = {}  # Store by coordinates
        self.fit_quality = {}  # Store quality metrics by coordinates
        self.consensus_positions = {}  # Consensus peak positions
        
    def add_fit_result(self, coords: Tuple[float, float], params: Parameters, quality: float):
        """Add a fit result to the tracker.
        
        Args:
            coords: (x, y) coordinates
            params: lmfit Parameters
            quality: Quality metric (lower is better)
        """
        # Store the parameters
        self.fit_results[coords] = params
        self.fit_quality[coords] = quality
        
        # Extract and store peak positions
        for i in range(self.num_peaks):
            prefix = f'p{i+1}_'
            if f'{prefix}center' in params:
                pos = params[f'{prefix}center'].value
                self.peak_positions[i].append(pos)
        
        # Update consensus positions
        self._update_consensus()
    
    def _update_consensus(self):
        """Update consensus peak positions based on all tracked results."""
        for peak_idx, positions in self.peak_positions.items():
            if len(positions) >= 3:  # Need at least 3 points for reliable statistics
                # Remove outliers (values beyond 2 standard deviations)
                positions_array = np.array(positions)
                positions_mean = np.mean(positions_array)
                positions_std = np.std(positions_array)
                
                # Filter out outliers
                good_indices = np.abs(positions_array - positions_mean) <= 2 * positions_std
                if np.sum(good_indices) >= 3:
                    filtered_positions = positions_array[good_indices]
                    self.consensus_positions[peak_idx] = np.median(filtered_positions)
    
    def get_neighbors(self, coords: Tuple[float, float], max_distance: float = 2.0) -> List[Tuple[float, float, Parameters]]:
        """Get neighboring fit results sorted by distance and quality.
        
        Args:
            coords: (x, y) coordinates
            max_distance: Maximum distance to consider a point as neighbor
            
        Returns:
            List of (distance, quality, parameters) tuples for neighboring points
        """
        neighbors = []
        x, y = coords
        
        for (ref_x, ref_y), params in self.fit_results.items():
            distance = np.sqrt((x - ref_x)**2 + (y - ref_y)**2)
            if distance <= max_distance:
                quality = self.fit_quality.get((ref_x, ref_y), 999.0)
                neighbors.append((distance, quality, params))
        
        # Sort by combined distance and quality score (30% distance, 70% quality)
        if neighbors:
            neighbors.sort(key=lambda n: n[0]*0.3 + n[1]*0.7)
        
        return neighbors
    
    def get_initial_params(self, coords: Tuple[float, float], raman_shift: np.ndarray, 
                         intensity: np.ndarray, default_params: Parameters) -> Parameters:
        """Get optimized initial parameters for a point based on neighbors and consensus.
        
        Args:
            coords: (x, y) coordinates
            raman_shift: Raman shift values for this point
            intensity: Intensity values for this point
            default_params: Default parameters to use as base
            
        Returns:
            Parameters object with optimized initial values
        """
        # Get neighbors
        x_values = sorted(set(x for (x, y) in self.fit_results.keys()))
        y_values = sorted(set(y for (x, y) in self.fit_results.keys()))
        
        if len(x_values) > 1 and len(y_values) > 1:
            x_step = x_values[1] - x_values[0]
            y_step = y_values[1] - y_values[0]
            neighbor_distance = max(x_step, y_step) * 1.5
        else:
            neighbor_distance = 2.0
            
        neighbors = self.get_neighbors(coords, neighbor_distance)
        
        # Start with a copy of the default parameters
        params = default_params.copy()
        
        # If we have consensus positions, use them
        if self.consensus_positions:
            self._apply_consensus_positions(params)
        
        # If we have neighbors, blend their parameters
        if neighbors:
            self._apply_neighbor_params(params, neighbors, raman_shift, intensity)
        
        return params
    
    def _apply_consensus_positions(self, params: Parameters):
        """Apply consensus peak positions to parameters.
        
        Args:
            params: Parameters to update
        """
        for peak_idx, position in self.consensus_positions.items():
            prefix = f'p{peak_idx+1}_'
            if f'{prefix}center' in params:
                params[f'{prefix}center'].value = position
                params[f'{prefix}center'].min = position - 10.0  # Allow small shifts
                params[f'{prefix}center'].max = position + 10.0
    
    def _apply_neighbor_params(self, params: Parameters, neighbors: list, 
                            raman_shift: np.ndarray, intensity: np.ndarray):
        """Apply blended parameters from neighbors.
        
        Args:
            params: Parameters to update
            neighbors: List of (distance, quality, params) tuples
            raman_shift: Raman shift values for this point
            intensity: Intensity values for this point
        """
        # Use top 3 neighbors for robustness
        top_neighbors = neighbors[:min(3, len(neighbors))]
        
        # Get intensity scaling factor
        current_max = np.max(intensity) - np.min(intensity)
        
        # For each peak, calculate weighted position from neighbors
        for i in range(self.num_peaks):
            prefix = f'p{i+1}_'
            
            # Skip if parameter doesn't exist
            if f'{prefix}center' not in params:
                continue
                
            # 1. Calculate weighted position
            position_values = []
            amplitude_values = []
            width_values = []
            weights = []
            
            for neighbor in top_neighbors:
                distance, quality, neighbor_params = neighbor
                
                if f'{prefix}center' in neighbor_params:
                    # Extract values
                    pos = neighbor_params[f'{prefix}center'].value
                    amp = neighbor_params[f'{prefix}amplitude'].value if f'{prefix}amplitude' in neighbor_params else 0.0
                    width = neighbor_params[f'{prefix}sigma'].value if f'{prefix}sigma' in neighbor_params else 5.0
                    
                    # Calculate weight based on distance and quality
                    weight = 1.0 / (distance + 0.1) * (1.0 / (quality + 0.1))
                    
                    # Store values and weight
                    position_values.append(pos)
                    amplitude_values.append(amp)
                    width_values.append(width)
                    weights.append(weight)
            
            # 2. Apply weighted values
            if position_values:
                weights_array = np.array(weights)
                weights_sum = np.sum(weights_array)
                
                if weights_sum > 0:
                    # Calculate weighted averages
                    weighted_pos = np.sum(np.array(position_values) * weights_array) / weights_sum
                    weighted_amp = np.sum(np.array(amplitude_values) * weights_array) / weights_sum
                    weighted_width = np.sum(np.array(width_values) * weights_array) / weights_sum
                    
                    # Apply position with constraints
                    # If we have consensus, use tighter constraints
                    if i in self.consensus_positions:
                        pos = self.consensus_positions[i]
                        pos_min = pos - 10.0
                        pos_max = pos + 10.0
                    else:
                        pos = weighted_pos
                        pos_min = pos - 15.0
                        pos_max = pos + 15.0
                    
                    # Ensure position is within spectrum range
                    min_shift = np.min(raman_shift)
                    max_shift = np.max(raman_shift)
                    pos_min = max(min_shift, pos_min)
                    pos_max = min(max_shift, pos_max)
                    
                    # Apply position constraints
                    params[f'{prefix}center'].value = pos
                    params[f'{prefix}center'].min = pos_min
                    params[f'{prefix}center'].max = pos_max
                    
                    # Apply amplitude with scaling
                    if f'{prefix}amplitude' in params:
                        # Scale by intensity
                        scaled_amp = weighted_amp * (current_max / max(1.0, np.mean(amplitude_values)))
                        params[f'{prefix}amplitude'].value = scaled_amp
                        params[f'{prefix}amplitude'].min = 0.0
                        params[f'{prefix}amplitude'].max = current_max * 3.0
                    
                    # Apply width constraints
                    if f'{prefix}sigma' in params:
                        params[f'{prefix}sigma'].value = max(0.1, weighted_width)
                        params[f'{prefix}sigma'].min = max(0.1, weighted_width * 0.5)
                        params[f'{prefix}sigma'].max = weighted_width * 2.0