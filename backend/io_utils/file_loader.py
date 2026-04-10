"""
File loader module for Raman spectroscopy data.

Provides functions to parse standard and Leuven format data files
into pandas DataFrames.
"""

import pandas as pd


def process_standard_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process standard format data from string content.

    Parses tab-separated data with four columns: x, y, Raman_shift, Intensity.
    Lines that do not contain exactly four tab-separated float values are
    silently skipped.

    Args:
        file_content: String content of the file.
        max_lines: Maximum number of lines to process (for very large files).

    Returns:
        pd.DataFrame with columns ['x', 'y', 'Raman_shift', 'Intensity'].

    Raises:
        ValueError: If no valid data could be parsed from the file.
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


def process_leuven_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process Leuven format data from string content.

    Parses data where positional information is encoded in "Frame ... Position"
    header lines, followed by wavelength/intensity pairs.  Each spectrum data
    line is expected to have at least two whitespace-separated float columns.

    Args:
        file_content: String content of the file.
        max_lines: Maximum number of lines to process (for very large files).

    Returns:
        pd.DataFrame with columns ['x', 'y', 'Raman_shift', 'Intensity'].
    """
    data = []
    current_position = None

    for line in file_content.split('\n'):
        if "Frame" in line:
            position_str = line.split("Position")[1]
            parts = position_str.replace(":", "").replace(" ", "").replace("(", "").replace(")", "").strip().split(';')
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
