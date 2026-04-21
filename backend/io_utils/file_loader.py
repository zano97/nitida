"""
File loader module for Raman spectroscopy data.

Provides functions to parse standard and Leuven format data files
into pandas DataFrames.
"""

from typing import Tuple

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


def _detect_separator(line: str) -> str:
    """Detect the column separator for a data line.

    Tries tab first, then comma, then falls back to whitespace.
    """
    if '\t' in line:
        return '\t'
    if ',' in line:
        return ','
    return None  # whitespace splitting (str.split() with no arg)


def _split_line(line: str, sep) -> list:
    """Split a line using the detected separator."""
    if sep is None:
        return line.strip().split()
    return [v.strip() for v in line.strip().split(sep)]


def _try_parse_floats(parts: list) -> list:
    """Try to convert a list of strings to floats. Returns empty list on failure."""
    try:
        return [float(v) for v in parts]
    except (ValueError, TypeError):
        return []


def process_custom_format(file_content: str, max_lines=None) -> Tuple[pd.DataFrame, str]:
    """Auto-detect and parse spectra from various column formats.

    Supports:
      - 2-column files (Raman_shift, Intensity): single spectrum or
        multi-block (blank-line separated) collection.
      - 3-column files (spectrum_index, Raman_shift, Intensity): indexed
        spectrum collection.
      - 4-column files: delegates to ``process_standard_format``.

    Separator auto-detection: tab > comma > whitespace.

    Args:
        file_content: String content of the file.
        max_lines: Maximum number of lines to process.

    Returns:
        Tuple of (DataFrame with columns ['x', 'y', 'Raman_shift', 'Intensity'],
                  data_mode str: "single", "collection", or "map").

    Raises:
        ValueError: If no valid data could be parsed.
    """
    raw_lines = file_content.split('\n')
    if max_lines and len(raw_lines) > max_lines:
        raw_lines = raw_lines[:max_lines]

    # ---- First pass: find first valid data line to detect format ----
    sep = None
    num_cols = 0
    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        sep = _detect_separator(stripped)
        parts = _split_line(stripped, sep)
        vals = _try_parse_floats(parts)
        if vals:
            num_cols = len(vals)
            break

    if num_cols == 0:
        raise ValueError(
            "No valid data could be parsed from the file. "
            "Expected 2, 3, or 4 numeric columns."
        )

    # ---- 4 columns: delegate to standard parser ----
    if num_cols >= 4:
        return process_standard_format(file_content, max_lines), "map"

    # ---- 3 columns: indexed spectra (index, Raman_shift, Intensity) ----
    if num_cols == 3:
        rows = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                continue
            parts = _split_line(stripped, sep)
            vals = _try_parse_floats(parts)
            if len(vals) >= 3:
                rows.append(vals[:3])

        if not rows:
            raise ValueError("No valid 3-column data found.")

        # Group by first column (spectrum index) and assign ordinal x
        temp = pd.DataFrame(rows, columns=['_idx', 'Raman_shift', 'Intensity'])
        unique_indices = temp['_idx'].unique()
        idx_to_ordinal = {v: i for i, v in enumerate(sorted(unique_indices))}
        temp['x'] = temp['_idx'].map(idx_to_ordinal).astype(float)
        temp['y'] = 0.0
        df = temp[['x', 'y', 'Raman_shift', 'Intensity']].copy()
        data_mode = "single" if len(unique_indices) == 1 else "collection"
        return df, data_mode

    # ---- 2 columns: single spectrum or multi-block collection ----
    # Parse into blocks separated by blank lines
    blocks = []  # list of list-of-rows
    current_block = []

    for line in raw_lines:
        stripped = line.strip()
        if stripped.startswith('#'):
            continue  # Skip comment lines without breaking blocks
        if not stripped:
            # Blank line: finalize current block if non-empty
            if current_block:
                blocks.append(current_block)
                current_block = []
            continue
        parts = _split_line(stripped, sep)
        vals = _try_parse_floats(parts)
        if len(vals) >= 2:
            current_block.append(vals[:2])
        # Skip non-numeric lines (headers)

    # Don't forget the last block if file doesn't end with a blank line
    if current_block:
        blocks.append(current_block)

    if not blocks:
        raise ValueError(
            "No valid data could be parsed from the file. "
            "Expected 2 numeric columns (Raman_shift, Intensity)."
        )

    data = []
    for block_idx, block in enumerate(blocks):
        x = float(block_idx)
        for raman_shift, intensity in block:
            data.append([x, 0.0, raman_shift, intensity])

    df = pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])
    data_mode = "single" if len(blocks) == 1 else "collection"
    return df, data_mode

def detect_format(file_content: str, sample_lines: int = 200) -> str:
    """Heuristically detect the Raman data file format.

    Inspects the first ``sample_lines`` non-empty lines and returns one of
    ``"Leuven"``, ``"Standard"``, or ``"Custom"``.

    Detection rules:
      - Any line containing ``Frame`` + ``Position`` → ``"Leuven"``.
      - First numeric data line has exactly 4 tab-separated float columns
        → ``"Standard"`` (the fast path; avoids the custom parser's overhead).
      - Otherwise → ``"Custom"`` (covers 2-col single/collection, 3-col
        indexed, comma- or whitespace-separated files).
    """
    scanned = 0
    first_data_line = None
    for raw in file_content.split('\n'):
        if scanned >= sample_lines:
            break
        stripped = raw.strip()
        if not stripped:
            continue
        scanned += 1
        if "Frame" in raw and "Position" in raw:
            return "Leuven"
        if first_data_line is None and not stripped.startswith('#'):
            parts = stripped.split('\t')
            if len(parts) == 4:
                try:
                    [float(v) for v in parts]
                    first_data_line = "standard"
                    continue
                except ValueError:
                    pass
            first_data_line = "custom"

    if first_data_line == "standard":
        return "Standard"
    return "Custom"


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
