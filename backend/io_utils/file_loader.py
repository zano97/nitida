"""
File loader module for Raman spectroscopy data.

Provides functions to parse standard, Leuven, custom (2/3/4-column) and
Renishaw "frame series" text exports into pandas DataFrames.
"""

import math
import re
from collections import Counter
from typing import Tuple

import numpy as np
import pandas as pd

# Label returned by ``detect_format`` for coordinate-less "Frame N" exports.
FRAME_SERIES_FORMAT = "FrameSeries"

# A bare frame header: "Frame 1", "Frame,1" (Excel splits the header into two
# cells), "Frame<TAB>1", "Frame;1", "frame 12 ,," (Excel pads with delimiters),
# optionally quoted. Up to three leading non-ASCII characters are tolerated so
# a UTF-8 BOM survives whatever the platform decoded it to (U+FEFF under a
# UTF-8 locale, three Latin-1 characters under the Windows cp1252 locale, ...).
# Anything after the number -- e.g. Leuven's "Frame 1 Position: (0; 1)" --
# makes it NOT match.
FRAME_HEADER_RE = re.compile(
    r'^[^\x00-\x7f]{0,3}\s*"?\s*frame\s*"?[ \t,;:]*"?\s*(\d+)\s*"?[\s,;]*$',
    re.IGNORECASE,
)

# "590,202" -- a number written with a decimal comma (European locale export).
_DECIMAL_COMMA_TOKEN_RE = re.compile(r'^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$')

# Same header, but WITHOUT the "nothing after the number" rule: it also matches
# "Frame;1;(Position:;-25" (a WiRE CSV re-save carrying the stage coordinate)
# and Leuven's "Frame 1 (Position: 3; 7)". Only ``_frame_header`` uses it --
# FRAME_HEADER_RE stays the strict "bare header" test it has always been.
FRAME_ANY_RE = re.compile(
    r'^[^\x00-\x7f]{0,3}\s*"?\s*\(?\s*frame\s*"?[ \t,;:]*"?\s*(\d+)\s*"?(.*)$',
    re.IGNORECASE,
)
# Everything that can sit between two coordinates of a "Position" tail.
# NOT the comma: with a ';' delimiter the comma is the decimal mark.
_POS_SPLIT = re.compile(r'[;\s()\[\]:=]+')


def _frame_header(line: str):
    """``(frame_id, coordinates)`` for any frame header, else ``None``.

    ``coordinates`` is ``[]`` for a bare "Frame N", ``[x]`` for the WiRE CSV
    re-save that kept a single stage coordinate ("Frame;1;(Position:;-25" --
    the opening paren is never closed, the export clipped every line to four
    fields) and ``[x, y]`` / ``[x, y, z]`` for a Leuven header.

    Anything after the number that is not a "Position" tail (a comment, a
    second number) means the line is NOT a header, so junk cannot silently
    start a new frame.
    """
    m = FRAME_ANY_RE.match(line.strip())
    if not m:
        return None
    frame_id, rest = int(m.group(1)), m.group(2)
    if not rest.strip(' \t,;:"()'):
        return frame_id, []
    k = rest.lower().find('position')
    if k < 0:
        return None
    tail = rest[k + len('position'):]
    tokens = [t for t in _POS_SPLIT.split(tail) if t]
    if ';' not in tail:
        # No ';' in the tail: the comma can only be a delimiter here.
        tokens = [u for t in tokens for u in t.split(',') if u]
    coords = []
    for token in tokens:
        token = token.strip('"\'')
        if _is_number(token):
            coords.append(float(token))
        elif _DECIMAL_COMMA_TOKEN_RE.match(token):
            coords.append(float(token.replace(',', '.')))
        else:
            break  # a trailing word ends the coordinates, it is not one
    return frame_id, coords


# Frame-series layout override (API: ``frame_layout`` / ``frame_map_width``).
FRAME_LAYOUTS = ("auto", "collection", "map")
# "auto" only turns a perfect-square frame count into a map from 4 x 4 up:
# 4 or 9 frames are far more often a short series than a 2x2 / 3x3 map.
AUTO_MAP_MIN_SIDE = 4
# Numeric rows inspected to tell the row dialect (delimiter, decimal mark).
_DIALECT_SAMPLE_ROWS = 50


def normalize_frame_options(layout="auto", map_width=None):
    """Validate the frame-series layout override.

    Returns ``(layout, map_width)`` with ``layout`` one of ``FRAME_LAYOUTS``
    (case-insensitive, ``None`` / ``""`` → ``"auto"``) and ``map_width`` an
    ``int >= 1`` or ``None``.

    Raises:
        ValueError: unknown layout, or a width that is not an integer >= 1.
    """
    key = "auto" if layout is None else str(layout).strip().lower() or "auto"
    if key not in FRAME_LAYOUTS:
        raise ValueError(
            f"Unknown frame layout {layout!r}: use 'auto', 'collection' or 'map'."
        )
    width = None
    if map_width is not None and str(map_width).strip() != "":
        try:
            if isinstance(map_width, bool):
                raise ValueError
            if isinstance(map_width, float):
                if not map_width.is_integer():
                    raise ValueError
                width = int(map_width)
            else:
                width = int(str(map_width).strip())
        except (TypeError, ValueError):
            width = 0
        if width < 1:
            raise ValueError(
                f"Invalid map width {map_width!r}: the map width is the number "
                f"of frames (pixels) per map row and must be a whole number >= 1."
            )
    return key, width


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
        row = _first_data_row(lines)
        if not row:
            raise ValueError(
                "The file has no data rows: every line is empty or a comment."
            )
        raise ValueError(
            f"No rows with 4 tab-separated numbers found. The Standard format "
            f"is x, y, Raman shift, intensity separated by TAB characters, but "
            f"the first non-comment line is {_quote_row(row)}, which uses "
            f"{_separator_name(row)}. Load the file with format 'Auto': it "
            f"detects semicolon and comma exports, and Renishaw 'Frame N' "
            f"series."
        )

    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])


def _detect_separator(line: str) -> str:
    """Detect the column separator for a data line.

    Tries tab first, then semicolon, then comma, then falls back to
    whitespace. The semicolon has to come BEFORE the comma: a European CSV
    writes "1133,198;2373", so its commas are decimal marks, never
    delimiters -- while a US CSV contains no ';' at all.
    """
    if '\t' in line:
        return '\t'
    if ';' in line:
        return ';'
    if ',' in line:
        return ','
    return None  # whitespace splitting (str.split() with no arg)


def _split_line(line: str, sep) -> list:
    """Split a line using the detected separator.

    Trailing empty fields are dropped: WiRE and Excel pad every row of a
    4-column sheet ("1133.198;2373;;"). An INTERIOR empty field is a real
    hole in the row and is kept, so a malformed row still fails to parse
    instead of silently losing a column.

    With a ';' delimiter a comma inside a field can only be the decimal mark
    ("1133,198;2373"), so it is normalised here. With any other delimiter the
    comma is left alone -- turning it into a dot would change the meaning of
    every comma-separated file that parses correctly today.
    """
    if sep is None:
        return line.strip().split()
    parts = [v.strip() for v in line.strip().split(sep)]
    while parts and parts[-1] == '':
        parts.pop()
    if sep == ';':
        parts = [p.replace(',', '.') for p in parts]
    return parts


def _first_data_row(lines) -> str:
    """First line that is neither blank nor a comment ("" when there is none).

    Only used to build error messages: quoting the row the parser choked on
    is the difference between "check the file format" and a user who can see
    that their file is semicolon-separated.
    """
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith('#'):
            return stripped
    return ""


def _quote_row(row: str, limit: int = 80) -> str:
    """The row, quoted and truncated, for an error message."""
    row = row.strip()
    return repr(row if len(row) <= limit else row[:limit] + '…')


def _separator_name(row: str) -> str:
    """Plain-English name of the separator ``row`` appears to use."""
    return {'\t': 'tabs', ';': 'semicolons', ',': 'commas'}.get(
        _detect_separator(row), 'spaces'
    )


def _try_parse_floats(parts: list) -> list:
    """Try to convert a list of strings to floats. Returns empty list on failure."""
    try:
        return [float(v) for v in parts]
    except (ValueError, TypeError):
        return []


def data_mode_from_coordinates(df: pd.DataFrame) -> str:
    """``data_mode`` for a long ``x, y, Raman_shift, Intensity`` frame.

    One pixel is a ``"single"`` spectrum; everything else stays a ``"map"``.

    The text parsers used to answer ``"map"`` for every file they touched, so
    a single spectrum was rendered as one giant square heatmap with
    -0.5 … 0.5 µm axes and the Map step stayed enabled on data that cannot be
    mapped. Only that one-pixel case is corrected here.

    Deliberately NOT the vendor rule: ``binary_loader._normalize_map`` also
    degrades a single row or column of pixels to a ``"collection"``, but the
    text path has always called a 1xN line scan a map, and the Map page has no
    line-scan view to fall back to -- ``MapPage`` renders a dead-end
    "Map analysis not available" for any mode that is not ``"map"`` and the
    sidebar disables the step. Borrowing the vendor rule here would take a
    working page away from every line-scan user, which is a far bigger change
    than the loading bug this release fixes.
    """
    if df is None or df.empty:
        return "single"
    if df['x'].nunique() <= 1 and df['y'].nunique() <= 1:
        return "single"
    return "map"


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
        row = _first_data_row(raw_lines)
        if not row:
            raise ValueError(
                "The file has no data rows: every line is empty or a comment."
            )
        raise ValueError(
            f"No numeric data columns found. Tried tab, semicolon, comma and "
            f"whitespace separators; the first non-comment line is "
            f"{_quote_row(row)}. "
            f"Expected 2 columns (Raman shift, intensity), 3 (index, shift, "
            f"intensity) or 4 (x, y, shift, intensity). If the numbers use a "
            f"decimal comma, re-export with a decimal point, or load the file "
            f"with format 'Auto'."
        )

    # ---- 4 columns: delegate to standard parser ----
    if num_cols >= 4:
        df = process_standard_format(file_content, max_lines)
        return df, data_mode_from_coordinates(df)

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
        elif current_block and _frame_header(stripped) is not None:
            # A "Frame N" header -- bare or carrying a stage position --
            # starts a new spectrum even when the export has no blank line
            # between frames (otherwise every frame would be merged into ONE
            # giant spectrum).
            blocks.append(current_block)
            current_block = []
        # Skip other non-numeric lines (headers)

    # Don't forget the last block if file doesn't end with a blank line
    if current_block:
        blocks.append(current_block)

    if not blocks:
        row = _first_data_row(raw_lines)
        raise ValueError(
            f"No 2-column (Raman shift, intensity) data found: every line was "
            f"a header or a comment. The first line is {_quote_row(row)}, "
            f"split on {_separator_name(row)}. Load the file with format "
            f"'Auto' if it is a Renishaw 'Frame N' export."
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
    ``"Leuven"``, ``"FrameSeries"``, ``"Standard"``, or ``"Custom"``.

    Detection rules:
      - A frame header carrying at least TWO numeric coordinates after
        ``Position`` → ``"Leuven"`` (that parser needs an x AND a y). A
        header with one coordinate or none is a frame series: the WiRE CSV
        re-save "Frame;1;(Position:;-25" only kept the stage x.
      - A ``Frame N`` header comes before any numeric row AND the first
        numeric row after it has exactly 2 columns → ``"FrameSeries"``
        (coordinate-less Renishaw WiRE map/series export, see
        ``process_frame_series``). The column count is taken with the row
        dialect of a SAMPLE of rows (see ``_frame_rows_dialect``), so
        "590,202 820" is 2 columns, not 3. 3/4-column data under frame
        headers keeps the legacy ``"Custom"`` behaviour.
      - First numeric data line has exactly 4 tab-separated float columns
        → ``"Standard"`` (the fast path; avoids the custom parser's overhead).
      - Otherwise → ``"Custom"`` (covers 2-col single/collection, 3-col
        indexed, comma- or whitespace-separated files).
    """
    scanned = 0
    first_data_line = None
    # None = undecided, "header" = a bare frame header came first, "no" =
    # numeric data came before any header (not a frame series).
    frame_state = None
    frame_rows = []  # numeric rows under the header(s): they give the dialect
    for raw in file_content.split('\n'):
        if scanned >= sample_lines:
            break
        stripped = raw.strip()
        if not stripped:
            continue
        scanned += 1
        header = _frame_header(stripped)
        if header is not None and len(header[1]) >= 2:
            return "Leuven"
        if (frame_state in (None, "header") and not stripped.startswith('#')
                and len(frame_rows) < _DIALECT_SAMPLE_ROWS):
            if header is not None:
                frame_state = "header"
            elif _parse_frame_row(stripped, *_frame_row_dialect(stripped)):
                # Numeric row. Title / column-name lines never decide.
                if frame_state is None:
                    frame_state = "no"  # data before any frame header
                else:
                    frame_rows.append(stripped)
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

    if frame_state == "header" and frame_rows:
        # The first numeric row decides: it sits under a frame header and must
        # be a (Raman_shift, Intensity) pair in the dialect of the sampled rows.
        first = _parse_frame_row(frame_rows[0], *_frame_rows_dialect(frame_rows))
        if len(first) == 2:
            return FRAME_SERIES_FORMAT
    if first_data_line == "standard":
        return "Standard"
    return "Custom"


# ---------------------------------------------------------------------------
# Renishaw WiRE "frame series" text export (coordinate-less map / series)
# ---------------------------------------------------------------------------
#
#   Frame 1
#   590.202 820.5
#   594.390 829
#   ...
#   Frame 2
#   590.202 815
#   ...
#
# Every "Frame N" header is followed by one spectrum of (Raman_shift,
# Intensity) rows. There are NO stage coordinates, so the pixel layout has to
# be inferred -- a perfect-square frame count from 4 x 4 up (441 = 21 x 21) is
# laid out as a row-major square map, anything else becomes a spectrum
# collection -- or chosen by the user (layout / map_width override, e.g. a
# 9-wide 9 x 49 map).

def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _frame_rows_dialect(rows):
    """Return ``(delimiter, decimal_comma)`` for a SAMPLE of data rows.

    ``delimiter`` is ``','``, ``';'`` or ``None`` (any whitespace, tabs
    included). ``decimal_comma`` is True when numbers are written "590,202".

    One row is not enough: in "590,202 820" (decimal-comma shift, integer
    intensity) the comma could be a delimiter, and a first row "590;820"
    says nothing about the decimal mark of the rows below it. Rules:

      - any ``;``            → semicolon-delimited; a comma anywhere in the
        sample is then the decimal mark ("590,202;820,5");
      - no comma at all      → whitespace / tab separated, decimal point;
      - commas, no ``;``     → every row with a comma votes. A row whose
        whitespace-separated tokens (2 or more) are all plain numbers or
        decimal-comma numbers ("590,202 820", "590,202\t820,5") votes for
        whitespace + decimal comma; a row that only makes sense split on
        commas ("590.202,820.5", "590.202, 820.5") votes for the comma
        delimiter; a lone "590,202" is ambiguous and does not vote. Ties
        and no votes → comma-delimited (the historical answer).
    """
    rows = [r.strip() for r in rows]
    if any(';' in r for r in rows):
        return ';', any(',' in r for r in rows)
    whitespace_votes = comma_votes = 0
    for r in rows:
        if ',' not in r:
            continue
        tokens = r.split()
        if not all(_DECIMAL_COMMA_TOKEN_RE.match(t) or _is_number(t) for t in tokens):
            comma_votes += 1
        elif len(tokens) >= 2:
            whitespace_votes += 1
    if whitespace_votes > comma_votes:
        return None, True
    if whitespace_votes or comma_votes or any(',' in r for r in rows):
        return ',', False
    return None, False


def _frame_row_dialect(row: str):
    """``_frame_rows_dialect`` of ONE row: good enough to tell whether a line
    is numeric at all, NOT to choose the dialect of a whole file."""
    return _frame_rows_dialect((row,))


def _parse_frame_row(row: str, delim, decimal_comma: bool) -> list:
    """Parse one data row to floats ([] when it is not purely numeric)."""
    s = row.strip()
    if decimal_comma:
        s = s.replace(',', '.')
    if delim:
        s = s.replace(delim, ' ')  # also swallows Excel's trailing delimiters
    return _try_parse_floats(s.split())


def _parse_frame_block(block: list, delim, decimal_comma: bool) -> np.ndarray:
    """Parse the lines of ONE frame into an ``(n, 2)`` float64 array.

    Fast path: numpy's C text reader on the whole block. If the block holds
    anything it cannot digest (column titles, a one-column row, ...), fall
    back to the tolerant per-line parser, which -- like the legacy custom
    parser -- keeps the first two floats of every numeric row and skips the
    rest.
    """
    if not any(line and not line.isspace() for line in block):
        return np.empty((0, 2), dtype=np.float64)
    if delim or decimal_comma:
        text = '\n'.join(block)
        if decimal_comma:
            text = text.replace(',', '.')
        if delim:
            text = text.replace(delim, ' ')
        block = text.split('\n')
    try:
        return np.loadtxt(block, dtype=np.float64, comments='#',
                          usecols=(0, 1), ndmin=2)
    except (ValueError, IndexError):
        pass
    rows = []
    for line in block:
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        vals = _try_parse_floats(s.split())
        if len(vals) >= 2:
            rows.append(vals[:2])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 2)


def is_frame_series(file_content: str, sample_lines: int = 200) -> bool:
    """True when ``file_content`` looks like a bare "Frame N" series export."""
    return detect_format(file_content, sample_lines) == FRAME_SERIES_FORMAT


def _divisors(m: int) -> list:
    small = [d for d in range(1, math.isqrt(m) + 1) if m % d == 0]
    return sorted(set(small + [m // d for d in small]))


def _fitting_widths_hint(m: int) -> str:
    """Sentence listing the map widths a series of ``m`` frames allows."""
    widths = [d for d in _divisors(m) if 1 < d < m]
    if not widths:
        return (
            f"{m} frames cannot form a rectangular map at all (only a single "
            f"line of {m} pixels, width 1 or {m})"
        )
    shown = ", ".join(str(d) for d in widths[:24])
    if len(widths) > 24:
        shown += ", …"
    return f"Map widths that divide {m} frames evenly: {shown}"


# Why a positioned series still came back as a collection. Shown in the
# label (and recorded in meta["position_grid_rejected"]) so the user is told
# WHY there is no map instead of wondering where it went.
_POSITION_REJECTED_NOTE = {
    "single_position": "every frame reports the same stage position, so the "
                       "file carries no map grid",
    "never_repeats": "the {m} stage positions never repeat, so this is a line "
                     "scan and not a map",
    "incomplete_last_row": "{w} stage positions do not divide {m} frames "
                           "evenly, so the last map row would be incomplete",
    "duplicate_in_row": "a stage position is repeated inside one map row, so "
                        "the frames do not form a clean grid",
}


def _grid_from_frame_positions(frame_pos: list, m: int):
    """Grid columns proved by the repeating stage position of every frame.

    Returns ``(column_index_per_frame, width, centers, rejected)``. The
    column index is ``None`` whenever the positions cannot PROVE a grid, and
    ``rejected`` then names the reason (``None`` when the file simply has no
    usable positions). Degrading is always better than inventing a wrong
    grid: the caller falls back to the square-frame-count rule.

    The column index is the position's RANK, not ``i % width``, so a
    serpentine (boustrophedon) scan lands each frame under its own stage
    position and the x axis always ascends with the real position.
    """
    if m < 4 or not frame_pos or any(len(p) != 1 for p in frame_pos):
        return None, 0, [], None
    # Same gap-clustering the vendor map readers use: stage jitter
    # (-8.333333333 vs -8.3333334) is tiny next to the real step.
    from io_utils.binary_loader import _cluster_axis

    ci, centers = _cluster_axis(np.asarray([p[0] for p in frame_pos], dtype=float))
    width = len(centers)
    if width < 2:
        # One distinct position carries no layout information at all.
        return None, width, centers, "single_position"
    if width >= m:
        return None, width, centers, "never_repeats"   # a line scan
    if m % width:
        return None, width, centers, "incomplete_last_row"
    ci = [int(v) for v in ci]
    for row in range(m // width):
        if sorted(ci[row * width:(row + 1) * width]) != list(range(width)):
            return None, width, centers, "duplicate_in_row"
    return ci, width, centers, None


def process_frame_series(
    file_content: str, max_lines=None, layout="auto", map_width=None,
) -> Tuple[pd.DataFrame, str, str, dict]:
    """Parse a coordinate-less "Frame N" series (Renishaw WiRE text export).

    Works for the ``.txt`` export (space/tab separated) and for ``.csv``
    re-saves (comma or semicolon separated, header possibly split by Excel
    into ``Frame,1``), with LF / CRLF / CR line endings and an optional BOM.

    Some exports keep ONE stage coordinate per frame
    ("Frame;1;(Position:;-25"); most keep none. The pixel layout is taken
    from those positions when they prove a grid, otherwise inferred from the
    frame count or chosen by the user (frames are always in FILE order):

      - 1 frame → ``"single"`` (``layout="map"`` is an error);
      - a repeating cycle of stage positions (``W`` distinct values, each
        appearing once per block of ``W`` frames, ``W`` dividing the frame
        count) → ``"map"``, ``W`` columns × ``count / W`` rows, ``x`` = the
        rank of the frame's position, ``y = i // W``. This wins over the
        square-count guess, which would call an 8-position, 16-frame series
        a 4×4 map. Positions that cannot prove a grid never invent one: the
        series falls back to the rules below (see
        ``_grid_from_frame_positions``);
      - ``layout="auto"`` (default): frames of equal length AND a
        perfect-square frame count with side >= 4 (16, 25, ... 441 = 21x21)
        → ``"map"``, row-major pixel indices ``x = i % side``,
        ``y = i // side`` (same convention as the vendor map readers,
        pivot-safe). Anything else -- non-square count, fewer than 16 frames,
        frames of different lengths, series truncated by ``max_lines`` --
        → ``"collection"`` (``x = i``, ``y = 0``). Never raises for ragged
        frames.
      - ``layout="collection"``: always a collection.
      - ``layout="map"``: frames must share one length. With
        ``map_width=W`` the frame count must be a multiple of ``W`` →
        ``W`` columns x ``count / W`` rows, ``x = i % W``, ``y = i // W``;
        without a width the count must be a perfect square (side >= 2).

    ``map_width`` is only used with ``layout="map"``.

    Args:
        file_content: String content of the file.
        max_lines: Maximum number of lines to process. A frame cut in half by
            the limit is dropped. The real grid width can no longer be
            inferred, so "auto" gives a collection and "map" needs an
            explicit ``map_width``.
        layout: ``"auto"``, ``"collection"`` or ``"map"``.
        map_width: frames per map row (int >= 1) for ``layout="map"``.

    Returns:
        ``(DataFrame ['x','y','Raman_shift','Intensity'], data_mode, label,
        metadata)``. The label states the outcome, e.g.
        ``"Renishaw frame series (text, 21×21 map)"`` or
        ``"Renishaw frame series (text, 30 spectra, collection)"``.

    Raises:
        ValueError: invalid options, no frame headers / no numeric data, or a
            ``"map"`` request the frames cannot satisfy (always with an
            actionable message: frame count and the widths that fit).
    """
    # Lazy import: shares the vendor-map invariants (non-finite rows dropped,
    # canonical dtypes, RAM guard) without a module-level dependency.
    from io_utils.binary_loader import _finite_frame, _guard_rows

    layout, map_width = normalize_frame_options(layout, map_width)

    # `open(..., 'r')` already gives '\n' only; be safe for direct callers.
    if '\r' in file_content:
        file_content = file_content.replace('\r\n', '\n').replace('\r', '\n')

    lines = file_content.split('\n')
    truncated = False
    if max_lines and len(lines) > max_lines:
        truncated = any(line.strip() for line in lines[max_lines:])
        lines = lines[:max_lines]

    # ---- locate the frame headers --------------------------------------
    # Numeric rows never contain the letter "m" ("nan"/"inf"/"e" included),
    # so this C-speed substring test spares ~all lines the regex.
    hdr_idx = []
    frame_ids = []
    frame_pos = []  # stage coordinates of each header ([] when it is bare)
    for i, line in enumerate(lines):
        if 'm' in line or 'M' in line:
            header = _frame_header(line)
            if header is not None:
                hdr_idx.append(i)
                frame_ids.append(header[0])
                frame_pos.append(header[1])
    if not hdr_idx:
        raise ValueError(
            "No 'Frame N' header lines found: this is not a frame-series "
            "text export."
        )
    # Only titles / comments may precede the first header (auto-detection
    # guarantees it; this guards a forced "FrameSeries" load): numeric rows
    # there would belong to no frame and must not vanish silently.
    for line in lines[:hdr_idx[0]]:
        s = line.strip()
        if s and not s.startswith('#') and _parse_frame_row(s, *_frame_row_dialect(s)):
            raise ValueError(
                "Data rows found before the first 'Frame N' header: this is "
                "not a frame-series text export."
            )

    # ---- row dialect from a SAMPLE of numeric rows ---------------------
    # (one row cannot tell "590,202 820" from a comma-delimited row)
    header_lines = set(hdr_idx)
    sample = []
    for i in range(hdr_idx[0] + 1, len(lines)):
        s = lines[i].strip()
        if not s or s.startswith('#') or i in header_lines:
            continue
        if _parse_frame_row(s, *_frame_row_dialect(s)):
            sample.append(s)
            if len(sample) >= _DIALECT_SAMPLE_ROWS:
                break
    if not sample:
        raise ValueError(
            "No numeric data found under the 'Frame N' headers. Expected rows "
            "of two numbers (Raman shift, intensity)."
        )
    delim, decimal_comma = _frame_rows_dialect(sample)

    # ---- parse every frame ---------------------------------------------
    bounds = hdr_idx + [len(lines)]
    blocks = []
    for k in range(len(hdr_idx)):
        blocks.append(
            _parse_frame_block(lines[bounds[k] + 1:bounds[k + 1]], delim, decimal_comma)
        )
        if k == 0:
            # Refuse RAM-killing series before parsing them, not after.
            _guard_rows(len(hdr_idx), len(blocks[0]))

    # A frame cut in half by max_lines is not a real frame: drop it.
    if truncated and len(blocks) > 1 and len(blocks[-1]) != len(blocks[0]):
        blocks.pop()
        frame_ids.pop()
        frame_pos.pop()

    counts = [len(b) for b in blocks]
    if not any(counts):
        raise ValueError(
            "No numeric data found under the 'Frame N' headers. Expected rows "
            "of two numbers (Raman shift, intensity)."
        )
    # n = the usual frame length; frames that differ from it are "odd".
    n = Counter(c for c in counts if c).most_common(1)[0][0]
    odd = [k for k, c in enumerate(counts) if c != n]
    ragged = bool(odd)
    if ragged and layout == "map":
        shown = ", ".join(
            f"frame {frame_ids[k]} has {counts[k]}" for k in odd[:5]
        )
        more = f" (+{len(odd) - 5} more)" if len(odd) > 5 else ""
        raise ValueError(
            f"Frame series with frames of different lengths: expected {n} "
            f"points per frame, but {shown}{more}. A map needs every frame "
            f"on the same spectral axis. The file looks truncated or edited: "
            f"re-export it from WiRE or remove the incomplete frame(s), or "
            f"load it as a collection (frame layout: Collection)."
        )
    empty_dropped = 0
    if ragged:
        # Collection of spectra with their own lengths (what v2.1.1 did with
        # these files). Frames without any data row are not spectra.
        keep = [k for k, c in enumerate(counts) if c]
        empty_dropped = len(counts) - len(keep)
        blocks = [blocks[k] for k in keep]
        frame_ids = [frame_ids[k] for k in keep]
        frame_pos = [frame_pos[k] for k in keep]
        counts = [counts[k] for k in keep]

    m = len(blocks)
    if max(counts) < 2:
        raise ValueError(
            "Frame series with fewer than 2 data points per frame: nothing "
            "to analyse."
        )
    _guard_rows(m, max(counts))

    data = np.concatenate(blocks, axis=0)  # (sum(counts), 2), file order
    reps = np.asarray(counts)
    idx = np.arange(m, dtype=np.float64)
    zeros = np.zeros(len(data))
    side = math.isqrt(m)
    is_square = side * side == m
    limit_note = (
        f" (only the first {m} complete frames were read because of the "
        f"max-lines limit)" if truncated else ""
    )

    # The stage position in the headers beats the square-count guess: 16
    # frames at 8 positions are an 8×2 map, which the square rule would call
    # 4×4. A truncated or ragged series cannot be trusted to still show the
    # whole cycle, so it keeps the old behaviour.
    pos_ci, pos_width, pos_centers, pos_rejected = (
        _grid_from_frame_positions(frame_pos, m)
        if not ragged and not truncated else (None, 0, [], None)
    )

    grid = None  # [rows, columns]
    if m == 1:
        if layout == "map":
            raise ValueError(
                "This file holds a single frame (1 spectrum): it cannot be "
                "laid out as a map. Load it with frame layout 'Auto'."
            )
        mode, how = "single", "single"
    elif layout == "map":
        if map_width is not None:
            if pos_ci is not None and pos_width != map_width:
                raise ValueError(
                    f"The frame positions stored in the file show {pos_width} "
                    f"pixels per map row, but the requested map width is "
                    f"{map_width}. Leave the map width empty to use the "
                    f"positions from the file, or set it to {pos_width}."
                )
            if m % map_width:
                raise ValueError(
                    f"Cannot arrange {m} frames into a map {map_width} pixels "
                    f"wide: {m} is not a multiple of {map_width}{limit_note}. "
                    f"{_fitting_widths_hint(m)}. Use one of them as the map "
                    f"width, or load the file as a collection."
                )
            mode, how, grid = "map", "row_major_user_width", [m // map_width, map_width]
        elif truncated:
            raise ValueError(
                f"The series was cut by the max-lines limit{limit_note}, so "
                f"the map width cannot be inferred from the frame count. Set "
                f"the map width (frames per map row) explicitly, or remove "
                f"the max-lines limit."
            )
        elif pos_ci is not None:
            mode, how, grid = "map", "positions_row_major", [m // pos_width, pos_width]
        elif is_square and side >= 2:
            mode, how, grid = "map", "square_row_major_forced", [side, side]
        else:
            raise ValueError(
                f"Cannot arrange {m} frames into a square map: {m} is not a "
                f"perfect square. Set the map width (frames per map row). "
                f"{_fitting_widths_hint(m)}. Or load the file as a collection."
            )
    elif layout == "auto" and pos_ci is not None:
        mode, how, grid = "map", "positions_row_major", [m // pos_width, pos_width]
    elif (layout == "auto" and not ragged and not truncated
          and is_square and side >= AUTO_MAP_MIN_SIDE):
        mode, how, grid = "map", "square_row_major_assumed", [side, side]
    else:
        mode, how = "collection", "collection"

    if mode == "map":
        width = grid[1]
        if how == "positions_row_major":
            # x = the rank of the frame's own stage position, so a
            # right-to-left return sweep still lands in the right column.
            x = np.repeat(np.asarray(pos_ci, dtype=np.float64), reps)
            label = (
                f"Renishaw frame series (text, {width}×{grid[0]} map from "
                f"frame positions)"
            )
        else:
            x = np.repeat(idx % width, reps)
            label = f"Renishaw frame series (text, {width}×{grid[0]} map)"
        y = np.repeat(idx // width, reps)
    elif mode == "collection":
        x, y = np.repeat(idx, reps), zeros
        # A positioned file that still came back as a collection says why, so
        # the user is not left wondering where the map went.
        why = (
            " — " + _POSITION_REJECTED_NOTE[pos_rejected].format(w=pos_width, m=m)
            if pos_rejected else ""
        )
        label = f"Renishaw frame series (text, {m} spectra, collection{why})"
    else:
        x, y = zeros, zeros
        label = "Renishaw frame series (text, 1 spectrum)"

    df = _finite_frame(x, y, data[:, 0], data[:, 1])
    shared_axis = False
    if not ragged:
        shift_matrix = data[:, 0].reshape(m, n)
        shared_axis = bool(
            np.allclose(shift_matrix, shift_matrix[0], atol=1e-3, equal_nan=True)
        )
    meta = {
        "source": "frame_series_text",
        "frame_count": m,
        "points_per_frame": n,
        "layout": how,
        "layout_requested": layout,
        "map_width_requested": map_width,
        "grid_shape": grid,  # [rows, columns]
        "ragged_frames": ragged,
        "empty_frames_dropped": empty_dropped,
        "frame_ids_contiguous": frame_ids == list(range(frame_ids[0], frame_ids[0] + m)),
        "shared_shift_axis": shared_axis,
        "truncated_by_max_lines": truncated,
        # Stage positions read from the headers. x/y stay GRID INDICES (the
        # file has no y at all, so micrometres on one axis and indices on the
        # other would be a mixed-unit heatmap); the real µm go here, under the
        # same key the vendor map readers already use.
        "frame_positions_present": any(frame_pos),
        "x_positions_um": [float(v) for v in pos_centers][:512],
        "position_cycle_width": pos_width or None,
        "position_grid_rejected": pos_rejected,
    }
    return df, mode, label, meta


def process_leuven_format(file_content: str, max_lines=None) -> pd.DataFrame:
    """Process Leuven format data from string content.

    Parses data where positional information is encoded in
    "Frame N (Position: x; y)" header lines, followed by (Raman shift,
    intensity) rows. The two coordinates become the pixel indices.

    Args:
        file_content: String content of the file.
        max_lines: accepted for signature symmetry with the other parsers and
            deliberately NOT applied. A Leuven file is a grid of pixels, and a
            line cut drops whole pixels off the end of the map and leaves the
            last surviving one holding a fraction of its spectrum -- which then
            blows up peak fitting. ``process_frame_series`` can afford the cut
            because it drops the trailing partial frame and reports
            ``truncated_by_max_lines`` in its metadata; this function returns a
            bare DataFrame, so it has no way to tell anyone the map is
            incomplete. Silently returning half a map is worse than ignoring
            the limit, so the limit is ignored -- as it always has been.

    Returns:
        pd.DataFrame with columns ['x', 'y', 'Raman_shift', 'Intensity'].

    Raises:
        ValueError: no frame header carried two coordinates, or no numeric
            rows sit under the headers. It used to return an EMPTY DataFrame
            instead, which reached the user as the generic "no valid data"
            400 with nothing to act on -- and a header without "Position"
            raised IndexError("list index out of range").
    """
    lines = file_content.split('\n')

    # Row dialect from a SAMPLE of the numeric rows: rows used to be split on
    # whitespace only, so a Leuven file re-saved as a ';' CSV yielded zero.
    sample = []
    for line in lines:
        stripped = line.strip()
        if (not stripped or stripped.startswith('#')
                or _frame_header(stripped) is not None):
            continue
        if _parse_frame_row(stripped, *_frame_row_dialect(stripped)):
            sample.append(stripped)
            if len(sample) >= _DIALECT_SAMPLE_ROWS:
                break
    delim, decimal_comma = _frame_rows_dialect(sample) if sample else (None, False)

    data = []
    current_position = None
    positioned_header = None   # first header with the two coordinates
    one_coord_header = None    # first header with a single coordinate
    bare_header = None         # first header with no coordinates at all

    for line in lines:
        header = _frame_header(line)
        if header is not None:
            coords = header[1]
            if len(coords) >= 2:
                positioned_header = positioned_header or line.strip()
                current_position = (
                    int(round(coords[0])), int(round(coords[1])),
                )
            else:
                if coords and one_coord_header is None:
                    one_coord_header = (line.strip(), coords[0])
                elif not coords and bare_header is None:
                    bare_header = line.strip()
                current_position = None
        elif line.strip() and current_position:
            values = _parse_frame_row(line, delim, decimal_comma)
            if len(values) >= 2:
                data.append([
                    current_position[0], current_position[1],
                    values[0], values[1],
                ])

    if not data:
        if positioned_header is not None:
            row = _first_data_row(lines)
            raise ValueError(
                f"Leuven frame headers were found, but no rows of two numbers "
                f"under them. The first line is {_quote_row(row)}. Check the "
                f"column separator and the decimal mark."
            )
        if one_coord_header is not None:
            header, value = one_coord_header
            raise ValueError(
                f"Leuven format needs TWO map coordinates in every frame "
                f"header, e.g. 'Frame 1 (Position: 3; 7)'. Header {header!r} "
                f"carries only one ({value:g}). This is a Renishaw "
                f"frame-series export with a single stage coordinate: load it "
                f"with format 'Auto' -- the repeating positions become the map "
                f"grid."
            )
        if bare_header is not None:
            raise ValueError(
                f"Leuven format needs 'Frame N (Position: x; y)' headers; "
                f"{bare_header!r} has no position. Load the file with format "
                f"'Auto'."
            )
        raise ValueError(
            "No 'Frame N (Position: x; y)' headers found: this is not a "
            "Leuven export. Load the file with format 'Auto'."
        )

    return pd.DataFrame(data, columns=['x', 'y', 'Raman_shift', 'Intensity'])
