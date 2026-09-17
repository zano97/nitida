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
        elif current_block and FRAME_HEADER_RE.match(stripped):
            # A bare "Frame N" header starts a new spectrum even when the
            # export has no blank line between frames (otherwise every frame
            # would be merged into ONE giant spectrum).
            blocks.append(current_block)
            current_block = []
        # Skip other non-numeric lines (headers)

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
    ``"Leuven"``, ``"FrameSeries"``, ``"Standard"``, or ``"Custom"``.

    Detection rules:
      - Any line containing ``Frame`` + ``Position`` → ``"Leuven"``.
      - A bare ``Frame N`` header comes before any numeric row AND the first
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
        if "Frame" in raw and "Position" in raw:
            return "Leuven"
        if (frame_state in (None, "header") and not stripped.startswith('#')
                and len(frame_rows) < _DIALECT_SAMPLE_ROWS):
            if FRAME_HEADER_RE.match(stripped):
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


def process_frame_series(
    file_content: str, max_lines=None, layout="auto", map_width=None,
) -> Tuple[pd.DataFrame, str, str, dict]:
    """Parse a coordinate-less "Frame N" series (Renishaw WiRE text export).

    Works for the ``.txt`` export (space/tab separated) and for ``.csv``
    re-saves (comma or semicolon separated, header possibly split by Excel
    into ``Frame,1``), with LF / CRLF / CR line endings and an optional BOM.

    The file has no stage coordinates, so the pixel layout is inferred or
    chosen by the user (frames are always taken in FILE order):

      - 1 frame → ``"single"`` (``layout="map"`` is an error);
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
    for i, line in enumerate(lines):
        if 'm' in line or 'M' in line:
            match = FRAME_HEADER_RE.match(line)
            if match:
                hdr_idx.append(i)
                frame_ids.append(int(match.group(1)))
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
        elif is_square and side >= 2:
            mode, how, grid = "map", "square_row_major_forced", [side, side]
        else:
            raise ValueError(
                f"Cannot arrange {m} frames into a square map: {m} is not a "
                f"perfect square. Set the map width (frames per map row). "
                f"{_fitting_widths_hint(m)}. Or load the file as a collection."
            )
    elif (layout == "auto" and not ragged and not truncated
          and is_square and side >= AUTO_MAP_MIN_SIDE):
        mode, how, grid = "map", "square_row_major_assumed", [side, side]
    else:
        mode, how = "collection", "collection"

    if mode == "map":
        width = grid[1]
        x = np.repeat(idx % width, reps)
        y = np.repeat(idx // width, reps)
        label = f"Renishaw frame series (text, {width}×{grid[0]} map)"
    elif mode == "collection":
        x, y = np.repeat(idx, reps), zeros
        label = f"Renishaw frame series (text, {m} spectra, collection)"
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
    }
    return df, mode, label, meta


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
