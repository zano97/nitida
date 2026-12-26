"""
Text tables whose columns have to be told apart first.

    Raman shift;A;B             one spectrum per column: Excel, Origin, WITec
    300.1;812;790
    300.5;815;801

    x1;A;x2;B                   the same with an axis for each: Origin
    300.1;812;299.8;790

    ;;300.1;300.5               one per row, after its x and y: a map of LabSpec
    -10;-10;812;815
    -9;-10;790;801

    ;sample;shift;counts        one point per row, with anything beside it and in any order: pandas, R, LightField
    0;A;300.1;812
    1;A;300.5;815

Titles decide where there are any, the numbers where there are none. An axis is known by its numbers, which only
go up (or only down): once in a table, and again for every spectrum where a row holds one point. Two columns, and
x, y, shift, intensity in this order, are left to ``io_utils.file_loader``.

``tidy`` comes before all of them: it takes away what programs write around the numbers.
"""

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice, permutations, takewhile
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from core.spectra import snap_map_axes
from io_utils.file_loader import (
    _beginnings, _detect_separator, _fitting_widths_hint, _line_blocks, _lines, _lines_with, _spectra_table,
    data_mode_from_coordinates,
)

LEAST_POINTS = 10       # fewer numbers are no axis
_HEAD = 1000            # lines that are looked at to see how a file is written
_SAMPLE = 40            # rows that are looked at to see what is in its columns
_MOST_NAMES = 500       # a table of more spectra is a map: nobody named them
_PIXEL = re.compile(r"\((\d+)/(\d+)\)$")                    # WITec: "Scan 1 (12/3)" is column 12, row 3

Values = List[Optional[float]]                              # of a line: NaN where a number is missing, None for a word
Table = Tuple[pd.DataFrame, str, str, dict]                 # data, mode, name of the format, metadata


# ---------------------------------------------------------------------------
# What a title says
# ---------------------------------------------------------------------------

_SHIFT = re.compile(r"shift|wave ?number|\bwave(?![a-z])|1 ?/ ?cm|cm\W{0,3}[1¹]|wellenzahl|verschiebung|d[ée]placement|spostamento"
                    r"|n[uoú]m\w+ d\W? ?ond[ae]", re.IGNORECASE)
_OTHER_AXIS = re.compile(r"wave ?length|wellenl|longueur|lunghezza|\bnm\b|\bm?ev\b|energ|pixel|[tg]hz", re.IGNORECASE)
_X = re.compile(r"(?<![a-z])(?:x|k|wn|rs|nu|omega|freq\w*)(?![a-z])", re.IGNORECASE)        # "X2", "A(X)", "wn1"
_PLACE = re.compile(r"(?:d|map|pos|stage)?([xyz])(?:pos|coord|um|mm)?|(col)(?:umn)?|(row)")
_ABOUT_A_PLACE = {"map", "pos", "position", "stage", "motor", "coord", "coordinate", "axis", "index", "um", "µm", "μm", "mm", "nm", "in"}
_ROW_NUMBER = re.compile(r"\W*|index|idx|id|n\W*|nr\W*|no\W*|(?:row|line|point)? ?(?:number|index)|unnamed: 0", re.IGNORECASE)
_INTENSITY = re.compile(r"int|count|signal|value|spc|cps", re.IGNORECASE)
_BASELINE = re.compile(r"base|backg|\bbk?gd?\b|untergrund|hintergrund|basislinie|fond", re.IGNORECASE)      # it often does nothing but rise


def _kind(title: str) -> str:
    """What is below it: the Raman ``shift``, another ``axis`` of a spectrum, a place on the sample (``x``, ``y``, ``z``,
    ``col``, ``row``), the ``number`` of the row, or nothing that is known."""
    if _SHIFT.search(title):
        return "shift"
    words = [word for word in re.findall(r"[^\W\d_]+", title.lower()) if word not in _ABOUT_A_PLACE]
    if len(words) == 1 and (place := _PLACE.fullmatch(words[0])):
        return place[1] or place[2] or place[3]
    return "axis" if _OTHER_AXIS.search(title) else "number" if _ROW_NUMBER.fullmatch(title) else ""


def _kinds(titles: List[List[str]], width: int) -> List[str]:
    """Of every column: the line that is the closest to the numbers and says something of it decides."""
    kinds = []
    for place in range(width):
        said = [_kind(line[place]) for line in reversed(titles)]
        kinds.append(next((kind for kind in said if kind not in ("", "number")), "number" if said and all(said) else ""))
    return kinds


# ---------------------------------------------------------------------------
# What the numbers say
# ---------------------------------------------------------------------------

def _is_axis(values: np.ndarray, titled: bool = False) -> bool:
    """Numbers that only go up, or only down. An export with few digits may repeat some of them. If a title says that they
    are an axis it may repeat most of them, and they may go back a little: windows of a spectrum that overlap."""
    values = values[np.isfinite(values)]
    if len(values) < LEAST_POINTS or values[0] == values[-1]:
        return False
    steps = np.diff(values)
    steps = steps * np.sign(np.median(steps[steps != 0]))
    if titled:
        return bool(np.mean(steps > 0) > 0.2 and np.mean(steps < 0) < 0.02 and len(_beginnings(values)) == 1)
    return bool((steps >= 0).all() and np.mean(steps > 0) > 0.9)


def _like_a_raman_shift(axis: np.ndarray) -> Tuple[bool, int]:
    """To compare two axes. The steps of a spectrometer change little by little; the numbers, positions, times or
    temperatures of spectra are evenly spaced, or anyhow. Where that does not tell, a spectrum has more points than a
    series has spectra, unless it is a long one: that is counted, or timed, from 0 or 1."""
    axis = axis[np.isfinite(axis)]
    steps = np.abs(np.diff(axis))
    digit = next((10.0 ** -n for n in range(7) if np.allclose(axis, np.round(axis, n), rtol=0, atol=1e-7)), 1e-7)
    gradual = len(axis) >= 30 and np.percentile(np.abs(np.diff(steps)), 90) < 2.5 * digit + 0.01 * steps.mean()
    uneven = np.ptp(np.percentile(steps, (5, 95))) > 0.01 * steps.mean()
    return bool(gradual and uneven), len(axis) // (20 if axis[0] in (0, 1) else 1)


def _in_the_corner(number: float, axis: np.ndarray) -> bool:
    """No number, or the 0 that fills the corner of a matrix: far from an axis whose numbers follow each other closely."""
    return not math.isfinite(number) or \
        number == 0 and _is_axis(axis) and bool(abs(axis[0]) > 3 * np.nanmax(np.abs(np.diff(axis))))


_UNITS = (1.239842e-4, 0.1239842, 29.9792458, 0.0299792458)     # of 1 cm-1 in eV, meV, GHz and THz


def _the_same_point(first: np.ndarray, other: np.ndarray) -> bool:
    """The number of a point, its wavelength (nm, µm), its energy or absolute wavenumber, and beside it the Raman shift."""
    both = np.isfinite(first) & np.isfinite(other)
    first, other = first[both], other[both]
    if len(first) < LEAST_POINTS:
        return False
    if first[-1] in (0, 1):                                     # the pixels of some cameras count down
        first, other = first[::-1], other[::-1]
    steps = np.diff(first)
    if not (first % 1).any() and (steps >= 1).all():
        # Those of a part of the points begin anywhere, like a Raman shift in steps of 1: that a baseline does not follow.
        ones = np.mean(steps == 1)
        if first[0] in (0, 1) and ones > 0.5 or ones == 1 and abs(np.corrcoef(first, other)[0, 1]) > 0.98:
            return True
        if ones == 1:
            return False
    if any(np.std(first + sign * unit * other) < 0.001 * np.std(first) for unit in _UNITS for sign in (1, -1)):
        return True
    first, other = first[first != 0], other[first != 0]
    # Their sum is the wavenumber of the laser; two of the same kind differ by nothing.
    return min(np.std(axis + sign * other) for axis in (first, 1e7 / first, 1e4 / first) for sign in (1, -1)) < 0.01 * np.std(other)


def _alike(first: np.ndarray, other: np.ndarray) -> bool:
    """Two axes of the same kind: they go the same way, and over the same numbers for the most part."""
    (a, b), (c, d) = ((axis[np.isfinite(axis)][0], axis[np.isfinite(axis)][-1]) for axis in (first, other))
    common = min(max(a, b), max(c, d)) - max(min(a, b), min(c, d))
    return (b > a) == (d > c) and common > 0.5 * min(abs(b - a), abs(d - c))


def _is_a_baseline(line: np.ndarray, others: np.ndarray) -> bool:
    """Two of the other columns differ by it: a spectrum, and what is left of it without its baseline."""
    return others.shape[1] <= LEAST_POINTS and any(
        np.nanstd(whole - rest - line) < 0.01 * np.nanstd(line) for whole, rest in permutations(others.T, 2))


# ---------------------------------------------------------------------------
# Lines to cells
# ---------------------------------------------------------------------------

_FOR_THOUSANDS = " '’\u00a0\u202f\u2009"                        # 12'345 in Switzerland, 12 345 in France
_GROUPED = re.compile(rf"[-+]?[1-9]\d{{0,2}}([.,{_FOR_THOUSANDS}])\d{{3}}(?:\1\d{{3}})*(?:(?!\1)([.,])\d*)?(?:[eE][-+]?\d+)?")
_SIMPLE = re.compile(r"[-+]?(?:\d+(?:(\.)\d*|(,)\d+)?|([.,])\d+)(?:[eE][-+]?\d+)?")
_NOTHING = re.compile(r"[-–—.]+|n/?a|nan|null|none|n\. ?def\.|#\S+|-?1\.#\w+", re.IGNORECASE)      # where a number is missing


def _cells(line: str, separator: Optional[str]) -> List[str]:
    if '"' in line:                                             # "A, annealed" is one cell
        try:
            line = line if separator else " ".join(line.split())
            return [cell.strip(' \r"') for cell in next(csv.reader([line], delimiter=separator or " "), [])]
        except csv.Error:
            pass
    return [cell.strip(' \r"') for cell in (line.split() if separator is None else line.split(separator))]


def _separator(line: str) -> Optional[str]:
    """Commas separate the cells of "300.5, 812.4", spaces those of "300,5 812,4"."""
    separator = _detect_separator(line)
    cells = line.split() if separator == "," else []
    return None if len(cells) > 1 and all(map(_SIMPLE.fullmatch, (cell for cell in cells if "," in cell))) else separator


def _is_comment(line: str) -> bool:
    return not line.strip() or line.lstrip().startswith('#')


def _value(cell: str) -> Optional[float]:
    try:
        return None if "_" in cell else float(cell)             # Python takes 1_2 for 12
    except ValueError:
        return math.nan if not cell or _NOTHING.fullmatch(cell) else None


def _is_number(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value)


def _stretch(values: Values) -> Tuple[int, int]:
    """Where the longest row of numbers with no word between them begins and ends."""
    best, begin, end = (0, 0), None, 0
    for place, value in enumerate([*values, None]):
        if _is_number(value):
            begin, end = place if begin is None else begin, place + 1
        elif value is None and begin is not None:
            best, begin = max(best, (begin, end), key=lambda one: one[1] - one[0]), None
    return best


def _is_row(values: Values, separator: Optional[str]) -> bool:
    """Numbers, and not the titles of columns. Words may stand beside more than ten numbers in a row, the name of a spectrum
    or a date, and after the first two: a note."""
    if None not in values:
        return sum(map(_is_number, values)) > 1
    begin, end = _stretch(values)
    return sum(map(_is_number, values[begin:end])) > LEAST_POINTS or separator is not None and all(map(_is_number, values[:2]))


# ---------------------------------------------------------------------------
# How the numbers are written
# ---------------------------------------------------------------------------

class _Line(NamedTuple):
    begin: int                      # its place in the text
    separator: Optional[str]
    cells: List[str]
    values: Values                  # 1 for a number, however it is written


class _Written(NamedTuple):
    decimal: str                    # the decimal mark
    thousands: Set[str]             # the marks between thousands
    rows: List[_Line]               # the first lines with numbers


def _first_lines(lines: Iterable[str]) -> Iterator[_Line]:
    """Those that are no comments, until there is enough to see."""
    at, left = 0, 200_000
    for line in islice(lines, _HEAD):
        if not _is_comment(line):
            separator = _separator(line)
            cells = _cells(line, separator)
            found = _Line(at, separator, cells, [1.0 if _SIMPLE.fullmatch(cell) or _GROUPED.fullmatch(cell) else _value(cell) for cell in cells])
            yield found
            left -= len(line) if _is_row(found.values, separator) else 0
            if left < 0:
                return
        at += len(line) + 1


def _how_written(text: str) -> Optional[_Written]:
    lines = list(_first_lines(_lines(text)))
    rows = [line for line in lines if _is_row(line.values, line.separator)]
    if not rows and lines:
        # "A, 300.1, 812": the name of its spectrum before every point. It needs many such lines, up to the last one.
        named = lambda line: len(line.cells) == len(lines[-1].cells) and sum(map(_is_number, line.values)) > 1
        rows = list(takewhile(named, reversed(lines)))[::-1]
        rows = rows if len(rows) > LEAST_POINTS else []
    if not rows:
        return None
    seen = [line.cells for line in rows]
    for mark in ',."':
        # The counts of the first pixels of a map may be whole numbers below 1000.
        if mark != rows[0].separator and not any(mark in cell for cells in seen for cell in cells):
            seen += [line.cells for line in _first_lines(_lines_with(text, mark)) if _is_row(line.values, line.separator)]
    return _Written(*_marks(seen), rows)


def _marks(rows: List[List[str]]) -> Tuple[str, Set[str]]:
    """The decimal mark and those between thousands. 0,5 and 1.234,5 tell them. Where there is nothing but 1,234 smaller
    numbers in the same column do, which need no mark: 812, and then 1,234."""
    sure, unsure, plain, thousands = Counter(), {}, Counter(), set()
    for cells in rows:
        for place, cell in enumerate(cells):
            if number := _GROUPED.fullmatch(cell):
                mark, decimal = number.groups()
                if mark in ".," and not decimal and cell.count(mark) == 1:
                    unsure.setdefault(mark, {}).setdefault(place, []).append(float(cell.replace(mark, "")))
                else:
                    thousands.add(mark)
                    sure[decimal or {".": ",", ",": "."}.get(mark)] += 1
            elif number := _SIMPLE.fullmatch(cell):
                mark = number[1] or number[2] or number[3]
                if mark:
                    sure[mark] += 1
                else:
                    plain[place] += 1
    del sure[None]                                              # spaces and apostrophes say nothing of the decimal mark
    for mark, columns in unsure.items():
        # "100.500" to "600.000" is an axis with three decimals: no Raman shift is beyond 100000.
        sure[mark] += sum(max(values) >= 1e5 and _is_axis(np.array(values)) for values in columns.values())
    if sure[","] or sure["."]:
        decimal = "," if sure[","] else "."                     # with both of them, "100,5" beside "812.4", the point needs no care
    elif len(unsure) == 1:
        (mark, columns), = unsure.items()
        decimal = {".": ",", ",": "."}[mark] if any(plain[place] > 1 for place in columns) else mark
    else:
        decimal = "."
    return decimal, (thousands | {mark for mark in unsure if not sure[mark]}) - {decimal}


# ---------------------------------------------------------------------------
# What programs write around the numbers
# ---------------------------------------------------------------------------

_QUOTED = re.compile(r'" *([-+]?[\d.]+(?:[eE][-+]?\d+)?) *"|("[^"\n]*")')           # a number, or something else


def tidy(text: str) -> str:
    """The text without the marks between the thousands of its numbers and the quotation marks around them, without a
    separator before the first cell of every row, and without the numbers of the columns above them."""
    written = _how_written(text)
    return text if written is None else _without_column_numbers(_with_simple_numbers(text, written))


def _with_simple_numbers(text: str, written: _Written) -> str:
    """12.345,6 is 12345,6. R puts quotation marks around the number of a row, other programs around every cell, and a
    spreadsheet where a comma separates the cells around a number that has one itself: "300,5","812,4" is 300.5,812.4."""
    decimal, thousands, rows = written
    begin, separator = rows[0][:2]
    titles, text = text[:begin], text[begin:]
    marks = "".join(mark for mark in thousands if mark != separator and (separator or not mark.isspace()))
    if marks:
        edge = rf"\s{separator or ''}"
        grouped = rf"(?<![^{edge}])[-+]?[1-9]\d{{0,2}}([{marks}])\d{{3}}(?:\1\d{{3}})*(?=(?:(?!\1)[.,]\d*)?(?:[eE][-+]?\d+)?(?:[{edge}]|$))"
        text = re.sub(grouped, lambda number: number[0].replace(number[1], ""), text)
    if '"' in text:
        def simple(cell: "re.Match[str]") -> str:
            number = cell[1].strip()
            if not (_SIMPLE.fullmatch(number) or _GROUPED.fullmatch(number)):
                return cell[0]
            return "".join(mark for mark in number if mark not in thousands).replace(",", ".")
        if decimal == "," or thousands:
            text = re.sub(r'"([^"\n]*)"', simple, text)
        text = _QUOTED.sub(r"\1\2", text)
    text = titles + text
    if separator and len(rows) > LEAST_POINTS and not any(row.cells[0] for row in rows):
        text = re.sub(rf"^{separator}", "", text, flags=re.MULTILINE)
    return text


def _without_column_numbers(text: str) -> str:
    """pandas writes "0,1" above two columns without names. As a row of numbers it would be one more point of the
    spectrum, or one more pixel of a map: but the Raman shifts below do not go on from there, or all have decimals."""
    head = list(islice((line for line in _lines(text) if not _is_comment(line)), LEAST_POINTS + 2))
    separator = _separator(head[0]) if head else None
    cells = _cells(head[0], separator) if head else []
    unnamed = cells[:1] == [""]
    if len(cells) < 2 or cells[unnamed:] != [str(number) for number in range(len(cells) - unnamed)]:
        return text
    rest = text[re.search(rf"^{re.escape(head[0])}$", text, re.MULTILINE).end():]
    rows = [_cells(line if separator == "," else line.replace(",", "."), separator) for line in head[1:]]
    sample = _array([[_value(cell) for cell in row] for row in rows])
    columns = sample.shape[1]
    numbered = int(unnamed or columns == len(cells) + 1)        # nothing stands above the numbers of the rows
    if numbered and columns <= LEAST_POINTS:                    # more could be the points of spectra, one per row
        if not (sample[:, 0] % 1).any() and _is_axis(sample[:, 1]):
            rest = re.sub(rf"^[^{separator}\n]*{separator}" if separator else r"^ *\S+ +", "", rest, flags=re.MULTILINE)
        return rest
    for place in (numbered, columns - 2) if columns > 1 else ():
        shift = sample[:, place]
        if _is_axis(shift):
            step = np.nanmax(np.abs(np.diff(shift))) * np.sign(shift[-1] - shift[0])
            if not 0 < (shift[0] - (place - numbered)) / step <= 3 or columns > 2 and all("." in row[place] for row in rows):
                return rest
    return text


# ---------------------------------------------------------------------------
# The numbers of a file and the words around them
# ---------------------------------------------------------------------------

@dataclass
class _Sheet:
    table: np.ndarray               # all the rows, NaN where there is no number
    first: List[str]                # the first of them as it is written
    titles: List[List[str]]         # the lines above it, the closest one last
    texts: Dict[int, List[str]]     # columns beside the spectra as they are written, row by row
    names: Set[int]                 # those that hold words: the table numbers these
    wide: Optional[Tuple[int, int]]     # where the first row has numbers that may be the axis of a spectrum per row

    @property
    def width(self) -> int:
        return self.table.shape[1]


def _array(rows: Sequence[Values]) -> np.ndarray:
    table = np.full((len(rows), max(map(len, rows), default=0)), np.nan)
    for number, row in enumerate(rows):
        table[number, :len(row)] = row                          # NaN for None
    return table


def _whole_table(text: str, separator: Optional[str], coded: Dict[int, Dict[str, int]]) -> np.ndarray:
    """All the rows. Where no cell is empty numpy reads them, much faster. In the columns of ``coded`` every new text gets
    the next number."""
    def code(place: int, cell: str) -> float:
        known = coded[place]
        return float(known.setdefault(cell.strip(' \r"'), len(known)))

    def values(line: str) -> Values:
        cells = _cells(line, separator)
        try:
            if coded or "_" in line or len(cells) < 2:
                raise ValueError
            return list(map(float, cells))
        except ValueError:
            found = [code(place, cell) if place in coded else _value(cell) for place, cell in enumerate(cells)]
            return found if _is_row(found, separator) else []

    converters = {place: lambda cell, place=place: code(place, cell) for place in coded}
    parts = []
    for lines in _line_blocks(text):
        try:
            part = np.loadtxt([line.rstrip(f" \r{separator or ''}") for line in lines], delimiter=separator, comments='#', ndmin=2,
                              quotechar='"', converters=converters or None, encoding=None)
        except ValueError:
            part = _array([row for line in lines if not _is_comment(line) and (row := values(line))])
        if part.size:
            parts.append(part)
    width = max((part.shape[1] for part in parts), default=0)
    return np.concatenate([np.empty((0, width)), *(
        np.pad(part, ((0, 0), (0, width - part.shape[1])), constant_values=np.nan) for part in parts)])


def _axis_in_words(cells: List[str]) -> Values:
    """The Raman shifts in the titles of the columns: R makes X602.5 of 602.5, others write "602.5 cm-1"."""
    found = [re.fullmatch(r"(\D*?)(-?\d+(?:\.\d+)?)(\D*|.*cm\W{0,3}1)", cell) for cell in cells]
    around = Counter((one[1], one[3]) for one in found if one)
    if not around or max(around.values()) <= max(LEAST_POINTS, 0.8 * len(cells)):
        return []
    usual = max(around, key=around.get)
    values = [float(one[2]) if one and (one[1], one[3]) == usual else None for one in found]
    numbers = np.array([value for value in values if value is not None])
    counted = numbers[0] in (0, 1) and (np.diff(numbers) == 1).all()        # "Spectrum 1", "Spectrum 2"
    return values if _is_axis(numbers) and not counted else []


def _titles(lines: List[str], width: int, separator: Optional[str], numbered: bool) -> List[List[str]]:
    """The words above every column. A line with fewer or more of them is something else, unless empty cells explain it, or
    the first column has no title: R writes nothing above the numbers of the rows, or above what stands there instead."""
    found = []
    for line in lines:
        comment = line.lstrip().startswith('#')
        for mark in dict.fromkeys((separator, _detect_separator(line))):
            cells = [cell.strip("# ") if comment else "" if re.fullmatch(r"[-–—.]+", cell) else cell for cell in _cells(line, mark)]
            words = [cell for cell in cells if cell]
            if len(cells) == width - 1 and (numbered or lines == [line] and len(words) == width - 1 and not any(map(_kind, cells))):
                cells = ["", *cells]
            elif len(cells) != width == len(words):
                cells = words
            if len(cells) == width or mark and not comment:
                if not comment or "shift" in map(_kind, cells):
                    found.append((cells + [""] * width)[:width])
                break
    return found


def _sheet(text: str) -> Optional[_Sheet]:
    """Nothing if the columns are shift and intensity, or x, y, shift and intensity, in this order."""
    written = _how_written(text)
    if written is None:
        return None
    begin, separator = written.rows[0][:2]
    above = [line for line in text[:begin].split('\n') if line.strip()]
    text = text[begin:]
    point = (lambda cell: cell.replace(',', '.')) if written.decimal == "," != separator else (lambda cell: cell)
    rows, first = [[_value(point(cell)) for cell in line.cells] for line in written.rows[:_SAMPLE]], written.rows[0].cells
    if above and (axis := _axis_in_words(list(map(point, _cells(above[-1], separator))))):
        rows, first = [axis, *rows], _cells(above.pop(), separator)
    else:
        text = text[text.find('\n') + 1:] if len(rows) > 1 else ""
    if len(rows) < 2:
        return None
    shorter = len(rows[0]) < min(map(len, rows[1:]))
    for row in rows:
        while row and not _is_number(row[-1]) and row[-1] is not None:
            row.pop()                                           # Excel fills its lines with empty cells
    width = max(map(len, rows))
    if width < 3 and (_is_axis(_array(rows)[:, 0]) or not _is_axis(_array(rows)[:, 1])):
        return None                                             # unless the Raman shift comes last
    if shorter and 0 < (missing := width - len(rows[0])) <= 3:
        # Shifts or names above the spectra, and nothing above what stands beside them.
        rows[0], first = [math.nan] * missing + rows[0], [""] * missing + first

    # Is the first row the axis of a spectrum per row?
    start, end = _stretch(rows[0])
    axis = _array(rows[:1])[0, start:end]
    if start == 0 and _in_the_corner(axis[0], axis[1:]):
        start, axis = 1, axis[1:]
    wide = (start, end) if _is_axis(axis) else None
    sample = _array(rows)
    if wide:
        coded = {place: {} for place in range(width) if not start <= place < end}
    else:
        coded = {place: {} for place in range(width) if sum(row[place:place + 1] == [None] for row in rows) > len(rows) / 2}
        if width == 4 and not coded and _is_in_order(sample, _kinds(_titles(above, 4, separator, False), 4)):
            return None

    table = _whole_table(point(text), separator, coded)
    top = [coded[place].setdefault(cell, len(coded[place])) if place in coded else value
           for place, (cell, value) in enumerate(zip([*map(point, first), *[""] * width], rows[0] + [math.nan] * (width - len(rows[0]))))]
    if table.shape[1] < width:
        table = np.pad(table, ((0, 0), (0, width - table.shape[1])), constant_values=np.nan)
    table = np.vstack([_array([top + [math.nan] * (table.shape[1] - width)]), table])
    width = table.shape[1]
    texts, names = {}, set()
    for place, known in coded.items():
        known = [*known, ""]
        codes = np.nan_to_num(table[:, place], nan=len(known) - 1).astype(int)
        values = [_value(text) for text in known]
        texts[place] = [known[code] for code in codes]
        if np.mean([values[code] is None for code in codes[1:]]) > 0.5:
            names.add(place)
        else:
            table[:, place] = np.array(values, dtype=float)[codes]

    numbered = not (table[1:, 0] % 1).any() and bool((np.diff(table[1:, 0]) >= 1).all())
    titles = _titles(above, width, separator, numbered)
    used = np.flatnonzero(np.isfinite(table).any(axis=0)).tolist()          # Excel likes an empty column between two blocks
    first = (first + [""] * width)[:width]
    return _Sheet(table if len(used) == width else table[:, used], [first[place] for place in used],
                  [[line[place] for place in used] for line in titles],
                  {used.index(place): text for place, text in texts.items() if place in used}, {used.index(place) for place in names if place in used},
                  wide and (used.index(start), used.index(end - 1) + 1))


def _is_in_order(sample: np.ndarray, kinds: List[str]) -> bool:
    """x, y, shift and intensity, as far as the first rows and the titles tell."""
    return bool(np.isfinite(sample).all()) and not any(_is_axis(sample[:, place]) for place in (0, 1)) \
        and ("shift" not in kinds or kinds[2] == "shift") and kinds[:2] not in (["y", "x"], ["row", "col"])


# ---------------------------------------------------------------------------
# Tables to spectra
# ---------------------------------------------------------------------------

def read_table(text: str, max_lines: Optional[int] = None, layout: str = "auto",
               map_width: Optional[int] = None) -> Optional[Table]:
    """The spectra of a table; ``None`` if the file is something else.

    ``layout="map"`` puts spectra without positions on a map, row by row: ``map_width`` pixels in each, or a square.
    """
    sheet = _sheet("\n".join(_lines(text, max_lines)) if max_lines else text)
    if sheet is None:
        return None
    if sheet.wide:
        found = _by_row(sheet) if _one_per_row(sheet) else _by_column(sheet)
    else:
        found = _by_point(sheet) or _by_column(sheet)
    return _on_a_map(found, map_width) if found and layout == "map" and found[1] == "collection" else found


def _on_a_map(table: Table, map_width: Optional[int]) -> Table:
    """Spectra without positions, as the pixels of a map: row by row."""
    data, _mode, name, metadata = table
    count = data["x"].nunique()
    width = map_width or math.isqrt(count)
    if count % width or not map_width and width * width != count:
        shape = f"a map {map_width} pixels wide" if map_width else "a square map"
        raise ValueError(f"Cannot arrange {count} spectra into {shape}. {_fitting_widths_hint(count, 'spectra')}. "
                         f"Use one of them as the map width, or load the file as a collection.")
    number = data["x"].to_numpy()
    return data.assign(x=number % width, y=number // width), "map", name, {}


def _result(number: np.ndarray, shift: np.ndarray, intensity: np.ndarray, at: Optional[np.ndarray], names: Sequence[str], label: str) -> Table:
    """The spectra at their places on a map, or one after the other. ``number`` says to which of them every point belongs."""
    count = int(number[-1]) + 1
    if at is None:
        data = _spectra_table(number, np.zeros(len(number)), shift, intensity)
        mode = "single" if count == 1 else "collection"
    else:
        data = snap_map_axes(_spectra_table(at[number, 0], at[number, 1], shift, intensity))
        mode = data_mode_from_coordinates(data)
    named = mode == "collection" and all(names) and len(set(names)) == len(names) == count <= _MOST_NAMES \
        and list(names) != [str(number) for number in range(count)]
    return data, mode, label, {"spectrum_names": list(names)} if named else {}


def _spectra(shift: np.ndarray, intensity: np.ndarray, at: Optional[np.ndarray], names: Sequence[str], layout: str) -> Table:
    """The same for one spectrum per row of ``intensity``."""
    from io_utils.binary_loader import _guard_rows
    count, points = intensity.shape
    _guard_rows(count, points)
    return _result(np.repeat(np.arange(count), points), np.broadcast_to(shift, intensity.shape).ravel(), intensity.ravel(),
                   at, names, f"Table, one spectrum per {layout}")


def _where(sheet: _Sheet, columns: List[int], rows: np.ndarray, titles: List[List[str]]) -> Tuple[Optional[np.ndarray], List[str]]:
    """Where the spectra that begin in these rows belong on a map, or what they are called: from what stands beside them."""
    values = sheet.table[np.ix_(rows, columns)]
    kinds = _kinds(titles, sheet.width)
    kinds = [kinds[column] for column in columns]
    pair = next((pair for pair in (("x", "y"), ("col", "row")) if all(kinds.count(kind) == 1 for kind in pair)), None)
    if pair:
        places = [kinds.index(kind) for kind in pair]
    else:
        said = any(line[column] for line in titles for column in columns) or sheet.names.intersection(columns)
        places = [] if said or len(columns) < 2 else [0, 1]
    if places:
        at = values[:, places]
        if np.isfinite(at).all() and len(np.unique(at, axis=0)) > 0.9 * len(at):
            return at, []                                       # and not a class and a number, or a series at one place

    def written(column: int, value: float, row: int) -> str:
        return sheet.texts[column][row] if column in sheet.texts else np.format_float_positional(value, trim="-")

    varied = [n for n in range(len(columns)) if len(rows) > 1 and len(np.unique(values[:, n])) > 1]
    counted = [n for n in varied if columns[n] not in sheet.names and (np.diff(values[:, n]) == 1).all() and values[0, n] in (0, 1)]
    if len(rows) > _MOST_NAMES or not varied:
        return None, []
    told = [n for n in varied if n not in counted] or counted[:1]
    names = [", ".join(written(columns[n], line[n], row) for n in told) for row, line in zip(rows, values)]
    often, so_far = Counter(names), Counter()
    for n, name in enumerate(names):
        if often[name] > 1:                                     # its class: "healthy (1)", "healthy (2)"
            so_far[name] += 1
            names[n] = f"{name} ({so_far[name]})"
    return None, names


# --- one spectrum per row

def _one_per_row(sheet: _Sheet) -> bool:
    """The first row may be an axis. So may one of the first columns: then the one that looks more like a Raman shift."""
    begin, end = sheet.wide
    columns = [sheet.table[1:, place] for place in range(min(begin + 1, 3)) if place not in sheet.names]
    others = [_like_a_raman_shift(column) for column in columns if _is_axis(column)]
    return not others or _like_a_raman_shift(sheet.table[0, begin:end]) > max(others)


def _by_row(sheet: _Sheet) -> Table:
    begin, end = sheet.wide
    beside = [place for place in range(sheet.width) if not begin <= place < end]
    spectra = sheet.table[1:, begin:end]
    at, names = _where(sheet, beside, np.arange(1, len(sheet.table)), [*sheet.titles, sheet.first])
    if at is not None:
        measured = np.nan_to_num(spectra).any(axis=1)           # LabSpec writes zeros where a map was stopped
        if measured.any():
            spectra, at = spectra[measured], at[measured]
    return _spectra(sheet.table[0, begin:end], spectra, at, names, "row")


# --- one point per row

def _spectra_in(column: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """If the Raman shifts of several spectra stand in this column: its rows spectrum by spectrum, and where each begins."""
    rows, moves = np.arange(len(column)), np.diff(column) != 0
    if not np.isfinite(column).all() or not moves.any():
        return None
    if np.mean(moves) < 0.5:                                    # all the spectra at one Raman shift, then all of them at the next
        each = 1 + int(np.argmax(moves))
        if len(column) % each or np.count_nonzero(moves) != len(column) // each - 1 or not moves[each - 1::each].all():
            return None
        rows = rows.reshape(-1, each).T.ravel()
    starts = _beginnings(column[rows])
    steps = np.delete(np.diff(column[rows]), starts[1:] - 1)
    one_way = max(np.mean(steps > 0), np.mean(steps < 0)) if len(steps) else 0
    return (rows, starts) if len(starts) > 1 and one_way > 0.9 else None


def _by_point(sheet: _Sheet) -> Optional[Table]:
    """The column with the Raman shifts goes over the same numbers for every spectrum. The places and names of the spectra
    change only where it starts again, other names of the points go with it, and one column is left: the intensity."""
    table, width = sheet.table, sheet.width
    if not 2 < width <= LEAST_POINTS:
        return None
    kinds = _kinds(sheet.titles, width)
    found = {place: spectra for place in range(width) if place not in sheet.names and (spectra := _spectra_in(table[:, place]))}
    if not found or "shift" in kinds and not any(kinds[place] == "shift" for place in found):
        return None                                             # the Raman shift does not start again: a spectrum that rises twice
    first = {place: table[rows[:starts[1]], place] for place, (rows, starts) in found.items()}
    shift = max(found, key=lambda place: (kinds[place] == "shift", kinds[place] == "axis", _like_a_raman_shift(first[place])[0],
                                          place == width - 2, len(first[place])))
    rows, starts = found[shift]
    table = table if (np.diff(rows) == 1).all() else table[rows]
    steps = np.delete(np.diff(table, axis=0), starts[1:] - 1, axis=0)
    beside = [place for place in range(width) if place != shift and not steps[:, place].any()]
    others = [place for place in range(width) if place != shift and place not in beside]
    intensity = [place for place in others if max(np.mean(steps[:, place] > 0), np.mean(steps[:, place] < 0)) < 0.9]
    if len(intensity) != 1:                                     # none of them, if the spectra do nothing but rise
        titled = [place for place in others if any(_INTENSITY.search(line[place]) for line in sheet.titles)]
        intensity = titled if titled or intensity else others[-1:]
    if len(intensity) != 1:
        return None
    at, names = _where(sheet, beside, rows[starts], sheet.titles)
    if at is not None and (beside, shift) == ([0, 1], 2) and width == 4 and kinds[:2] not in (["y", "x"], ["row", "col"]):
        return None                                             # in the usual order: another reader is faster
    number = np.repeat(np.arange(len(starts)), np.diff([*starts, len(table)]))
    return _result(number, table[:, shift], table[:, intensity[0]], at, names, "Custom")


# --- one spectrum per column

def _by_column(sheet: _Sheet) -> Optional[Table]:
    table, titles = sheet.table, sheet.titles
    if _in_the_corner(table[0, 0], table[1:, 0]):               # the names of the spectra are numbers
        table, titles = table[1:], [*titles, sheet.first]
    kinds = _kinds(titles, sheet.width)
    called = [any(line[place] for line in titles) for place in range(sheet.width)]
    as_axis = [kinds[place] in ("shift", "axis", "x") or any(_X.search(line[place]) for line in titles) for place in range(sheet.width)]
    columns = [place for place in range(sheet.width) if place not in sheet.names and np.count_nonzero(np.isfinite(table[:, place])) >= LEAST_POINTS]
    axes = {place for place in columns if _is_axis(table[:, place], as_axis[place])
            and (as_axis[place] or not any(_BASELINE.search(line[place]) for line in titles))}
    if not axes:
        return None
    # One number all the way down says where a spectrum was measured, unless it has a name: "Reference".
    columns = [place for place in columns if place in axes or np.nanmin(table[:, place]) < np.nanmax(table[:, place])
               or place > min(axes) and called[place] and kinds[place] in ("", "shift", "axis")]
    leading = list(takewhile(axes.__contains__, columns))
    titled = [place for place in columns if place in axes and kinds[place] == "shift"]
    if len(columns) < 2:
        return None
    if titled:                                                  # not "Wavenumber", if there is a "Raman shift"
        axis = next((place for place in titled if any("shift" in line[place].lower() for line in titles)), titled[0])
    elif leading:
        if len(leading) == len(columns):                        # nothing but axes: the numbers of the rows, or spectra that rise
            leading = leading[:-1 if table[0, leading[0]] in (0, 1) else 1]
        axis = _raman_shift(table, leading, kinds, called)
    else:
        axis = min(axes)
    rest = [place for place in columns if place > axis or place not in axes]
    while len(rest) > 1 and rest[0] in axes and (kinds[rest[0]] == "axis" or _the_same_point(table[:, rest[0]], table[:, axis])):
        rest = rest[1:]

    # Is there an axis for every spectrum? It has the title of one, or the same numbers; without titles it comes regularly.
    own = [place for place in rest[:-1] if place in axes and (as_axis[place] or np.array_equal(table[:, place], table[:, axis], equal_nan=True))]
    if not own:
        def another(place: int) -> bool:
            return place in axes and not (as_axis[axis] and all(called[place:place + 2])) and _alike(table[:, axis], table[:, place]) \
                and not _is_a_baseline(table[:, place], table[:, [other for other in rest if other != place]])
        every = [axis, *rest]
        own = next((every[each::each] for each in range(2, len(every) // 2 + 1) if len(every) % each == 0 and all(map(another, every[each::each]))), [])
    of = {place: max([axis, *(one for one in own if one < place)]) for place in rest if place not in own}
    shift = table[:, axis] if not own else table[:, list(of.values())].T
    intensity = table[:, list(of)].T

    # The line above the numbers with another name for every spectrum, the closest one to them. Origin writes three:
    # the long name (often "Intensity" for all of them), the unit and a comment.
    names = next((names for line in reversed(titles) for places in (of, of.values())
                  if all(names := [line[place] for place in places]) and len(set(names)) == len(names)), [])
    pixels = [_PIXEL.search(name) for name in names]
    if len(pixels) > 1 and all(pixels):
        at = np.array([pixel.groups() for pixel in pixels], dtype=float)
        if len(np.unique(at, axis=0)) == len(at):
            return _spectra(shift, intensity, at, [], "column")
    return _spectra(shift, intensity, None, names, "column")


def _raman_shift(table: np.ndarray, leading: List[int], kinds: List[str], called: List[bool]) -> int:
    """Before the Raman shift there may be other names of its points: which of the first columns is it?"""
    if any(called[place] for place in leading):
        # The numbers of the rows are whole. The title of an axis may say nothing: "x", "nu", or be missing.
        others = [place for place in leading if kinds[place] not in ("axis", "number", "row", "col") or kinds[place] == "number" and (table[:, place] % 1).any()]
        return others[0] if others else leading[-1]
    for n, place in enumerate(leading[:-1]):
        later = [other for other in leading[n + 1:] if not _is_a_baseline(table[:, other], np.delete(table, (place, other), axis=1))]
        if not any(_the_same_point(table[:, place], table[:, other]) for other in later):
            return place
    return leading[-1]
