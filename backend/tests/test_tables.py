"""Text tables with one spectrum per column or per row: what Excel, Origin, WITec, LabSpec and pandas write.

A table of two or three spectra used to be loaded as hundreds of "spectra" of one point each, without a word;
one of four or more was refused.
"""
import html
import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from api.routes_data import _parse_file_content
from core.multivariate.figures import _sides
from io_utils.tables import read_table
from tests.test_multivariate_data import build, figure, load, run
from tests.test_multivariate_jobs import sheets

SHIFT = np.round(300 + 1.9 * np.arange(60) - 0.003 * np.arange(60) ** 2, 2)       # as uneven as a spectrometer
SPECTRA = np.round(200 + 900 / (1 + ((SHIFT - np.array([[340.0], [352.0], [365.0], [371.0], [380.0]])) / 4) ** 2)
                   + np.random.default_rng(1).normal(0, 6, (5, 60)), 1)
NAMES = ["bare Si", "1L", "2L", "3L", "bulk"]


def _load(text, *layout):
    """``(mode, format, names, shifts, spectra)`` of a file, the way it is loaded."""
    data, mode, name, metadata = _parse_file_content(text, "Auto", None, *layout)
    one = [group for _, group in data.groupby(["y", "x"], sort=True)]
    return mode, name, metadata.get("spectrum_names"), [g["Raman_shift"].to_numpy() for g in one], \
        [g["Intensity"].to_numpy() for g in one]


def _by_column(count, separator="\t", title=True, comma=False):
    lines = [separator.join(["Raman shift (cm-1)", *NAMES[:count]])] if title else []
    lines += [separator.join(map(str, row)) for row in np.vstack([SHIFT, SPECTRA[:count]]).T.tolist()]
    text = "\n".join(lines) + "\n"
    return text.replace(".", ",") if comma else text


@pytest.mark.parametrize("count", [2, 3, 5])
@pytest.mark.parametrize("separator, comma", [("\t", False), (",", False), (";", False), (";", True), ("\t", True), ("  ", False)])
def test_a_table_with_one_spectrum_per_column(count, separator, comma):
    title = separator != "  "
    mode, name, names, shifts, spectra = _load(_by_column(count, separator, title, comma))
    assert (mode, name) == ("collection", "Table, one spectrum per column")
    assert names == (NAMES[:count] if title else None)
    np.testing.assert_array_equal(shifts, np.broadcast_to(SHIFT, (count, 60)))
    np.testing.assert_array_equal(spectra, SPECTRA[:count])


def test_a_table_as_origin_writes_it():
    """Long name, unit and comment above the numbers; an axis for every spectrum, and not all of them as long."""
    lines = ["Raman shift\tIntensity\t\tRaman shift\tIntensity", "cm-1\ta.u.\t\tcm-1\ta.u.", "\tfirst flake\t\t\tsecond flake"]
    for n in range(60):
        first = f"{SHIFT[n]}\t{SPECTRA[0, n]}" if n < 45 else "\t"
        lines.append(f"{first}\t\t{SHIFT[n] + 0.7:.2f}\t{SPECTRA[1, n]}")
    mode, name, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, names) == ("collection", ["first flake", "second flake"])
    np.testing.assert_array_equal(shifts[0], SHIFT[:45])
    np.testing.assert_array_equal(spectra[0], SPECTRA[0, :45])
    np.testing.assert_allclose(shifts[1], SHIFT + 0.7)
    np.testing.assert_array_equal(spectra[1], SPECTRA[1])


@pytest.mark.parametrize("corner", ["\t\t", "x\ty\t", ""])
def test_a_map_as_labspec_writes_it(corner):
    """The Raman shifts in the first line, then x, y and the spectrum of every pixel."""
    places = [(x, y) for y in (-1.5, 0.0) for x in (-2.5, 0.0, 2.5)]
    rows = np.random.default_rng(2).normal(500, 9, (6, 60)).round(2)
    lines = ["#Laser=\t532nm", corner + "\t".join(map(str, SHIFT))]
    lines += ["\t".join(map(str, [*place, *row])) + "\t" for place, row in zip(places, rows)]
    lines += ["\t".join(["0.0", "2.5"] + 60 * ["0"])]           # the map was stopped here
    data, mode, name, metadata = _parse_file_content("\n".join(lines), "Auto", None)
    assert (mode, name, metadata) == ("map", "Table, one spectrum per row", {})
    assert [tuple(place) for place in data[["x", "y"]].drop_duplicates().to_numpy()] == places
    np.testing.assert_array_equal(data["Intensity"].to_numpy().reshape(6, 60), rows)
    np.testing.assert_array_equal(data["Raman_shift"].to_numpy().reshape(6, 60)[3], SHIFT)


def test_a_series_as_labspec_writes_it():
    """One number before every spectrum, its time: the spectra have no place on a map."""
    times = np.round(5.03 * np.arange(5), 2)
    lines = ["\t" + "\t".join(map(str, SHIFT))] + ["\t".join(map(str, [t, *row])) for t, row in zip(times, SPECTRA)]
    mode, name, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, name) == ("collection", "Table, one spectrum per row")
    assert names == ["0.0", "5.03", "10.06", "15.09", "20.12"]
    np.testing.assert_array_equal(spectra, SPECTRA)


@pytest.mark.parametrize("columns", [3, 5])
def test_a_map_as_witec_writes_it(columns):
    """A spectrum per column, with the pixel in its name."""
    names = [f"Scan 1 Spec.Data 1 ({n % columns}/{n // columns})" for n in range(2 * columns)]
    spectra = np.random.default_rng(3).normal(500, 9, (2 * columns, 60)).round(2)
    lines = ["\t".join(["X-Axis", *names]), "\t".join(["rel. 1/cm"] + 2 * columns * ["CCD cts"])]
    lines += ["\t".join(map(str, row)) for row in np.vstack([SHIFT, spectra]).T.tolist()]
    data, mode, name, metadata = _parse_file_content("\n".join(lines), "Auto", None)
    assert (mode, name, metadata) == ("map", "Table, one spectrum per column", {})
    for n, spectrum in enumerate(spectra):
        pixel = data[(data["x"] == n % columns) & (data["y"] == n // columns)]
        np.testing.assert_array_equal(pixel["Intensity"], spectrum)


def test_spectra_without_positions_can_be_laid_out_as_a_map():
    lines = ["\t".join(map(str, row)) for row in np.vstack([SHIFT, *3 * [SPECTRA[:4]]]).T.tolist()]
    text = "\n".join(lines)
    data, mode, name, metadata = _parse_file_content(text, "Auto", None, "map", 4)
    assert (mode, metadata) == ("map", {})
    assert [tuple(place) for place in data[["x", "y"]].drop_duplicates().to_numpy()] == [(x, y) for y in range(3) for x in range(4)]
    assert _load(text)[0] == _load(text, "collection", None)[0] == "collection"
    assert _load(_by_column(5).replace("bulk", "5L"), "auto", 5)[0] == "collection"      # a width without "map"
    square = "\n".join("\t".join(line.split("\t")[:10]) for line in lines)
    data, mode, *_ = _parse_file_content(square, "Auto", None, "map", None)
    assert (mode, data["x"].max(), data["y"].max()) == ("map", 2, 2)
    with pytest.raises(ValueError, match="12 spectra into a square map. Map widths that divide 12 spectra evenly: 2, 3, 4, 6"):
        _load(text, "map", None)
    with pytest.raises(ValueError, match="12 spectra into a map 5 pixels wide"):
        _load(text, "map", 5)


def test_repeated_places_are_no_map():
    lines = ["\t\t" + "\t".join(map(str, SHIFT))] + ["\t".join(map(str, [3, 7, *row])) for row in SPECTRA]
    mode, _, _, _, spectra = _load("\n".join(lines))
    assert mode == "collection"
    np.testing.assert_array_equal(spectra, SPECTRA)


@pytest.mark.parametrize("columns", [None, NAMES, [77, 100, 150, 200, 295], range(1, 6), "many"])
@pytest.mark.parametrize("turned", [False, True])
def test_a_table_of_pandas_is_read_both_ways(columns, turned):
    """The spectra may be called by numbers, even by as many as an axis has: the Raman shift is found anyway."""
    values = np.tile(SPECTRA, (3, 1)) if columns == "many" else SPECTRA
    names = np.arange(-70, 80, 10) if columns == "many" else columns
    table = pd.DataFrame(values.T, index=SHIFT, columns=names)
    out = io.StringIO()
    (table.T if turned else table).to_csv(out)
    mode, name, names, shifts, spectra = _load(out.getvalue())
    assert mode == "collection"
    np.testing.assert_array_equal(spectra, values)
    np.testing.assert_array_equal(shifts[0], SHIFT)
    assert name == f"Table, one spectrum per {'row' if turned else 'column'}"
    expected = None if columns is None else [str(n) for n in (np.arange(-70, 80, 10) if columns == "many" else columns)]
    assert names == expected


@pytest.mark.parametrize("slope", [-4.0, 4.0])
@pytest.mark.parametrize("title", [None, "Raman shift,raw,baseline,corrected"])
def test_a_baseline_is_not_the_axis_of_the_next_spectrum(slope, title):
    """A spectrum with its baseline and their difference: an even number of columns, and two that only go one way."""
    baseline = (900 + slope * np.arange(60)).round(1)
    columns = [SHIFT, SPECTRA[0] + baseline, baseline, SPECTRA[0]]
    lines = ([title] if title else []) + [",".join(map(str, row)) for row in np.vstack(columns).T.round(2).tolist()]
    mode, _, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, names) == ("collection", ["raw", "baseline", "corrected"] if title else None)
    np.testing.assert_allclose(spectra, columns[1:])
    np.testing.assert_array_equal(shifts, 3 * [SHIFT])


def test_two_windows_of_a_spectrum_are_two_spectra():
    """Axes that have nothing in common, with the same title."""
    lines = ["Raman Shift (cm-1);A;Raman Shift (cm-1);B"]
    lines += [f"{s};{a};{s + 2400:.2f};{b}" for s, a, b in zip(SHIFT, SPECTRA[0], SPECTRA[1])]
    mode, _, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, names) == ("collection", ["A", "B"])
    np.testing.assert_allclose(shifts, [SHIFT, SHIFT + 2400])
    np.testing.assert_array_equal(spectra, SPECTRA[:2])


def test_a_hole_in_the_first_row():
    """Nothing but a missing number: the row is still the first point of the other spectra."""
    text = _by_column(3).replace(f"\t{SPECTRA[2, 0]}\n", "\t\n", 1)
    mode, _, names, shifts, spectra = _load(text)
    assert (mode, names) == ("collection", NAMES[:3])
    np.testing.assert_array_equal(shifts[0], SHIFT)
    np.testing.assert_array_equal(shifts[2], SHIFT[1:])
    np.testing.assert_array_equal(spectra[2], SPECTRA[2, 1:])


def test_many_spectra_that_start_higher_and_higher():
    """The first row goes up as well, and the axis is as even as a series of numbers: still a spectrum per column."""
    shift = 300 + 2.0 * np.arange(60)
    spectra = SPECTRA[0] + 1000 * np.arange(12)[:, None]
    lines = ["\t".join(map(str, row)) for row in np.vstack([shift, spectra]).T.round(2).tolist()]
    mode, name, _, shifts, found = _load("\n".join(lines))
    assert (mode, name) == ("collection", "Table, one spectrum per column")
    np.testing.assert_array_equal(shifts[0], shift)
    np.testing.assert_allclose(found, spectra)


def test_names_are_looked_for_beside_the_numbers():
    """Words of a header are no names, wherever there are as many as spectra."""
    table = _by_column(2)
    assert _load("Laser\t532\tnm\nPower\t1.5\tmW\n" + table)[2] == NAMES[:2]
    assert _load("Raman shift  one  two\n" + _by_column(2, "  ", title=False))[2] is None    # five words, three columns
    assert _load("shift  one  two\n" + _by_column(2, "  ", title=False))[2] == ["one", "two"]


@pytest.mark.parametrize("separator", [",", "\t", " "])
def test_the_number_of_the_row_before_another_layout(separator):
    """What pandas writes unless it is told not to: neither a table nor an axis."""
    pixels = [(x, y) for y in range(2) for x in range(3)]
    values = np.random.default_rng(4).normal(500, 9, (6, 60)).round(2)
    points = [(x, y, s, v) for (x, y), row in zip(pixels, values) for s, v in zip(SHIFT, row)]
    title = "" if separator == " " else separator.join(["", "x", "y", "Raman_shift", "Intensity"]) + "\n"
    text = title + "\n".join(separator.join(map(str, [n, *point])) for n, point in enumerate(points))
    data, mode, name, _ = _parse_file_content(text, "Auto", None)
    assert mode == "map"
    np.testing.assert_array_equal(data["Intensity"].to_numpy().reshape(6, 60), values)
    one = "\n".join(separator.join(map(str, [n + 1, *point[2:]])) for n, point in enumerate(points[:180]))
    mode, _, _, shifts, spectra = _load(one)
    assert mode == "collection"
    np.testing.assert_array_equal(shifts, 3 * [SHIFT])
    np.testing.assert_array_equal(spectra, values[:3])


PLACES = [(x, y) for y in (0.0, 1.5) for x in (3.0, 4.5)]
A_MAP = pd.concat([pd.DataFrame({"x": x, "y": y, "shift": SHIFT, "intensity": row}) for (x, y), row in zip(PLACES, SPECTRA)])


def _is_the_map(text, rows=slice(None)):
    data, mode, *_ = _parse_file_content(text, "Auto", None)
    assert mode == "map"
    assert sorted(map(tuple, data[["x", "y"]].drop_duplicates().to_numpy())) == sorted(PLACES)
    data = data.sort_values(["y", "x"], kind="stable")
    np.testing.assert_array_equal(data["Raman_shift"].to_numpy().reshape(4, -1), 4 * [SHIFT[rows]])
    np.testing.assert_array_equal(data["Intensity"].to_numpy().reshape(4, -1), SPECTRA[:4, rows])


@pytest.mark.parametrize("header", [True, False])
@pytest.mark.parametrize("separator", [",", "\t", ";"])
def test_the_numbers_of_the_rows_need_not_follow_each_other(separator, header):
    """The rows of a table that pandas put together, cropped or sorted keep the numbers they had."""
    write = dict(sep=separator, header=header)
    _is_the_map(A_MAP.to_csv(**write))
    whole = A_MAP.reset_index(drop=True)
    _is_the_map(whole[whole["shift"] >= SHIFT[12]].to_csv(**write), slice(12, None))
    turned = whole.iloc[::-1].reset_index(drop=True)            # from the highest Raman shift to the lowest
    _is_the_map(turned.to_csv(**write), slice(None, None, -1))
    _is_the_map(turned.iloc[::-1].to_csv(**write))


def test_a_raman_shift_in_whole_numbers_is_no_number_of_a_row():
    """300, 301, 302… and then spectra that rise as evenly as a Raman shift."""
    shift, rising = np.arange(300, 360), np.round(50 + 1.7 * np.arange(60) + 0.01 * np.arange(60) ** 2, 2)
    for count in (2, 3, 4):
        spectra = rising * np.arange(1, count + 1)[:, None]
        text = "\n".join("\t".join(f"{value:.10g}" for value in row) for row in np.vstack([shift, spectra]).T)
        mode, _, _, shifts, found = _load(text)
        assert mode == "collection"
        np.testing.assert_array_equal(shifts, count * [shift])
        np.testing.assert_allclose(found, spectra)


def test_a_cosmic_ray_on_a_spectrum_that_rises():
    """It rises like a Raman shift, and falls once: not the next spectrum of a map whose rows are numbered 300, 302…"""
    rising = 50 + 1.7 * np.arange(60)
    rising[30] += 5000
    rows = np.vstack([np.arange(300, 420, 2), SPECTRA[0], SPECTRA[1], rising, SPECTRA[2]]).T.tolist()
    mode, _, _, shifts, found = _load("\n".join("\t".join(f"{value:.10g}" for value in row) for row in rows))
    assert mode == "collection"
    np.testing.assert_array_equal(shifts, 4 * [np.arange(300, 420, 2)])
    np.testing.assert_allclose(found, [SPECTRA[0], SPECTRA[1], rising, SPECTRA[2]])


def test_one_spectrum_with_the_numbers_of_the_rows_and_its_place():
    """It used to be a table of four spectra: x, y, the Raman shift and the intensity."""
    for first in (0, 1):
        one = A_MAP.iloc[:60].set_axis(np.arange(60) + first)
        for table in (one, one.drop(columns="y")):
            for header in (True, False):
                mode, _, names, shifts, spectra = _load(table.to_csv(header=header))
                assert (mode, names, len(shifts)) == ("single", None, 1)
                np.testing.assert_array_equal(shifts[0], SHIFT)
                np.testing.assert_array_equal(spectra[0], SPECTRA[0])


@pytest.mark.parametrize("separator, comma", [(",", False), ("\t", False), (";", True)])
def test_the_numbers_of_the_columns_are_no_point(separator, comma):
    """pandas writes them above a table without names."""
    decimal = "," if comma else "."
    one = pd.DataFrame(np.column_stack([SHIFT, SPECTRA[0]]))
    several = pd.DataFrame(np.vstack([SHIFT, SPECTRA]).T)
    write = dict(index=False, sep=separator, decimal=decimal)
    mode, _, _, shifts, spectra = _load("# a comment\n" + one.to_csv(**write))
    assert mode == "single"
    np.testing.assert_array_equal(shifts, [SHIFT])
    np.testing.assert_array_equal(_load(several.to_csv(**write))[4], SPECTRA)
    _is_the_map(A_MAP.set_axis(range(4), axis=1).to_csv(**write))
    # A spectrum per row, and nothing but the numbers of its points: the axis is all there is.
    table = pd.DataFrame(SPECTRA).to_csv(sep=separator, decimal=decimal)
    assert table.startswith(f"{separator}0{separator}1{separator}2")
    _, _, _, shifts, spectra = _load(table)
    np.testing.assert_array_equal(shifts, 5 * [np.arange(60)])
    np.testing.assert_array_equal(spectra, SPECTRA)
    # Where the others follow it closely it is a point: 0, 1 and then 0.5, 7.
    axis = 0.5 * np.arange(60)
    counts = np.r_[1, SPECTRA[0, 1:]]
    np.testing.assert_array_equal(_load("\n".join(f"{a:g}{separator}{b:g}" for a, b in zip(axis, counts)))[3], [axis])


def _quoted(row, separator=","):
    return separator.join(f'"{cell}"' for cell in row)


def test_numbers_in_quotation_marks():
    rows = np.column_stack([SHIFT, SPECTRA[0]]).tolist()
    every_cell = "\n".join(map(_quoted, [["shift", "intensity"], *rows]))
    # A spreadsheet where a comma is the decimal mark, and separates the cells too: "300,5","812,4" but 301,812.
    cell = lambda value: f'"{value:g}"'.replace(".", ",") if value % 1 else f"{value:g}"
    spreadsheet = "\n".join(["Raman shift,Counts", *(",".join(map(cell, row)) for row in rows)])
    r = "\n".join(['"";"shift";"intensity"', *(f'"{n}";{a};{b}'.replace(".", ",") for n, (a, b) in enumerate(rows, 1))])
    for text in (every_cell, spreadsheet, r):
        mode, _, _, shifts, spectra = _load(text)
        assert mode == "single"
        np.testing.assert_array_equal(shifts, [SHIFT])
        np.testing.assert_array_equal(spectra, SPECTRA[:1])
    _is_the_map("\n".join(map(_quoted, A_MAP.to_numpy().tolist())))


def test_a_comma_for_the_thousands():
    counts = np.round(SPECTRA[0] * 7)
    text = "\n".join(["Raman shift,Counts", *(f'{a},"{b:,.0f}"' if b >= 1000 else f"{a},{b:.0f}" for a, b in zip(SHIFT, counts))])
    assert 'Counts\n300.0,"1,' in text
    mode, _, _, shifts, spectra = _load(text)
    assert mode == "single"
    np.testing.assert_array_equal(shifts, [SHIFT])
    np.testing.assert_array_equal(spectra, [counts])


def test_names_with_the_separator_in_them():
    names = ["1L, annealed", "2L, \"as grown\"", "bulk"]
    table = pd.DataFrame(dict(zip(["shift", *names], np.vstack([SHIFT, SPECTRA[:3]]))))
    assert _load(table.to_csv(index=False))[2] == ["1L, annealed", '2L, "as grown', "bulk"]
    assert _load(table.to_csv(index=False, sep=" "))[2] == ["1L, annealed", '2L, "as grown', "bulk"]
    # R writes no name above the numbers of the rows.
    lines = [_quoted(["shift", *names[::2]], " "), *(f'"{n}" {a} {b} {c}' for n, (a, b, c) in enumerate(zip(SHIFT, *SPECTRA[:2]), 1))]
    for separator in (" ", "\t"):
        mode, _, given, shifts, _ = _load("\n".join(lines).replace("1L, annealed", "1L").replace(" ", separator))
        assert (mode, given) == ("collection", ["1L", "bulk"])
        np.testing.assert_array_equal(shifts, 2 * [SHIFT])


def test_a_table_without_its_raman_shift_is_refused():
    """Three spectra, or four, as the columns "index, shift, intensity" or "x, y, shift, intensity" would be nonsense."""
    for count in (3, 4):
        table = pd.DataFrame(SPECTRA[:count].T)
        for header in (True, False):
            with pytest.raises(ValueError, match="spectra of one or two points. Expected 2 columns"):
                _parse_file_content(table.to_csv(index=False, header=header and list("abcd"[:count])), "Auto", None)


@pytest.mark.parametrize("down", [False, True])
@pytest.mark.parametrize("between", ["", "\n"])
def test_spectra_one_after_the_other(between, down):
    """Without an empty line between them they used to become one spectrum, the mean of them all."""
    order = slice(None, None, -1) if down else slice(None)
    text = between.join("".join(f"{s}\t{v}\n" for s, v in zip(SHIFT[order], row[order])) for row in SPECTRA)
    mode, _, _, shifts, spectra = _load(text)
    assert mode == "collection"
    np.testing.assert_array_equal(shifts, 5 * [SHIFT[order]])
    np.testing.assert_array_equal(spectra, SPECTRA[:, order])


def test_windows_that_overlap_are_one_spectrum():
    parts = [(SHIFT + 100 * n, SPECTRA[n]) for n in range(3)]        # 112 cm-1 wide each
    text = "\n".join(f"{s:.2f} {v}" for shift, row in parts for s, v in zip(shift, row))
    mode, _, _, shifts, _ = _load(text)
    assert (mode, len(shifts[0])) == ("single", 180)


@pytest.mark.parametrize("titles, columns", [
    (None, ["number", "shift", "y"]), (None, ["part", "shift", "y"]),
    ("Wavelength (nm);Raman shift (cm-1);Counts", ["nm", "shift", "y"]), (None, ["nm", "shift", "y"]),
    ("Raman shift (cm-1);Wavelength (nm);Counts", ["shift", "nm", "y"]), ("Raman shift (cm-1);Wavenumber (cm-1);Counts", ["shift", "absolute", "y"]),
    ("Pixel;Wavelength;Wavenumber;Raman Shift;Counts", ["number", "nm", "absolute", "shift", "y"]), (None, ["number", "nm", "absolute", "shift", "y"]),
])
def test_other_axes_beside_the_raman_shift(titles, columns):
    """The number of the point, or its wavelength: still one spectrum."""
    made = {"number": np.arange(60), "shift": SHIFT, "nm": (1e7 / (1e7 / 532 - SHIFT)).round(3), "y": SPECTRA[0],
            "absolute": (1e7 / 532 - SHIFT).round(2), "part": np.arange(57, 117)}
    lines = [titles] if titles else []
    lines += [";".join(map(str, row)) for row in zip(*(made[name].tolist() for name in columns))]
    mode, _, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, names) == ("single", None)
    np.testing.assert_array_equal(shifts[0], SHIFT)
    np.testing.assert_array_equal(spectra[0], SPECTRA[0])


def test_two_windows_far_from_each_other_have_an_axis_each():
    lines = ["Wavenumber;Low;Wavenumber;High", *(f"{s};{a};{s + 2000:.2f};{b}" for s, a, b in zip(SHIFT, *SPECTRA[:2]))]
    mode, _, names, shifts, spectra = _load("\n".join(lines))
    assert (mode, names) == ("collection", ["Low", "High"])
    np.testing.assert_allclose(shifts, [SHIFT, SHIFT + 2000])
    np.testing.assert_array_equal(spectra, SPECTRA[:2])


@pytest.mark.parametrize("titles", [None, "x;baseline;raw;corrected", "Wavenumber;Baseline;Raw;Corrected"])
@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("shift", [SHIFT, np.arange(300.0, 360.0)])
def test_a_baseline_that_only_falls_is_no_axis(titles, numbered, shift):
    baseline = np.round(400 + 900 * np.exp(-np.arange(60) / 25), 1)
    columns = [shift, baseline, SPECTRA[0], SPECTRA[1]]
    lines = [titles] if titles else []
    if numbered:
        columns, lines = [np.arange(1, 61), *columns], ["number;" + titles] if titles else []
    mode, _, names, shifts, spectra = _load("\n".join([*lines, *(";".join(map(str, row)) for row in zip(*(c.tolist() for c in columns)))]))
    assert (mode, names) == ("collection", titles and titles.split(";")[1:])
    np.testing.assert_array_equal(shifts, 3 * [shift])
    np.testing.assert_array_equal(spectra, columns[-3:])


def test_the_other_layouts_are_no_tables():
    pixels = [(x, y) for y in range(3) for x in range(50)]
    by_pixel = "\n".join(f"{x}\t{y}\t{s}\t{v}" for x, y in pixels for s, v in zip(SHIFT[:20], SPECTRA[0]))
    by_shift = "\n".join(f"{x}\t{y}\t{s}\t{v}" for s, v in zip(SHIFT[:20], SPECTRA[0]) for x, y in pixels)
    pair = "\n".join(f"{s} {v}" for s, v in zip(SHIFT, SPECTRA[0]))
    short = "\n".join(f"{n} {n + 1} {n * 2} {n + 3} {n}" for n in range(6))
    for text in (by_pixel, by_shift, pair, short, "", "nothing\nat all\n"):
        assert read_table(text) is None
    for text in (by_pixel, by_shift):
        data, mode, name, _ = _parse_file_content(text, "Auto", None)
        assert (mode, name, data.groupby(["x", "y"]).ngroups) == ("map", "Standard", 150)


def test_the_names_reach_the_page_and_stay_with_the_spectra(client):
    answer = client.post("/api/data/upload", files={"file": ("flakes.txt", _by_column(5).encode())}, data={"downsample": "2"})
    assert answer.status_code == 200, answer.text
    info = client.get("/api/data/info").json()
    assert (info["data_mode"], info["num_spectra"], info["x_range"]) == ("collection", 3, [0, 2])
    assert info["spectrum_names"] == NAMES[::2]      # counted as on every page, without a gap
    for number, spectrum in enumerate(SPECTRA[::2]):
        assert client.get(f"/api/data/spectrum?x={number}&y=0").json()["intensity"] == spectrum.tolist()


@pytest.fixture
def named(client):
    """Six spectra of two kinds that have names, and a fit of the fourth."""
    names = ["1L a", "bulk a", "1L b", "bulk <b>", "1L c", "=bulk c"]
    spectra = [200 + 900 / (1 + ((SHIFT - (384 if name.startswith("1L") else 340)) / 4) ** 2) + n for n, name in enumerate(names)]
    lines = [";".join(["Raman shift", *names])] + [";".join(map(str, row)) for row in np.vstack([SHIFT, spectra]).T.tolist()]
    load(client, "\n".join(lines).encode())
    client.post("/api/data/set-sample", json={"x": 3, "y": 0})
    fitted = client.post("/api/fitting/fit", json={"num_peaks": 1, "peaks": [{"position": 340, "amplitude": 900, "width": 8}]})
    assert fitted.status_code == 200, fitted.text
    return names


def test_the_names_are_in_the_figures_and_in_the_workbook(client, named):
    matrix = build(client)["feature_matrix_id"]
    clusters = run(client, "clustering", feature_matrix_id=matrix, algorithm="kmeans", k=2)["model_id"]
    mixture = run(client, "decomposition", feature_matrix_id=matrix, method="vca", n_components=2)

    points = figure(client, clusters, "source_scatter")
    shown = [html.escape(name) for name in named]    # Plotly makes a "<b>" bold
    for trace in points["data"]:
        assert trace["text"] == [name for _, name in trace["customdata"]] == [shown[number] for number, _ in trace["customdata"]]
        assert trace["mode"] == "markers+text"
        assert trace["hovertemplate"].startswith("spectrum #%{customdata[0]} · %{customdata[1]}<br>")
    assert sorted(sorted(trace["text"]) for trace in points["data"]) == [shown[::2], sorted(shown[1::2])]
    axis = figure(client, mixture["model_id"], "abundances")["layout"]["xaxis"]
    assert axis["ticktext"] == shown and axis["tickvals"] == list(range(6))
    rows = sheets(client, clusters)[1]["Spectra"]
    assert rows[0][:3] == ["Spectrum", "Name", "Cluster"] and [row[1] for row in rows[1:]] == named
    purest = next(fact["value"] for fact in mixture["facts"] if fact["label"] == "Purest spectra")
    assert sum(name in purest for name in named) == 2


def test_the_fit_and_the_assistant_say_which_spectrum(client, named):
    book = openpyxl.load_workbook(io.BytesIO(client.post("/api/fitting/export-results", json={}).content))
    info, conditions = ({row[0].value: row[1].value for row in book[sheet].iter_rows()} for sheet in ("Fit info", "Fit conditions"))
    assert info["Sample name"] == "bulk <b>"
    assert conditions["Spectrum"] == "#3 · bulk <b>" and conditions["Spectrum chosen by"] == "the user"
    assert not any("µm" in str(title) for title in conditions)
    ask = lambda function: client.post("/api/assistant/run", json={"function": function, "screen": {}}).json()["text"]
    assert "Fit of the spectrum #3 (bulk \\<b\\>)." in ask("list_values")
    matrix = build(client)["feature_matrix_id"]
    run(client, "clustering", feature_matrix_id=matrix, algorithm="kmeans", k=2)
    text = ask("describe_groups")
    assert "| 1L a, 1L b, 1L c |" in text and "| bulk a, bulk \\<b\\>, =bulk c |" in text


def test_the_names_of_two_markers_close_to_each_other_do_not_overlap():
    columns = np.array([[-18.0, -17.0, 6.0, 6.5, 17.0], [2.7, 1.8, 13.0, -8.0, -1.0]])
    assert _sides(columns, ["bulk B", "bulk A", "bilayer", "trilayer", "monolayer A"]) == ["top center", "bottom center"] + ["top center"] * 3
    assert _sides(np.zeros((2, 2)), ["a", "b"]) == ["top center"] * 2           # one on the other: nothing can help


@pytest.mark.parametrize("spectra", [40, 41])
def test_names_are_written_where_they_can_be_read(client, spectra):
    names = [f"flake {n} of the second substrate" for n in range(spectra)]
    table = pd.DataFrame(np.tile(SPECTRA, (9, 1)).T[:, :spectra] + np.arange(spectra), index=SHIFT, columns=names)
    load(client, table.to_csv(sep="\t").encode())
    matrix = build(client)["feature_matrix_id"]
    axis = figure(client, run(client, "decomposition", feature_matrix_id=matrix, method="vca", n_components=2)["model_id"],
                  "abundances")["layout"]["xaxis"]
    points, = figure(client, run(client, "pca", feature_matrix_id=matrix, n_components=2)["model_id"], "scores_scatter")["data"]
    assert [name for _, name in points["customdata"]] == names
    if spectra == 40:
        assert axis["ticktext"] == points["text"] and points["text"][12] == "flake 12 of the second…"
    else:
        assert axis["title"]["text"] == "Spectrum #" and "ticktext" not in axis and "text" not in points


# ---------------------------------------------------------------------------
# How the numbers are written
# ---------------------------------------------------------------------------

_WHOLE = np.arange(300.0, 360.0)
_COUNTS = np.round(np.random.default_rng(3).uniform(200, 900, (16, 60)), 1)
_COUNTS[0] = np.round(_COUNTS[0])
_PLACES = [(0.5 * (n % 4), 0.5 * (n // 4)) for n in range(16)]


def _with_late_commas(kind, separator):
    """The first spectrum is at 0 and has whole Raman shifts and whole counts: 60 rows without a comma, more than
    are looked at to see how the numbers of a file are written."""
    write = lambda *numbers: separator.join(f"{number:g}".replace(".", ",") for number in numbers)
    if kind == "a column per spectrum":
        counts = np.where(_WHOLE < 355, np.round(_COUNTS), _COUNTS)
        return "\n".join(write(*row) for row in np.vstack([_WHOLE, counts]).T), counts
    spectra = []
    for n, (x, y) in enumerate(_PLACES):
        title = {"frames": f"Frame {n + 1}\n", "placed frames": f"Frame {n + 1} (Position: {write(x)};{write(y)};0)\n"}.get(kind, "")
        before = {"map": (x, y), "numbered": (n,)}.get(kind, ())
        spectra.append(title + "\n".join(write(*before, *point) for point in zip(_WHOLE, _COUNTS[n])))
    return ("\n\n" if kind == "one after the other" else "\n").join(spectra), _COUNTS


@pytest.mark.parametrize("separator", ["\t", " ", ";"])
@pytest.mark.parametrize("kind", ["map", "numbered", "one after the other", "frames", "placed frames", "a column per spectrum"])
def test_decimal_commas_that_begin_after_the_first_rows(kind, separator):
    """Three quarters of such a map used to be left out, without a word."""
    text, counts = _with_late_commas(kind, separator)
    for title in ("", "sample 12, second flake\n"):
        mode, _, _, shifts, spectra = _load(title + text)
        assert mode == ("map" if kind in ("map", "frames", "placed frames") else "collection") and len(spectra) == 16
        np.testing.assert_array_equal(shifts, np.broadcast_to(_WHOLE, (16, 60)))
        np.testing.assert_allclose(spectra, counts, rtol=1e-6)


def test_a_comma_beside_a_decimal_point_is_no_decimal_comma():
    """"1,234" in a file with points is 1234, and not 1.234."""
    rows = [f"{x}\t0\t{300 + n}\t{200 + n}" for x in (0, 1) for n in range(60)]
    rows[70] = "1\t0\t310.5\t1,234"
    _, _, _, shifts, spectra = _load("\n".join(rows))
    assert [len(shift) for shift in shifts] == [60, 60] and spectra[1][10] == max(spectra[1]) == 1234
