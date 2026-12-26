"""Tables as other programs, and people, lay them out: what a column is, its title says; without titles its numbers do.

Every file here used to be refused, or, worse, read as something else without a word.
"""
import numpy as np
import pandas as pd
import pytest

from api.routes_data import _parse_file_content
from tests.test_tables import NAMES, SHIFT, SPECTRA, _load

EVEN = np.arange(300, 360)
FLAKES = ["flake 1.1", "flake 1.2", "2026-03-04"]


def _rows(*columns, separator="\t", titles=None):
    lines = [separator.join(titles)] if titles else []
    return "\n".join([*lines, *(separator.join(map(str, row)) for row in zip(*columns))]) + "\n"


def _is(text, spectra, shift=SHIFT, names=None, mode=None):
    found, _, given, shifts, values = _load(text)
    assert (found, given) == (mode or ("single" if len(spectra) == 1 else "collection"), names)
    assert len(values) == len(spectra)
    for one, other, axis in zip(values, spectra, shifts):
        np.testing.assert_allclose(axis, shift)
        np.testing.assert_allclose(one, other)


# --- the same point, called in another way ---------------------------------

WAVELENGTH = 1e7 / (1e7 / 532 - SHIFT)


@pytest.mark.parametrize("name, beside", {
    "numbers with gaps": np.delete(np.arange(64), [7, 8, 30, 41]), "pixels that count down": np.arange(59, -1, -1),
    "a part of the pixels": np.arange(57, 117), "nm": WAVELENGTH.round(3), "µm": (WAVELENGTH / 1000).round(6), "eV": (1239.842 / WAVELENGTH).round(5),
    "meV": (SHIFT * 0.1239842).round(3), "THz": (SHIFT * 0.0299792458).round(4), "wavenumber": (1e7 / 532 - SHIFT).round(2),
}.items())
def test_another_name_of_the_point_is_no_spectrum(name, beside):
    _is(_rows(beside, SHIFT, SPECTRA[0]), SPECTRA[:1])
    _is(_rows(beside, SHIFT, *SPECTRA[:3]), SPECTRA[:3])
    titles = [name, "Raman shift (cm-1)", *NAMES[:3]]
    _is(_rows(beside, SHIFT, *SPECTRA[:3], titles=titles), SPECTRA[:3], names=NAMES[:3])


def test_the_raman_shift_may_be_the_last_column():
    _is(_rows(SPECTRA[0], SHIFT), SPECTRA[:1])
    _is(_rows(SPECTRA[0], SHIFT, titles=["Intensity", "Raman shift"]), SPECTRA[:1])
    _is(_rows(*SPECTRA[:2], SHIFT, titles=["A", "B", "Raman shift"]), SPECTRA[:2], names=["A", "B"])


@pytest.mark.parametrize("title", ["RS 2", "k", "", "Wavenumber (cm-1)", "x"])
def test_an_axis_for_every_spectrum_whatever_it_is_called(title):
    other = (SHIFT + 0.7).round(2)
    text = _rows(SHIFT, SPECTRA[0], other, SPECTRA[1], titles=["Raman shift", "A", title, "B"])
    mode, _, names, shifts, spectra = _load(text)
    assert (mode, names) == ("collection", ["A", "B"])
    np.testing.assert_allclose(shifts, [SHIFT, other])
    np.testing.assert_allclose(spectra, SPECTRA[:2])


@pytest.mark.parametrize("titles", [None, ["Raman shift", "raw", "background", "corrected"]])
def test_a_baseline_that_rises_like_a_raman_shift(titles):
    baseline = (900 + 1.9 * np.arange(60) - 0.003 * np.arange(60) ** 2).round(1)
    columns = [SPECTRA[0] + baseline, baseline, SPECTRA[0]]
    _is(_rows(SHIFT, *(column.round(1) for column in columns), titles=titles), columns, names=titles and titles[1:])


@pytest.mark.parametrize("index", [None, "index"])
@pytest.mark.parametrize("name", ["baseline", "Background", "bkg", "Untergrund", "linea di base", "fond"])
def test_a_baseline_beside_a_raman_shift_without_a_title(name, index):
    """``DataFrame(..., index=shift).to_csv()``: whole numbers without a title, which could be those of the rows."""
    baseline = 900 - 1.9 * EVEN
    table = pd.DataFrame({name: baseline, "raw": SPECTRA[0]}, index=pd.Index(EVEN, name=index))
    _is(table.to_csv(), [baseline, SPECTRA[0]], shift=EVEN, names=[name, "raw"])
    _is(table[["raw", name]].to_csv(), [SPECTRA[0], baseline], shift=EVEN, names=["raw", name])


def test_a_spectrum_that_rises_twice_is_one():
    rises_twice = np.concatenate([np.arange(500, 1100, 20), np.arange(700, 1600, 30)]).astype(float)
    table = pd.DataFrame({"shift": SHIFT, "intensity": rises_twice}, index=np.arange(4, 64))
    _is(table.to_csv(), [rises_twice])
    table.insert(0, "y", 2.0)
    table.insert(0, "x", 0.5)
    _is(table.to_csv(), [rises_twice])


def test_a_raman_shift_with_too_few_digits():
    """200, 200, 201: its title says what it is."""
    shift = np.repeat(np.arange(200, 230), 2)
    mode, _, names, shifts, _ = _load(_rows(shift, *SPECTRA[:2], titles=["Raman shift", "A", "B"]))
    assert (mode, names) == ("collection", ["A", "B"])
    assert sorted(set(shifts[0])) == list(range(200, 230))


# --- one point per row ------------------------------------------------------

@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("titled", [False, True])
def test_a_table_that_pandas_or_r_made_long(titled, numbered):
    """The name of the spectrum in every row: ``melt()`` puts it between the Raman shift and the intensity."""
    wide = pd.DataFrame(SPECTRA.T, columns=NAMES)
    wide.insert(0, "Raman shift", SHIFT)
    long = wide.melt("Raman shift", var_name="sample", value_name="Intensity")
    for columns in (long.columns, ["sample", "Raman shift", "Intensity"]):
        for table in (long, long.sort_values("Raman shift", kind="stable")):
            for separator in ",;\t":
                _is(table[list(columns)].to_csv(index=numbered, header=titled, sep=separator), SPECTRA, names=NAMES)


@pytest.mark.parametrize("titles", [None, ["Raman shift", "Intensity", "X", "Y"]])
def test_a_map_with_its_columns_in_another_order(titles):
    places = [(x, y) for y in (0.0, 1.5) for x in (3.0, 4.5)]
    rows = [(s, v, x, y) for (x, y), row in zip(places, SPECTRA) for s, v in zip(SHIFT, row)]
    data, mode, *_ = _parse_file_content(_rows(*zip(*rows), titles=titles), "Auto", None)
    assert data["Intensity"].to_numpy().reshape(4, 60).tolist() == SPECTRA[:4].tolist()
    if titles:                                                  # without them nobody can say which one is x
        assert mode == "map" and list(map(tuple, data[["x", "y"]].drop_duplicates().to_numpy())) == places


def test_the_titles_say_which_is_x():
    rows = [(n, y, x, s, v) for n, (y, x, s, v) in enumerate((y, x, s, v) for y in (0, 1) for x in (5, 6, 7) for s, v in zip(SHIFT, SPECTRA[x - 5]))]
    data, mode, *_ = _parse_file_content(_rows(*zip(*rows), separator=",", titles=["", "y", "x", "shift", "counts"]), "Auto", None)
    assert mode == "map" and sorted(data["x"].unique()) == [5, 6, 7] and sorted(data["y"].unique()) == [0, 1]


def test_a_table_of_lightfield():
    """The row and the column of the detector, and not the ones of the table."""
    rows = [(row, column, wave, counts) for row in range(3) for column, (wave, counts) in enumerate(zip(SHIFT, SPECTRA[row]))]
    _is(_rows(*zip(*rows), separator=",", titles=["Row", "Column", "Wavelength", "Intensity"]), SPECTRA[:3])


def test_a_map_of_wire():
    """Two tabs between the titles, one between the numbers."""
    rows = [(x, y, s, v) for y in (0.0, 1.5) for x in (3.0, 4.5) for s, v in zip(SHIFT[::-1], SPECTRA[0][::-1])]
    data, mode, *_ = _parse_file_content("#X\t\t#Y\t\t#Wave\t\t#Intensity\n" + _rows(*zip(*rows)), "Auto", None)
    assert (mode, data.groupby(["x", "y"]).ngroups, len(data)) == ("map", 4, 240)


@pytest.mark.parametrize("numbers", ["none", "above", "both"])
@pytest.mark.parametrize("first", [0.0, 5.0, 300.0])
def test_the_numbers_of_the_columns_above_a_map(first, numbers):
    """The Raman shifts may begin close to the 2 that stands above them."""
    shift = first + 1.9 * np.arange(60)
    table = pd.concat([pd.DataFrame({"x": x, "y": 2.0, "shift": shift, "i": row}) for x, row in zip((0.5, 1.5, 2.5), SPECTRA)])
    text = table.set_axis(range(4), axis=1).to_csv(index=numbers == "both", header=numbers != "none")
    data, *_ = _parse_file_content(text, "Auto", None)
    assert (len(data), data.groupby(["x", "y"]).ngroups) == (180, 3)
    np.testing.assert_allclose(data["Intensity"].to_numpy().reshape(3, 60), SPECTRA[:3])


def test_spectra_that_do_nothing_but_rise():
    rising = np.cumsum(np.random.default_rng(5).uniform(1, 9, (2, 60)), axis=1).round(1)
    rows = [(n, k, s, v) for n, (k, s, v) in enumerate((k, s, v) for k in range(2) for s, v in zip(SHIFT, rising[k]))]
    _is(_rows(*zip(*rows), titles=["", "n", "shift", "intensity"]), rising)
    _is(_rows(range(60), SHIFT, rising[0]), rising[:1])


# --- several spectra at one place -------------------------------------------

@pytest.mark.parametrize("write", [
    lambda s, v, n: "".join(f"3.5\t7\t{a}\t{b}\n" for a, b in zip(s, v)),
    lambda s, v, n: f"Frame {n + 1} (Position: 3.5;7;0)\n" + "".join(f"{a}\t{b}\n" for a, b in zip(s, v)),
    lambda s, v, n: f"Frame {n + 1} (Position: 3.5;7;{n})\n" + "".join(f"{a}\t{b}\n" for a, b in zip(s, v)),     # a depth profile
])
def test_a_series_at_one_place_is_not_averaged(write):
    mode, _, _, shifts, spectra = _load("".join(write(SHIFT, row, n) for n, row in enumerate(SPECTRA)))
    assert mode == "collection"
    np.testing.assert_array_equal(shifts, 5 * [SHIFT])
    np.testing.assert_array_equal(spectra, SPECTRA)


def test_a_pixel_that_was_measured_twice_leaves_a_map_a_map():
    places = [(x, y) for y in range(4) for x in range(5)] + [(4, 3)]
    values = np.random.default_rng(6).normal(500, 9, (21, 60)).round(2)
    lines = ["\t\t" + "\t".join(map(str, SHIFT))] + ["\t".join(map(str, [*place, *row])) for place, row in zip(places, values)]
    data, mode, _, metadata = _parse_file_content("\n".join(lines), "Auto", None)
    assert (mode, metadata, data.groupby(["x", "y"]).ngroups) == ("map", {}, 20)


def test_windows_of_one_spectrum_and_of_two():
    """The spectrometer may measure the high one first. Two samples, each of them in two windows, are two spectra."""
    high = SHIFT + 2400
    one = [(s, v) for shift, row in ((high, SPECTRA[0]), (SHIFT, SPECTRA[1])) for s, v in zip(shift, row)]
    mode, _, _, shifts, _ = _load(_rows(*zip(*one)))
    assert (mode, len(shifts[0])) == ("single", 120)
    for order in ((SHIFT, high), (high, SHIFT)):
        two = [(s, v) for sample in range(2) for n, shift in enumerate(order) for s, v in zip(shift, SPECTRA[2 * sample + n])]
        mode, _, _, shifts, spectra = _load(_rows(*zip(*two)))
        assert (mode, [len(shift) for shift in shifts]) == ("collection", [120, 120])
        assert sorted(spectra[1]) == sorted([*SPECTRA[2], *SPECTRA[3]])


# --- a spectrum per row, or per column ---------------------------------------

@pytest.mark.parametrize("write", ["X{}", "{} cm-1", "{}"])
def test_the_raman_shifts_as_names_of_columns(write):
    """R puts an X before a number that is the name of a column."""
    beside = pd.DataFrame({"flake": ["a", "b", "c", "d", "e"], "layers": [1, 1, 2, 2, 9], "power (mW)": 0.5, "seconds": 30})
    table = pd.concat([beside, pd.DataFrame(SPECTRA, columns=[write.format(s) for s in SHIFT])], axis=1)
    mode, _, names, shifts, spectra = _load(table.to_csv(index=False))
    assert mode == "collection" and [name.split(", ")[0] for name in names] == list("abcde")
    np.testing.assert_allclose(shifts, 5 * [SHIFT])
    np.testing.assert_allclose(spectra, SPECTRA)


def test_names_above_the_spectra_and_nothing_above_the_raman_shift():
    """R writes one name fewer than there are columns; Origin and people leave the corner out."""
    for names in (["1", "2", "3"], ["100", "200", "300"], NAMES[:3]):
        for separator in ";\t":
            _is(separator.join(names) + "\n" + _rows(SHIFT, *SPECTRA[:3], separator=separator), SPECTRA[:3], names=names)


@pytest.mark.parametrize("corner", ["", "0", "Raman shift"])
@pytest.mark.parametrize("names", [[5, 10, 20, 50, 100], [1, 2, 3, 4, 5], [77, 150, 200, 250, 295]])
def test_spectra_that_have_numbers_for_names(names, corner):
    """Powers, days, temperatures: the Raman shift is even here, and the names are not. Somebody may have turned the table
    and left the title of the first column where it was."""
    table = np.vstack([names, SPECTRA.T]).T.tolist()
    header = [corner, *EVEN]
    per_row = "\n".join("\t".join(map(str, row)) for row in [header, *([int(row[0]), *row[1:]] for row in table)])
    per_column = "\n".join("\t".join(map(str, row)) for row in zip(*[header, *([int(row[0]), *row[1:]] for row in table)]))
    _is(per_row, SPECTRA, shift=EVEN, names=[str(name) for name in names])
    counted = (corner, names[0]) == ("0", 1)                    # 0, 1, 2… above the columns: pandas writes that above any table
    _is(per_column, SPECTRA, shift=EVEN, names=None if counted else [str(name) for name in names])


def test_a_series_that_is_longer_than_a_spectrum():
    """Counted from 0: more spectra than points, and both as even as the other."""
    spectra = np.random.default_rng(7).normal(500, 9, (400, 60)).round(1)
    table = pd.DataFrame(spectra, columns=EVEN)
    for text in (table.to_csv(), table.T.to_csv()):
        mode, _, _, shifts, found = _load(text)
        assert (mode, len(found)) == ("collection", 400)
        np.testing.assert_array_equal(shifts[0], EVEN)
        np.testing.assert_array_equal(found, spectra)


# --- how the numbers are written ----------------------------------------------

@pytest.mark.parametrize("nothing", ["NA", "--", "#N/A", "#NV", "n/a", "NaN", ""])
def test_a_missing_number(nothing):
    """R, people, Excel and a German Excel: the point is missing in that spectrum, and nowhere else."""
    columns = [[*map(str, SHIFT)], [*map(str, SPECTRA[0])], [*map(str, SPECTRA[1])]]
    columns[1][30] = columns[1][31] = nothing
    mode, _, names, shifts, spectra = _load(_rows(*columns, separator=";", titles=["Raman shift", "A", "B"]))
    assert (mode, names, [len(shift) for shift in shifts]) == ("collection", ["A", "B"], [58, 60])
    np.testing.assert_array_equal(spectra[1], SPECTRA[1])


@pytest.mark.parametrize("thousands, decimal, separator", [
    (".", ",", ";"), (".", ",", "\t"), ("'", ".", ";"), ("’", ".", "\t"), ("\u202f", ",", ";"), ("\u00a0", ",", ";"), (",", ".", "\t"), (" ", ",", ";"),
])
def test_marks_between_the_thousands(thousands, decimal, separator):
    """1.234,5 in Italy and Germany, 1'234.5 in Switzerland, 1 234,5 in France, 1,234.5 in America."""
    write = lambda value: f"{value:,.1f}".replace(",", "#").replace(".", decimal).replace("#", thousands)
    counts = (SPECTRA[:2] * 7).round(1)
    shift = SHIFT + 800
    text = _rows(map(write, shift.round(1)), *(map(write, row) for row in counts), separator=separator, titles=["Raman shift", "A", "B"])
    _is(text, counts, shift=shift.round(1), names=["A", "B"])


def test_a_point_with_three_decimals_is_no_mark_between_thousands():
    """100.500;812,4: the shift was written by the spectrometer, the counts by a spreadsheet."""
    text = _rows((f"{s:.3f}" for s in SHIFT), (f"{v:.1f}".replace(".", ",") for v in SPECTRA[0]), separator=";")
    _is(text, SPECTRA[:1])


def test_names_with_a_point_beside_decimal_commas():
    """A name is no number: not "flake 1.1", nor a date. And 1.050,2 in quotation marks is one."""
    counts = (SPECTRA[:3] * 2).round(1)
    write = lambda value: '"' + f"{value:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".") + '"'
    text = _rows(map(write, SHIFT.round(1)), *(map(write, row) for row in counts), separator=",", titles=["Raman shift", *FLAKES])
    assert '"1.' in text
    _is(text, counts, shift=SHIFT.round(1), names=FLAKES)


def test_an_empty_line_after_every_row():
    """What becomes of a file whose ends of line were translated twice."""
    for text in (_rows(SHIFT, SPECTRA[0]), _rows(SHIFT, *SPECTRA[:3], titles=["Raman shift", *NAMES[:3]])):
        assert [part for part in _load(text.replace("\n", "\r\r\n"))[4][0]] == SPECTRA[0].tolist()
        assert [part for part in _load(text.replace("\n", "\n\n"))[4][0]] == SPECTRA[0].tolist()


def test_a_separator_before_every_row():
    text = "".join(f"\t{line}\n" for line in _rows(SHIFT, *SPECTRA[:2], titles=["Raman shift", "A", "B"]).splitlines())
    _is(text, SPECTRA[:2], names=["A", "B"])
