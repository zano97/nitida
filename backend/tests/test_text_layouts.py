"""Every plain text table a spectrometer or a spreadsheet writes is recognised by itself.

A map with four columns could only be read with tabs, and a decimal comma only next to
semicolons: an Italian or German PC writes "300,5<tab>812,4".
"""
import tracemalloc

import numpy as np
import pytest

from api.routes_data import _load_any, _parse_file_content
from io_utils import file_loader
from io_utils.file_loader import detect_format, process_custom_format

SHIFT = 300 + 0.5 * np.arange(40)
HEADER = ["x", "y", "Raman shift", "Intensity"]

TABLES = {
    2: ([(s, 100.25 + i) for i, s in enumerate(SHIFT)], "single"),
    3: ([(k, s, 100.25 + i + k) for k in range(3) for i, s in enumerate(SHIFT)], "collection"),
    4: ([(1.5 * x, 1.5 * y, s, 100.25 + i + x) for y in range(2) for x in range(3)
         for i, s in enumerate(SHIFT)], "map"),
}
MARKS = [(sep, mark) for sep in ("\t", ";", ",", ", ", " ", "   ") for mark in ".,"
         if not (mark == "," and "," in sep)]


@pytest.mark.parametrize("titles", [True, False], ids=["titles", "no-titles"])
@pytest.mark.parametrize("sep, mark", MARKS)
@pytest.mark.parametrize("columns", TABLES)
def test_a_table_is_read_whatever_separates_its_columns(tmp_path, columns, sep, mark, titles):
    rows, mode = TABLES[columns]
    lines = [sep.join(HEADER[4 - columns:])] if titles else []
    lines += [sep.join(f"{value:g}".replace(".", mark) for value in row) for row in rows]
    path = tmp_path / "export.txt"
    path.write_bytes("\r\n".join(lines).encode())
    data, found = _load_any(str(path), path.name, "Auto", None)[:2]
    assert found == mode
    assert data[["Raman_shift", "Intensity"]].to_numpy() == pytest.approx(np.array(rows)[:, -2:])
    if columns == 4:
        assert data[["x", "y"]].to_numpy() == pytest.approx(np.array(rows)[:, :2])


def frames(place):
    """Two spectra under "Frame" headers; ``place`` writes the rest of a header."""
    return lambda rows: "\n".join(f"Frame {n + 1}{place(n)}\n" + "\n".join(f"{a}\t{b}" for a, b in rows) for n in range(2))


LAYOUTS = {
    "map": lambda rows: "\n".join(f"{x}\t0\t{a}\t{b}" for x in (0, 1) for a, b in rows),
    "map, semicolons": lambda rows: "\n".join(f"{x};0;{a};{b}" for x in (0, 1) for a, b in rows),
    "frames with places": frames(lambda n: f" (Position: {n};0;0)"),
    "frames": frames(lambda n: ""),
    "numbered spectra": lambda rows: "\n".join(f"{n}\t{a}\t{b}" for n in (1, 2) for a, b in rows),
    "one spectrum": lambda rows: "\n".join(f"{a}\t{b}" for a, b in rows),
    "spectra one after the other": lambda rows: "\n\n".join("\n".join(f"{a}\t{b}" for a, b in rows) for _ in range(2)),
}
ROWS = [(300 + i, 100.5 + i) for i in range(20)]


@pytest.mark.parametrize("cell", ["NaN", "nan", "inf", "-inf"])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_row_without_a_number_is_left_out(client, layout, cell):
    """Such a cell cannot be sent to the pages: the quick viewer and the Background page stayed empty, without a word."""
    text = LAYOUTS[layout]([(a, cell if a in (305, 306) else b) for a, b in ROWS])
    loaded = client.post("/api/data/upload", files={"file": ("a.txt", text.encode())}, data={"data_format": "Auto"})
    assert loaded.status_code == 200, loaded.text
    left = [a for a, _ in ROWS if a not in (305, 306)]
    for reply in (client.get("/api/data/initial-spectrum"), client.get("/api/data/spectrum?x=0&y=0")):
        assert reply.status_code == 200 and reply.json()["raman_shift"] == left
    preview = client.post("/api/background/preview", json={"params": {"method": "polynomial"}})
    assert preview.status_code == 200 and preview.json()["raman_shift"] == left


@pytest.mark.parametrize("at_once", [1, 7, 50, 333])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_parts_in_which_a_text_is_read_leave_no_trace(monkeypatch, layout, at_once):
    for text in (LAYOUTS[layout](ROWS), "a title\n\n" + LAYOUTS[layout](ROWS) + "\n\n# the end\n"):
        whole = _parse_file_content(text, "Auto", None)
        monkeypatch.setattr(file_loader, "_AT_ONCE", at_once)
        in_parts = _parse_file_content(text, "Auto", None)
        monkeypatch.undo()
        assert in_parts[0].equals(whole[0]) and in_parts[1:] == whole[1:]


@pytest.mark.parametrize("layout", ["map", "map, semicolons", "frames with places"])
def test_a_map_needs_little_more_memory_than_its_file(layout):
    """A list of all its lines and a list for every row took twenty times as much."""
    text = "\n".join(LAYOUTS[layout]([(f"{300 + i / 40:.3f}", f"{1000 + i % 97:.4f}") for i in range(120_000)]).split("\n"))
    tracemalloc.start()
    try:
        data = _parse_file_content(text, "Auto", None)[0]
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(data) == 240_000
    assert most < 45e6


def test_a_long_heading_with_commas_does_not_hide_the_decimal_commas():
    heading = [f"Operator, laser {i}, grating" for i in range(80)]
    data, mode = process_custom_format("\n".join(heading + ["300\t812", "300,5\t813,4", "301\t814,6"]))
    assert mode == "single"
    assert data["Raman_shift"].tolist() == [300.0, 300.5, 301.0]
    assert data["Intensity"].tolist() == [812.0, 813.4, 814.6]


@pytest.mark.parametrize("text, reason", [
    ("Sample 3, measured on Monday.\nLaser 532 nm\n", "No numeric data columns found"),
    ("0;0;300;1;2\n0;0;301;1;2\n", "The rows of this file have 5 numbers"),
    ("300\n301\n302\n", "No 2-column"),
    ("\n\n# nothing\n", "no data rows"),
])
def test_what_is_no_spectrum_is_refused_with_the_reason(text, reason):
    assert detect_format(text) == "Custom"
    with pytest.raises(ValueError, match=reason) as error:
        process_custom_format(text)
    assert "Auto" not in str(error.value)      # the interface always lets Nitida recognise the format


def test_numbers_separated_by_commas_keep_their_meaning():
    data, _ = process_custom_format("300,812\n301,813\n")
    assert data[["Raman_shift", "Intensity"]].to_numpy().tolist() == [[300, 812], [301, 813]]
