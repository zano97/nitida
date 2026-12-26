"""Renishaw WiRE "frame series" text export (tester bug B1).

The export is a list of ``Frame N`` headers, each followed by one spectrum of
``<raman_shift> <intensity>`` rows, with NO stage coordinates:

    Frame 1
    590.202 820.5
    ...
    Frame 2
    ...

Before the fix the text pipeline did not know what a bare ``Frame N`` line
means: the file loaded as a coordinate-less "Custom" collection (or, without
blank lines between frames, as ONE merged spectrum), so Map Analysis stayed
locked. These tests pin the new behaviour:

  * layout "auto": perfect-square frame count from 4×4 up → ``map`` with
    row-major pixel indices (x = i % side, y = i // side); any other count,
    fewer than 16 frames, ragged frames or a max_lines-truncated series →
    the app's ``collection`` mode (x = i, y = 0), never an error;
  * layout override (API ``frame_layout`` / ``frame_map_width``):
    "collection" always gives a collection, "map" (+ width W) gives a
    W-column row-major map or an actionable 400;
  * every delimiter / header / line-ending / BOM variant (the .txt export and
    the .csv re-saves, Excel's split ``Frame,1`` header included) parses to
    the very same DataFrame -- decimal commas next to integers, UTF-8 BOM
    under a double-byte Windows locale and UTF-16 included;
  * every pre-existing text format is detected and parsed exactly as before.

All fixtures are tiny and generated in-test; files are written as BYTES so
CRLF / BOM survive on every OS.
"""

import codecs
import pathlib
import sys
import time

import numpy as np
import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import api.routes_data as routes_data  # noqa: E402
from core.spectra import SpectraIndex  # noqa: E402
from api.routes_data import (  # noqa: E402
    _load_any, _read_text_file,
)
from io_utils.file_loader import (  # noqa: E402
    FRAME_HEADER_RE,
    _frame_rows_dialect,
    detect_format,
    is_frame_series,
    normalize_frame_options,
    process_custom_format,
    process_frame_series,
)

CANON = ["x", "y", "Raman_shift", "Intensity"]
BOM = "\ufeff"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fmt(v, decimal_comma=False):
    s = f"{v:.3f}"
    return s.replace(".", ",") if decimal_comma else s


def frames_text(m, n=50, sep=" ", header="Frame {i}", eol="\n",
                blank_between=True, bom="", decimal_comma=False,
                lengths=None):
    """Synthetic frame series: frame k has intensities k*1000 + 0.5 + j."""
    shift = np.linspace(500.0, 1500.0, n)
    out = [bom]
    for k in range(m):
        out.append(header.format(i=k + 1) + eol)
        rows = n if lengths is None else lengths[k]
        for j in range(rows):
            out.append(_fmt(shift[j], decimal_comma) + sep
                       + _fmt(k * 1000 + 0.5 + j, decimal_comma) + eol)
        if blank_between:
            out.append(eol)
    return "".join(out)


def _load_bytes(tmp_path, text, name="frames.txt", data_format="Auto",
                max_lines=None, encoding="utf-8", **frame_opts):
    """frame_opts: frame_layout= / frame_map_width= (the API override)."""
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode(encoding))
    return _load_any(str(p), name, data_format, max_lines, **frame_opts)


def _frame(df, x, y):
    sub = df[(df["x"] == x) & (df["y"] == y)]
    return sub["Intensity"].to_numpy(dtype=float)


def _expected(k, n=50):
    return k * 1000 + 0.5 + np.arange(n)


def _check_invariants(df, mode):
    assert list(df.columns) == CANON
    assert mode in ("map", "single", "collection")
    for col in CANON:
        assert np.isfinite(df[col].to_numpy(dtype=float)).all(), f"non-finite in {col}"
    groups = df.groupby(["x", "y"])
    if mode == "single":
        assert groups.ngroups == 1
    if mode == "map":
        sizes = groups.size().to_numpy()
        assert sizes.max() == sizes.min(), "ragged groups in map"


# ---------------------------------------------------------------------------
# 1. header regex + format detection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("line", [
    "Frame 1", "Frame,1", "Frame\t1", "Frame;1", "Frame 1\r", "Frame,1,,\r",
    BOM + "Frame 1", "\u00ef\u00bb\u00bfFrame 1", "frame 12 ", "FRAME 7",
    '"Frame 3"', "  Frame   441  ", "Frame: 5",
])
def test_header_regex_matches(line):
    assert FRAME_HEADER_RE.match(line)


@pytest.mark.parametrize("line", [
    "Frame 1 Position: (0; 1)", "Frame 1 (Position: -25;-25;0)",
    "590.202 820.5", "# Frame 1", "Frame", "Frame one", "Frames 12 34",
    "Frame 1 2", "",
])
def test_header_regex_rejects(line):
    assert not FRAME_HEADER_RE.match(line)


def test_detect_format_frame_series():
    assert detect_format("Frame 1\n1 2\n3 4\n") == "FrameSeries"
    assert detect_format("# exported by WiRE\n\nFrame 1\n1 2\n") == "FrameSeries"
    assert detect_format("Frame,1\n1.5,2.5\n") == "FrameSeries"
    assert detect_format("Frame;1\n1,5;2,5\n") == "FrameSeries"
    assert detect_format(BOM + "Frame 1\r\n1\t2\r\n") == "FrameSeries"
    # title / column-name lines never decide
    assert detect_format("My map\nFrame 1\nWave Intensity\n1 2\n") == "FrameSeries"
    assert is_frame_series("Frame 1\n1 2\n")


def test_detect_format_keeps_legacy_answers():
    # Leuven keeps priority, even when a bare header comes first
    assert detect_format("Frame 1 Position: (0; 1)\n1 2\n") == "Leuven"
    assert detect_format("Frame 1\n1 2\nFrame 2 Position: (0; 1)\n1 2\n") == "Leuven"
    # 3/4-column data under frame headers is NOT a (shift, intensity) series
    assert detect_format("Frame 1\n0\t0\t100\t1\n") == "Custom"
    assert detect_format("Frame 1\n0 100 1\n") == "Custom"
    # numeric data before the first header → not a frame series
    assert detect_format("1 2\n3 4\nFrame 2\n1 2\n") == "Custom"
    # plain legacy files
    assert detect_format("0.0\t0.0\t100.0\t1.0\n") == "Standard"
    assert detect_format("100.0,1.0\n101.0,2.0\n") == "Custom"
    assert detect_format("100.0 1.0\n\n100.0 2.0\n") == "Custom"
    assert detect_format("# only a comment\n") == "Custom"
    assert not is_frame_series("100.0 1.0\n")


# ---------------------------------------------------------------------------
# 2. layout "auto": square (>= 4×4) → map (row-major), else collection
# ---------------------------------------------------------------------------

def test_square_count_becomes_row_major_map(tmp_path):
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(16, eol="\r\n"))
    assert mode == "map"
    assert label == "Renishaw frame series (text, 4×4 map)"
    _check_invariants(df, mode)

    groups = df.groupby(["x", "y"])
    assert groups.ngroups == 16
    assert (groups.size() == 50).all()
    assert sorted(df["x"].unique()) == [0.0, 1.0, 2.0, 3.0]
    assert sorted(df["y"].unique()) == [0.0, 1.0, 2.0, 3.0]

    # row-major: frame i sits at x = i % 4, y = i // 4
    for i in range(16):
        np.testing.assert_allclose(_frame(df, i % 4, i // 4), _expected(i))
    np.testing.assert_allclose(_frame(df, 2, 1), _expected(6))

    # the map pipeline pivots on (y, x): complete, duplicate-free grid
    res = groups["Intensity"].mean().reset_index()
    pivot = res.pivot(index="y", columns="x", values="Intensity")
    assert pivot.shape == (4, 4) and not pivot.isna().any().any()

    # frontend point lookup (float drift)
    index = SpectraIndex(df)
    assert index.coords(index.nearest(2.3, 0.7)) == (2.0, 1.0)
    assert len(index.spectrum(index.nearest(2.3, 0.7))[0]) == 50

    assert meta["frame_count"] == 16 and meta["points_per_frame"] == 50
    assert meta["grid_shape"] == [4, 4]
    assert meta["layout"] == "square_row_major_assumed"
    assert meta["layout_requested"] == "auto"
    assert meta["frame_ids_contiguous"] is True
    assert meta["shared_shift_axis"] is True
    assert meta["ragged_frames"] is False


def test_non_square_count_becomes_collection(tmp_path):
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(5))
    assert mode == "collection"
    assert label == "Renishaw frame series (text, 5 spectra, collection)"
    _check_invariants(df, mode)
    # the collection viewer asks for x = spectrum index, y = 0
    assert sorted(df["x"].unique()) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert (df["y"] == 0).all()
    for k in range(5):
        np.testing.assert_allclose(_frame(df, k, 0), _expected(k))
    assert meta["layout"] == "collection" and meta["grid_shape"] is None


def test_single_frame_is_single(tmp_path):
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(1))
    assert mode == "single"
    assert label == "Renishaw frame series (text, 1 spectrum)"
    _check_invariants(df, mode)
    assert len(df) == 50
    np.testing.assert_allclose(df["Intensity"].to_numpy(dtype=float), _expected(0))


@pytest.mark.parametrize("m", [2, 3, 4, 9, 15, 17, 24])
def test_auto_small_or_non_square_counts_are_collections(tmp_path, m):
    """4 and 9 ARE perfect squares, but a 2×2 / 3×3 "map" is far more likely
    a short series: auto only builds a map from 4×4 = 16 frames up."""
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(m, n=6), name=f"f{m}.txt")
    assert mode == "collection"
    assert label == f"Renishaw frame series (text, {m} spectra, collection)"
    assert df.groupby(["x", "y"]).ngroups == m
    assert (df["y"] == 0).all()


@pytest.mark.parametrize("m,side", [(16, 4), (25, 5), (36, 6)])
def test_auto_square_counts_from_16_are_maps(tmp_path, m, side):
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(m, n=6), name=f"f{m}.txt")
    assert mode == "map"
    assert label == f"Renishaw frame series (text, {side}×{side} map)"
    assert meta["grid_shape"] == [side, side]
    assert df["x"].max() == side - 1 and df["y"].max() == side - 1


# ---------------------------------------------------------------------------
# 2b. layout override: frame_layout = collection | map (+ frame_map_width)
# ---------------------------------------------------------------------------

def test_layout_collection_overrides_a_square_count(tmp_path):
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(16),
                                        frame_layout="collection")
    assert mode == "collection"
    assert label == "Renishaw frame series (text, 16 spectra, collection)"
    _check_invariants(df, mode)
    assert sorted(df["x"].unique()) == [float(k) for k in range(16)]
    assert (df["y"] == 0).all()
    for k in range(16):
        np.testing.assert_allclose(_frame(df, k, 0), _expected(k))
    assert meta["layout"] == "collection" and meta["layout_requested"] == "collection"
    # a width is meaningless for a collection: ignored, not an error
    _, mode2, label2, _ = _load_bytes(tmp_path, frames_text(16),
                                      frame_layout="collection", frame_map_width=5)
    assert (mode2, label2) == (mode, label)


def test_layout_map_with_width_is_row_major_rectangle(tmp_path):
    """24 frames, width 8 → 8 columns × 3 rows, x = i % 8, y = i // 8."""
    df, mode, label, meta = _load_bytes(tmp_path, frames_text(24),
                                        frame_layout="map", frame_map_width=8)
    assert mode == "map"
    assert label == "Renishaw frame series (text, 8×3 map)"
    _check_invariants(df, mode)
    assert sorted(df["x"].unique()) == [float(v) for v in range(8)]
    assert sorted(df["y"].unique()) == [0.0, 1.0, 2.0]
    for i in range(24):
        np.testing.assert_allclose(_frame(df, i % 8, i // 8), _expected(i))
    pairs = df[["x", "y"]].drop_duplicates()
    assert len(pairs) == 24
    assert meta["grid_shape"] == [3, 8]  # [rows, columns]
    assert meta["layout"] == "row_major_user_width"
    assert meta["map_width_requested"] == 8

    # the other orientation of the same frames
    df2, _, label2, _ = _load_bytes(tmp_path, frames_text(24),
                                    frame_layout="map", frame_map_width=3)
    assert label2 == "Renishaw frame series (text, 3×8 map)"
    for i in range(24):
        np.testing.assert_allclose(_frame(df2, i % 3, i // 3), _expected(i))

    # a square count laid out non-square on request
    _, _, label3, _ = _load_bytes(tmp_path, frames_text(16),
                                  frame_layout="map", frame_map_width=2)
    assert label3 == "Renishaw frame series (text, 2×8 map)"


def test_layout_map_without_width_accepts_small_squares(tmp_path):
    """Forced map: any perfect square with side >= 2 (auto needs side >= 4)."""
    for m, side in ((4, 2), (9, 3), (16, 4)):
        df, mode, label, meta = _load_bytes(tmp_path, frames_text(m, n=6),
                                            name=f"sq{m}.txt", frame_layout="map")
        assert mode == "map"
        assert label == f"Renishaw frame series (text, {side}×{side} map)"
        assert meta["layout"] == "square_row_major_forced"
        for i in range(m):
            np.testing.assert_allclose(_frame(df, i % side, i // side), _expected(i, 6))


def test_layout_map_width_that_does_not_divide_is_actionable(tmp_path):
    with pytest.raises(ValueError) as exc:
        _load_bytes(tmp_path, frames_text(24, n=6), frame_layout="map", frame_map_width=5)
    msg = str(exc.value)
    assert "24 frames" in msg and "not a multiple of 5" in msg
    assert "2, 3, 4, 6, 8, 12" in msg          # the widths that do fit
    assert "collection" in msg
    # wider than the series
    with pytest.raises(ValueError, match="not a multiple of 100"):
        _load_bytes(tmp_path, frames_text(24, n=6), frame_layout="map", frame_map_width=100)


def test_layout_map_without_width_on_non_square_is_actionable(tmp_path):
    with pytest.raises(ValueError) as exc:
        _load_bytes(tmp_path, frames_text(24, n=6), frame_layout="map")
    msg = str(exc.value)
    assert "24 frames" in msg and "not a perfect square" in msg
    assert "map width" in msg and "2, 3, 4, 6, 8, 12" in msg

    with pytest.raises(ValueError) as exc:
        _load_bytes(tmp_path, frames_text(7, n=6), frame_layout="map")
    assert "7 frames" in str(exc.value) and "collection" in str(exc.value)


def test_layout_map_on_a_single_frame_is_actionable(tmp_path):
    with pytest.raises(ValueError, match="single frame"):
        _load_bytes(tmp_path, frames_text(1), frame_layout="map", frame_map_width=1)
    # auto / collection: a lone frame is simply a single spectrum
    assert _load_bytes(tmp_path, frames_text(1), frame_layout="collection")[1] == "single"


def test_degenerate_widths_follow_the_contract(tmp_path):
    """W = 1 and W = frame count are legal (m % W == 0): a line of pixels."""
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(6, n=6),
                                     frame_layout="map", frame_map_width=6)
    assert (mode, label) == ("map", "Renishaw frame series (text, 6×1 map)")
    assert (df["y"] == 0).all() and df["x"].max() == 5
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(6, n=6),
                                     frame_layout="map", frame_map_width=1)
    assert (mode, label) == ("map", "Renishaw frame series (text, 1×6 map)")
    assert (df["x"] == 0).all() and df["y"].max() == 5


def test_frame_options_validation():
    assert normalize_frame_options() == ("auto", None)
    assert normalize_frame_options(None, None) == ("auto", None)
    assert normalize_frame_options("", "") == ("auto", None)
    assert normalize_frame_options(" MAP ", "9") == ("map", 9)
    assert normalize_frame_options("Collection", 3.0) == ("collection", 3)
    for bad in ("grid", "square", "maps"):
        with pytest.raises(ValueError, match="'auto', 'collection' or 'map'"):
            normalize_frame_options(bad)
    for bad in (0, -3, 2.5, "abc", "9.5", True):
        with pytest.raises(ValueError, match="whole number >= 1"):
            normalize_frame_options("map", bad)
    with pytest.raises(ValueError, match="Unknown frame layout"):
        process_frame_series(frames_text(16), layout="diagonal")
    with pytest.raises(ValueError, match="whole number >= 1"):
        process_frame_series(frames_text(16), layout="map", map_width=0)


def test_width_is_ignored_unless_layout_is_map(tmp_path):
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(16), frame_map_width=8)
    assert (mode, label) == ("map", "Renishaw frame series (text, 4×4 map)")
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(24), frame_map_width=8)
    assert mode == "collection"


def test_frame_options_are_ignored_for_other_files(tmp_path):
    rows = [f"{x}\t{y}\t{s}\t1.0" for x in (0.0, 1.0) for y in (0.0, 1.0)
            for s in np.linspace(100, 200, 5)]
    base = _load_bytes(tmp_path, "\n".join(rows), name="std.txt")
    forced = _load_bytes(tmp_path, "\n".join(rows), name="std.txt",
                         frame_layout="map", frame_map_width=7)
    assert (forced[1], forced[2], forced[3]) == ("map", "Standard", {})
    np.testing.assert_allclose(forced[0].to_numpy(), base[0].to_numpy())

    two_col = "\n".join(f"{s:.2f},{i:.2f}" for i, s in enumerate(np.linspace(100, 200, 30)))
    df, mode, label, _ = _load_bytes(tmp_path, two_col, name="single.csv",
                                     frame_layout="collection", frame_map_width=3)
    assert (label, mode) == ("Custom", "single")


# ---------------------------------------------------------------------------
# 3. every real-world spelling parses to the very same data
# ---------------------------------------------------------------------------

_VARIANTS = [
    # (id, sep, header, extension)
    ("txt-space", " ", "Frame {i}", ".txt"),
    ("txt-tab", "\t", "Frame {i}", ".txt"),
    ("txt-tab-header", "\t", "Frame\t{i}", ".txt"),
    ("csv-comma", ",", "Frame {i}", ".csv"),
    ("csv-excel", ",", "Frame,{i}", ".csv"),
    ("csv-semicolon", ";", "Frame;{i}", ".csv"),
    ("csv-comma-space", ", ", "Frame {i}", ".csv"),
]


@pytest.mark.parametrize("bom", ["", BOM], ids=["nobom", "bom"])
@pytest.mark.parametrize("blank_between", [True, False], ids=["blank", "noblank"])
@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("variant", _VARIANTS, ids=[v[0] for v in _VARIANTS])
def test_all_variants_give_the_same_map(tmp_path, variant, eol, blank_between, bom):
    _, sep, header, ext = variant
    baseline, base_mode, _, _ = _load_bytes(tmp_path, frames_text(16), name="base.txt")
    text = frames_text(16, sep=sep, header=header, eol=eol,
                       blank_between=blank_between, bom=bom)
    df, mode, label, _ = _load_bytes(tmp_path, text, name="variant" + ext)
    assert (mode, base_mode) == ("map", "map")
    assert label.startswith("Renishaw frame series")
    np.testing.assert_allclose(df[CANON].to_numpy(dtype=float),
                               baseline[CANON].to_numpy(dtype=float))


def test_windows_cp1252_decoded_bom(tmp_path):
    """Direct callers may still hand over a UTF-8 BOM decoded by a Windows
    single-byte codec (three Latin-1 characters). Must be a frame series."""
    text = "\u00ef\u00bb\u00bf" + frames_text(16)
    assert detect_format(text) == "FrameSeries"
    df, mode, _, _ = process_frame_series(text)
    assert mode == "map" and df.groupby(["x", "y"]).ngroups == 16


def test_latin1_bytes_do_not_break_loading(tmp_path):
    text = "# laser 532 nm, 50 \u00b5W\n" + frames_text(16)
    df, mode, _, _ = _load_bytes(tmp_path, text, encoding="latin-1")
    assert mode == "map" and df.groupby(["x", "y"]).ngroups == 16


# ---- byte-order marks (review finding A2) ---------------------------------

def _pretend_locale(monkeypatch, codec):
    """Make routes_data read text files like a Windows box whose ANSI code
    page is ``codec``."""
    monkeypatch.setattr(routes_data.locale, "getpreferredencoding", lambda do_setlocale=True: codec)


@pytest.mark.parametrize("codec", ["gbk", "big5", "cp949", "cp932", "cp1252"])
def test_utf8_bom_survives_a_double_byte_locale(tmp_path, monkeypatch, codec):
    """GBK / Big5 / cp949 pair the 3rd BOM byte with the "F" of "Frame 1":
    the header is destroyed and the file used to load as a "Custom"
    collection (map analysis locked). The BOM now selects utf-8-sig."""
    blob = codecs.BOM_UTF8 + frames_text(16, eol="\r\n").encode("ascii")
    _pretend_locale(monkeypatch, codec)
    p = tmp_path / "bom.txt"
    p.write_bytes(blob)
    assert _read_text_file(str(p)).startswith("Frame 1\n")  # BOM gone, LF only
    df, mode, label, _ = _load_any(str(p), "bom.txt", "Auto", None)
    assert (mode, label) == ("map", "Renishaw frame series (text, 4×4 map)")
    baseline, _, _, _ = process_frame_series(frames_text(16))
    np.testing.assert_allclose(df[CANON].to_numpy(dtype=float),
                               baseline[CANON].to_numpy(dtype=float))


@pytest.mark.parametrize("codec", ["gbk", "big5", "cp949"])
def test_dbcs_mojibake_really_breaks_detection(codec):
    """Documents WHY the BOM has to be sniffed (the header regex cannot
    tolerate it): the decoded text has lost the "F" of the first header."""
    blob = codecs.BOM_UTF8 + b"Frame 1\r\n1 2\r\n3 4\r\nFrame 2\r\n1 2\r\n3 4\r\n"
    broken = blob.decode(codec, errors="replace")
    assert "Frame 1" not in broken and "rame 1" in broken
    assert detect_format(broken) != "FrameSeries"


@pytest.mark.parametrize("encoding,bom", [
    ("utf-16-le", codecs.BOM_UTF16_LE),   # Excel "Unicode Text"
    ("utf-16-be", codecs.BOM_UTF16_BE),
    ("utf-32-le", codecs.BOM_UTF32_LE),
    ("utf-32-be", codecs.BOM_UTF32_BE),
])
def test_utf16_and_utf32_files_load(tmp_path, monkeypatch, encoding, bom):
    _pretend_locale(monkeypatch, "gbk")
    text = frames_text(16, sep="\t", eol="\r\n")
    p = tmp_path / "unicode.txt"
    p.write_bytes(bom + text.encode(encoding))
    assert _read_text_file(str(p)).startswith("Frame 1\n")
    df, mode, label, _ = _load_any(str(p), "unicode.txt", "Auto", None)
    assert (mode, label) == ("map", "Renishaw frame series (text, 4×4 map)")
    np.testing.assert_allclose(_frame(df, 1, 1), _expected(5))


def test_files_without_bom_that_are_no_utf8(tmp_path, monkeypatch):
    """The codec of the locale, undecodable bytes replaced. Where the locale is
    UTF-8, on a Mac, the file was written by a Windows of Western Europe."""
    raw = "# 50 \u00b5W\r\n".encode("latin-1") + frames_text(16, eol="\r\n").encode()
    p = tmp_path / "plain.txt"
    p.write_bytes(raw)
    for codec in ("utf-8", "UTF-8", "cp1252"):
        _pretend_locale(monkeypatch, codec)
        assert _read_text_file(str(p)).startswith("# 50 \u00b5W\nFrame 1\n")

    _pretend_locale(monkeypatch, "gbk")
    assert _read_text_file(str(p)) == raw.decode("gbk", errors="replace").replace("\r\n", "\n")
    assert _load_any(str(p), "plain.txt", "Auto", None)[1] == "map"


@pytest.mark.parametrize("codec", ["cp1252", "gbk", "utf-8"])
def test_utf8_without_bom_is_utf8_on_every_computer(tmp_path, monkeypatch, codec):
    """What Python writes on Windows. The names of the samples are on every page: "3 \u00c2\u00b5m" used to be there."""
    _pretend_locale(monkeypatch, codec)
    names = ["3 \u00b5m", "\u03b3-Al\u2082O\u2083", "\u00e9chantillon"]
    rows = "\n".join(f"{300 + n};{n % 7};{n % 5};{n % 3}" for n in range(40))
    p = tmp_path / "names.csv"
    p.write_bytes(";".join(["Raman shift", *names]).encode() + b"\n" + rows.encode())
    assert _load_any(str(p), "names.csv", "Auto", None)[3]["spectrum_names"] == names


def test_the_thousands_of_a_french_windows_on_a_mac(tmp_path, monkeypatch):
    _pretend_locale(monkeypatch, "utf-8")
    p = tmp_path / "excel.csv"
    p.write_bytes("\n".join(f"{900 + n};1\u00a0{200 + n},5" for n in range(40)).encode("cp1252"))
    data = _load_any(str(p), "excel.csv", "Auto", None)[0]
    assert data["Intensity"].tolist() == [1200.5 + n for n in range(40)]


def test_http_upload_and_load_path_sniff_the_bom(client, tmp_path, monkeypatch):
    _pretend_locale(monkeypatch, "gbk")
    blob = codecs.BOM_UTF8 + frames_text(16, sep=",", header="Frame,{i}",
                                         eol="\r\n").encode("ascii")
    r = client.post("/api/data/upload",
                    files={"file": ("BEC_Gr_2_excel.csv", blob, "text/csv")},
                    data={"data_format": "Auto"})
    assert r.status_code == 200, r.text
    assert r.json()["data_format"] == "Renishaw frame series (text, 4×4 map)"

    p = tmp_path / "BEC_Gr_2_excel.csv"
    p.write_bytes(blob)
    r = client.post("/api/data/load-path", json={"file_path": str(p)})
    assert r.status_code == 200, r.text
    assert r.json()["data_format"] == "Renishaw frame series (text, 4×4 map)"
    assert r.json()["data_mode"] == "map"


# ---- row dialects (review finding A3) -------------------------------------

@pytest.mark.parametrize("sep,header", [(";", "Frame;{i}"), ("\t", "Frame {i}"),
                                        (" ", "Frame {i}")])
def test_decimal_comma(tmp_path, sep, header):
    text = frames_text(16, sep=sep, header=header, decimal_comma=True, eol="\r\n")
    assert "500,000" in text
    df, mode, _, _ = _load_bytes(tmp_path, text, name="eu.csv")
    assert mode == "map"
    np.testing.assert_allclose(_frame(df, 1, 1), _expected(5))
    assert df["Raman_shift"].min() == pytest.approx(500.0)
    assert df["Raman_shift"].max() == pytest.approx(1500.0)


def _int_first_text(m, sep, header="Frame {i}", eol="\r\n", all_int=False,
                    dec=","):
    """Frame k: shifts 590.202 + 4.188*j with decimal mark ``dec``;
    intensities k*100 + j (+0.5 from the 2nd row on, unless ``all_int``) --
    so the FIRST intensity of every frame is an integer: "590,202 820"."""
    out = []
    for k in range(m):
        out.append(header.format(i=k + 1) + eol)
        for j in range(12):
            shift = f"{590.202 + 4.188 * j:.3f}".replace(".", dec)
            val = k * 100 + j
            inten = str(val) if (j == 0 or all_int) else f"{val}{dec}5"
            out.append(shift + sep + inten + eol)
    return "".join(out)


def _int_first_expected(k, all_int=False):
    base = k * 100 + np.arange(12, dtype=float)
    if not all_int:
        base[1:] += 0.5
    return base


@pytest.mark.parametrize("all_int", [False, True], ids=["mixed", "all-integer"])
@pytest.mark.parametrize("sep", [" ", "\t", "   "], ids=["space", "tab", "spaces"])
def test_whitespace_decimal_comma_with_integer_intensity(tmp_path, sep, all_int):
    """ "590,202 820": the comma is a decimal mark, not a delimiter. One row
    cannot tell (it used to parse as THREE columns → "Custom")."""
    text = _int_first_text(16, sep, all_int=all_int)
    assert text.splitlines()[1] == "590,202" + sep + "0"
    assert detect_format(text) == "FrameSeries"
    df, mode, label, meta = _load_bytes(tmp_path, text, name="eu.txt")
    assert (mode, label) == ("map", "Renishaw frame series (text, 4×4 map)")
    assert meta["points_per_frame"] == 12
    for i in range(16):
        np.testing.assert_allclose(_frame(df, i % 4, i // 4),
                                   _int_first_expected(i, all_int))
    assert df["Raman_shift"].min() == pytest.approx(590.202)
    assert df["Raman_shift"].max() == pytest.approx(590.202 + 4.188 * 11)


def test_semicolon_decimal_comma_with_integer_first_row(tmp_path):
    """ "590;820" first (no comma at all), "594,390;1,5" below it."""
    text = _int_first_text(16, ";", header="Frame;{i}").replace("590,202;", "590;")
    assert text.splitlines()[1] == "590;0"
    assert detect_format(text) == "FrameSeries"
    df, mode, _, _ = _load_bytes(tmp_path, text, name="eu.csv")
    assert mode == "map"
    np.testing.assert_allclose(_frame(df, 1, 1), _int_first_expected(5))
    assert df["Raman_shift"].min() == pytest.approx(590.0)


def test_comma_delimited_dot_decimal_still_works(tmp_path):
    """ "590.202,820.5" and the integer-first "590.202,820" / "590,820"."""
    text = _int_first_text(16, ",", header="Frame,{i}", dec=".")
    assert text.splitlines()[1] == "590.202,0"
    assert detect_format(text) == "FrameSeries"
    df, mode, _, _ = _load_bytes(tmp_path, text, name="us.csv")
    assert mode == "map"
    np.testing.assert_allclose(_frame(df, 1, 1), _int_first_expected(5))
    assert df["Raman_shift"].min() == pytest.approx(590.202)

    # integers only, comma-delimited: "590,0" is two columns, not 590.0
    ints = "".join(f"Frame {k + 1}\n" + "".join(f"{590 + j},{k * 10 + j}\n" for j in range(6))
                   for k in range(16))
    df, mode, _, _ = _load_bytes(tmp_path, ints, name="ints.csv")
    assert mode == "map"
    np.testing.assert_allclose(_frame(df, 1, 1), 50 + np.arange(6.0))
    assert sorted(df["Raman_shift"].unique()) == [590.0 + j for j in range(6)]


def test_rows_dialect_rules():
    d = _frame_rows_dialect
    # whitespace + decimal comma (any row with a comma votes)
    assert d(["590,202 820"]) == (None, True)
    assert d(["590 820", "594,390 829,5"]) == (None, True)
    assert d(["590,202\t820", "594,390\t829"]) == (None, True)
    assert d(["-1,5e3 2"]) == (None, True)
    assert d(["590,202 820", "594,390"]) == (None, True)   # lone token: no vote
    # comma-delimited, decimal point
    assert d(["590.202,820.5"]) == (",", False)
    assert d(["590.202, 820.5", "594.390, 829"]) == (",", False)
    assert d(["590,820", "594,829"]) == (",", False)
    assert d(["590, 820"]) == (",", False)
    assert d(["590.202,820.5,,"]) == (",", False)             # Excel padding
    # semicolon (+ decimal comma anywhere in the sample)
    assert d(["590,202;820,5"]) == (";", True)
    assert d(["590;820", "594,390;829,5"]) == (";", True)
    assert d(["590.202;820.5"]) == (";", False)
    # plain whitespace / tabs
    assert d(["590.202 820.5"]) == (None, False)
    assert d(["590.202\t820.5"]) == (None, False)
    assert d([]) == (None, False)


def test_detect_format_uses_the_sampled_dialect():
    assert detect_format("Frame 1\n590,202 820\n594,390 829,5\n") == "FrameSeries"
    assert detect_format("Frame 1\n590,202 820\n594,390 829\n") == "FrameSeries"
    assert detect_format("Frame 1\n590;820\n594,390;829,5\n") == "FrameSeries"
    assert detect_format("Frame 1\n590.202,820.5\n") == "FrameSeries"
    # three real columns stay "Custom" in every dialect
    assert detect_format("Frame 1\n0,5 100,2 1,5\n") == "Custom"
    assert detect_format("Frame 1\n0.5,100.2,1.5\n") == "Custom"
    assert detect_format("Frame 1\n0;100,2;1,5\n") == "Custom"


def test_excel_trailing_delimiters_and_column_titles(tmp_path):
    """Excel pads short rows with delimiters; some exports repeat column
    titles under every header (tolerant per-block fallback)."""
    shift = np.linspace(500, 1500, 10)
    out = []
    for k in range(16):
        out.append(f"Frame,{k + 1},\r\n")
        out.append("Wavenumber,Intensity,\r\n")
        out += [f"{s:.3f},{k * 1000 + 0.5 + j:.3f},\r\n" for j, s in enumerate(shift)]
    df, mode, _, meta = _load_bytes(tmp_path, "".join(out), name="excel.csv")
    assert mode == "map" and meta["points_per_frame"] == 10
    np.testing.assert_allclose(_frame(df, 1, 1), _expected(5, 10))


def test_non_finite_rows_are_dropped(tmp_path):
    text = frames_text(5).replace("500.000 2000.500", "500.000 nan")
    df, mode, _, _ = _load_bytes(tmp_path, text)
    assert mode == "collection"
    assert np.isfinite(df["Intensity"].to_numpy(dtype=float)).all()
    assert len(_frame(df, 2, 0)) == 49
    assert len(_frame(df, 1, 0)) == 50


# ---------------------------------------------------------------------------
# 4. ragged frames, errors, max_lines
# ---------------------------------------------------------------------------

_RAGGED_16 = [50] * 16
_RAGGED_16[4] = 37


def test_ragged_frames_load_as_a_collection_under_auto(tmp_path):
    """v2.1.1 loaded these files as a collection: auto must never raise."""
    text = frames_text(16, lengths=_RAGGED_16)
    for opts in ({}, {"frame_layout": "auto"}, {"frame_layout": "collection"}):
        df, mode, label, meta = _load_bytes(tmp_path, text, **opts)
        assert mode == "collection"
        assert label == "Renishaw frame series (text, 16 spectra, collection)"
        _check_invariants(df, mode)
        assert meta["ragged_frames"] is True and meta["shared_shift_axis"] is False
        assert meta["points_per_frame"] == 50 and meta["grid_shape"] is None
        sizes = df.groupby(["x", "y"]).size()
        assert sizes.tolist() == _RAGGED_16
        for k in range(16):  # every frame keeps its own rows, in file order
            np.testing.assert_allclose(_frame(df, k, 0), _expected(k, _RAGGED_16[k]))


def test_ragged_frames_with_an_empty_frame(tmp_path):
    """A header without data is not a spectrum: dropped, the rest reindexed."""
    text = frames_text(5, lengths=[50, 0, 50, 20, 50])
    df, mode, label, meta = _load_bytes(tmp_path, text)
    assert mode == "collection"
    assert label == "Renishaw frame series (text, 4 spectra, collection)"
    assert meta["empty_frames_dropped"] == 1 and meta["frame_ids_contiguous"] is False
    assert df.groupby(["x", "y"]).size().tolist() == [50, 50, 20, 50]
    np.testing.assert_allclose(_frame(df, 1, 0), _expected(2))
    np.testing.assert_allclose(_frame(df, 2, 0), _expected(3, 20))


def test_ragged_frames_cannot_be_a_map(tmp_path):
    text = frames_text(16, lengths=_RAGGED_16)
    for opts in ({"frame_layout": "map"}, {"frame_layout": "map", "frame_map_width": 4}):
        with pytest.raises(ValueError) as exc:
            _load_bytes(tmp_path, text, **opts)
        msg = str(exc.value)
        assert "frame 5 has 37" in msg
        assert "expected 50 points per frame" in msg
        assert "re-export" in msg and "collection" in msg


def test_headers_without_data_raise(tmp_path):
    with pytest.raises(ValueError, match="No numeric data"):
        process_frame_series("Frame 1\nFrame 2\n")
    with pytest.raises(ValueError, match="No numeric data"):
        process_frame_series("Frame 1\n5\n6\nFrame 2\n7\n")  # one column
    with pytest.raises(ValueError, match="No 'Frame N' header"):
        process_frame_series("1 2\n3 4\n")
    with pytest.raises(ValueError, match="before the first"):
        process_frame_series("1 2\nFrame 1\n1 2\n3 4\n")
    with pytest.raises(ValueError, match="fewer than 2 data points"):
        process_frame_series("Frame 1\n1 2\nFrame 2\n1 3\n")


def test_max_lines_drops_the_partial_frame(tmp_path):
    # 17 frames × (1 header + 50 rows + 1 blank) = 52 lines per frame.
    text = frames_text(17)
    df, mode, label, meta = _load_bytes(tmp_path, text, max_lines=52 * 16 + 20)
    assert meta["truncated_by_max_lines"] is True
    assert meta["frame_count"] == 16
    # 16 IS a square, but the grid width of a truncated series is unknown
    assert mode == "collection"
    assert label == "Renishaw frame series (text, 16 spectra, collection)"
    assert (df.groupby(["x", "y"]).size() == 50).all()

    # a limit larger than the file changes nothing
    df2, mode2, _, meta2 = _load_bytes(tmp_path, frames_text(16), max_lines=10_000)
    assert mode2 == "map" and meta2["truncated_by_max_lines"] is False


def test_max_lines_with_a_forced_map(tmp_path):
    text = frames_text(30, n=6)  # 8 lines per frame
    # no width: the square of a truncated count would be a wrong guess
    with pytest.raises(ValueError) as exc:
        _load_bytes(tmp_path, text, max_lines=8 * 16 + 3, frame_layout="map")
    assert "max-lines limit" in str(exc.value) and "map width" in str(exc.value)
    # explicit width that fits the frames read → the first complete map rows
    df, mode, label, meta = _load_bytes(tmp_path, text, max_lines=8 * 12 + 3,
                                        frame_layout="map", frame_map_width=6)
    assert (mode, label) == ("map", "Renishaw frame series (text, 6×2 map)")
    assert meta["truncated_by_max_lines"] is True
    # explicit width that does not fit says how many frames were read
    with pytest.raises(ValueError) as exc:
        _load_bytes(tmp_path, text, max_lines=8 * 13 + 3,
                    frame_layout="map", frame_map_width=6)
    assert "13 frames" in str(exc.value) and "max-lines limit" in str(exc.value)


# ---------------------------------------------------------------------------
# 5. HTTP flow (what the app actually calls)
# ---------------------------------------------------------------------------

def _upload(client, blob, name="BEC_Gr_2.txt", **data):
    return client.post(
        "/api/data/upload",
        files={"file": (name, blob, "text/plain")},
        data={"data_format": "Auto", **data},
    )


def test_http_upload_frame_series_map(client):
    r = _upload(client, frames_text(16, eol="\r\n").encode())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_mode"] == "map"
    assert body["num_spectra"] == 16
    assert body["num_points"] == 800
    assert body["data_format"] == "Renishaw frame series (text, 4×4 map)"

    info = client.get("/api/data/info").json()
    assert info["data_mode"] == "map"
    assert info["x_range"] == [0.0, 3.0] and info["y_range"] == [0.0, 3.0]

    spec = client.get("/api/data/spectrum", params={"x": 2, "y": 1})
    assert spec.status_code == 200, spec.text
    np.testing.assert_allclose(spec.json()["intensity"], _expected(6))

    assert client.get("/api/data/initial-spectrum").status_code == 200


def test_http_upload_excel_csv_with_downsample(client):
    blob = frames_text(16, sep=",", header="Frame,{i}", eol="\r\n").encode("utf-8-sig")
    r = _upload(client, blob, name="BEC_Gr_2_excel.csv", downsample="2")
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "map"
    assert r.json()["num_spectra"] == 8  # 16 spectra → every 2nd


def test_http_upload_collection_and_spectrum_lookup(client):
    r = _upload(client, frames_text(5).encode(), name="series.txt")
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "collection"
    assert r.json()["num_spectra"] == 5
    assert r.json()["data_format"] == "Renishaw frame series (text, 5 spectra, collection)"
    spec = client.get("/api/data/spectrum", params={"x": 3, "y": 0})
    assert spec.status_code == 200, spec.text
    np.testing.assert_allclose(spec.json()["intensity"], _expected(3))


def test_http_upload_frame_layout_override(client):
    blob = frames_text(24, eol="\r\n").encode()

    # default = auto: 24 is not a square → collection
    r = _upload(client, blob)
    assert r.status_code == 200, r.text
    assert r.json()["data_format"] == "Renishaw frame series (text, 24 spectra, collection)"

    # map, 8 wide → 8 columns × 3 rows
    r = _upload(client, blob, frame_layout="map", frame_map_width="8")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_mode"] == "map" and body["num_spectra"] == 24
    assert body["data_format"] == "Renishaw frame series (text, 8×3 map)"
    info = client.get("/api/data/info").json()
    assert info["x_range"] == [0.0, 7.0] and info["y_range"] == [0.0, 2.0]
    spec = client.get("/api/data/spectrum", params={"x": 5, "y": 2})
    np.testing.assert_allclose(spec.json()["intensity"], _expected(2 * 8 + 5))

    # width that does not divide → actionable 400. The failed load CLEARS the
    # session: leaving the previous map live let the tester keep fitting it
    # behind a red error box (see test_failed_upload_clears_the_previous_dataset).
    r = _upload(client, blob, frame_layout="map", frame_map_width="5")
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "24 frames" in detail and "not a multiple of 5" in detail
    assert "2, 3, 4, 6, 8, 12" in detail
    assert client.get("/api/data/info").json()["loaded"] is False

    # map without a width on a non-square count → actionable 400
    r = _upload(client, blob, frame_layout="map")
    assert r.status_code == 400
    assert "not a perfect square" in r.json()["detail"]

    # collection override on a square count; empty width field = not given
    r = _upload(client, frames_text(16).encode(), frame_layout="collection",
                frame_map_width="")
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "collection"
    assert r.json()["data_format"] == "Renishaw frame series (text, 16 spectra, collection)"

    # case-insensitive layout
    r = _upload(client, frames_text(9).encode(), frame_layout="Map")
    assert r.status_code == 200, r.text
    assert r.json()["data_format"] == "Renishaw frame series (text, 3×3 map)"


def test_http_upload_rejects_bad_frame_options(client):
    blob = frames_text(16).encode()
    r = _upload(client, blob, frame_layout="diagonal")
    assert r.status_code == 400
    assert "'auto', 'collection' or 'map'" in r.json()["detail"]
    r = _upload(client, blob, frame_layout="map", frame_map_width="0")
    assert r.status_code == 400
    assert "whole number >= 1" in r.json()["detail"]
    r = _upload(client, blob, frame_layout="map", frame_map_width="abc")
    assert r.status_code in (400, 422)


def test_http_upload_ragged_is_a_collection_or_a_clean_400(client):
    text = frames_text(4, lengths=[50, 50, 50, 12])
    r = _upload(client, text.encode(), name="cut.txt")
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "collection" and r.json()["num_spectra"] == 4

    r = _upload(client, text.encode(), name="cut.txt", frame_layout="map")
    assert r.status_code == 400
    assert "frame 4 has 12" in r.json()["detail"]


def test_http_load_path_frame_layout_override(client, tmp_path):
    p = tmp_path / "series.txt"
    p.write_bytes(frames_text(24, eol="\r\n").encode())

    r = client.post("/api/data/load-path", json={"file_path": str(p)})
    assert r.status_code == 200, r.text
    assert r.json()["data_format"] == "Renishaw frame series (text, 24 spectra, collection)"

    r = client.post("/api/data/load-path", json={
        "file_path": str(p), "frame_layout": "map", "frame_map_width": 6})
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "map"
    assert r.json()["data_format"] == "Renishaw frame series (text, 6×4 map)"
    spec = client.get("/api/data/spectrum", params={"x": 1, "y": 3})
    np.testing.assert_allclose(spec.json()["intensity"], _expected(3 * 6 + 1))

    r = client.post("/api/data/load-path", json={
        "file_path": str(p), "frame_layout": "map", "frame_map_width": 7})
    assert r.status_code == 400
    assert "24 frames" in r.json()["detail"] and "2, 3, 4, 6, 8, 12" in r.json()["detail"]

    r = client.post("/api/data/load-path", json={
        "file_path": str(p), "frame_layout": "COLLECTION", "frame_map_width": None})
    assert r.status_code == 200, r.text
    assert r.json()["data_mode"] == "collection"

    # schema validation
    for bad in ({"frame_layout": "diagonal"}, {"frame_map_width": 0},
                {"frame_map_width": -2}, {"frame_map_width": "wide"}):
        r = client.post("/api/data/load-path", json={"file_path": str(p), **bad})
        assert r.status_code == 422, (bad, r.text)


def test_load_path_schema_defaults():
    from models.schemas import LoadPathRequest

    body = LoadPathRequest(file_path="x.txt")
    assert (body.frame_layout, body.frame_map_width) == ("auto", None)
    body = LoadPathRequest(file_path="x.txt", frame_layout=" Map ", frame_map_width=9)
    assert (body.frame_layout, body.frame_map_width) == ("map", 9)
    assert LoadPathRequest(file_path="x.txt", frame_layout=None).frame_layout == "auto"


def test_forced_frame_series_format(tmp_path):
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(16), data_format="FrameSeries")
    assert mode == "map" and label.startswith("Renishaw frame series")
    df, mode, label, _ = _load_bytes(tmp_path, frames_text(16), data_format="FrameSeries",
                                     frame_layout="map", frame_map_width=8)
    assert label == "Renishaw frame series (text, 8×2 map)"


# ---------------------------------------------------------------------------
# 6. legacy text formats: detection + parsing unchanged
# ---------------------------------------------------------------------------

def test_legacy_two_column_single(tmp_path):
    text = "\n".join(f"{s:.2f},{i:.2f}" for s, i in zip(np.linspace(100, 200, 30), range(30)))
    df, mode, label, meta = _load_bytes(tmp_path, text, name="single.csv")
    assert (label, mode, meta) == ("Custom", "single", {})
    assert len(df) == 30 and df["Intensity"].dtype == np.float64


def test_legacy_blank_line_blocks_collection(tmp_path):
    block = "\n".join(f"{s:.1f} {s * 2:.1f}" for s in np.linspace(100, 200, 8))
    df, mode, label, _ = _load_bytes(tmp_path, block + "\n\n" + block + "\n\n" + block)
    assert (label, mode) == ("Custom", "collection")
    assert sorted(df["x"].unique()) == [0.0, 1.0, 2.0] and (df["y"] == 0).all()


def test_legacy_three_column_indexed(tmp_path):
    rows = [f"{k}\t{s:.1f}\t{k + s:.1f}" for k in (1, 2) for s in np.linspace(100, 200, 6)]
    df, mode, label, _ = _load_bytes(tmp_path, "\n".join(rows))
    assert (label, mode) == ("Custom", "collection")
    assert df.groupby(["x", "y"]).ngroups == 2


def test_legacy_standard_and_leuven(tmp_path):
    rows = [f"{x}\t{y}\t{s}\t1.0" for x in (0.0, 1.0) for y in (0.0, 1.0)
            for s in np.linspace(100, 200, 5)]
    df, mode, label, meta = _load_bytes(tmp_path, "\n".join(rows), name="std.txt")
    assert (label, mode, meta) == ("Standard", "map", {})
    assert df.groupby(["x", "y"]).ngroups == 4

    lines = []
    for i, (x, y) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        lines.append(f"Frame {i + 1} (Position: {x};{y};0)")
        lines += [f"{s} {v}" for s, v in zip(np.linspace(100, 200, 4), (1, 2, 3, 4))]
    df, mode, label, _ = _load_bytes(tmp_path, "\r\n".join(lines), name="leuven.txt")
    assert (label, mode) == ("Leuven", "map")
    assert df.groupby(["x", "y"]).ngroups == 4


def test_four_columns_under_frame_headers_keep_legacy_path(tmp_path):
    text = "Frame 1\n" + "\n".join(f"0.0\t{y}\t{s}\t1.0" for y in (0.0, 1.0)
                                   for s in (100.0, 101.0, 102.0))
    df, mode, label, _ = _load_bytes(tmp_path, text)
    assert (label, mode) == ("Custom", "map")
    assert df.groupby(["x", "y"]).ngroups == 2


def test_forced_custom_splits_on_frame_headers():
    """Forcing "Custom" on a frame series without blank lines used to merge
    every frame into ONE spectrum; headers now close the block."""
    df, mode = process_custom_format(frames_text(5, blank_between=False))
    assert mode == "collection"
    assert df.groupby(["x", "y"]).ngroups == 5
    # with blank lines the result is what it always was
    df2, mode2 = process_custom_format(frames_text(5, blank_between=True))
    assert mode2 == "collection"
    np.testing.assert_allclose(df.to_numpy(), df2.to_numpy())


# ---------------------------------------------------------------------------
# 7. size of the tester's real file (441 frames × 1024 points, ~7 MB)
# ---------------------------------------------------------------------------

def test_real_size_frame_series_is_fast(tmp_path):
    m, n = 441, 1024
    shift = np.linspace(590.202, 3200.0, n)
    rng = np.random.default_rng(1)
    base = ["%.3f " % s for s in shift]
    parts = []
    for k in range(m):
        inten = rng.integers(500, 5000, n) + 0.5
        parts.append(f"Frame {k + 1}\r\n")
        parts.append("".join(b + "%.1f\r\n" % v for b, v in zip(base, inten)))
        parts.append("\r\n")
    p = tmp_path / "BEC_like.txt"
    p.write_bytes("".join(parts).encode("ascii"))

    t0 = time.perf_counter()
    df, mode, label, meta = _load_any(str(p), "BEC_like.txt", "Auto", None)
    elapsed = time.perf_counter() - t0

    assert mode == "map"
    assert label == "Renishaw frame series (text, 21×21 map)"
    groups = df.groupby(["x", "y"])
    assert groups.ngroups == 441 and (groups.size() == 1024).all()
    assert df["x"].max() == 20 and df["y"].max() == 20
    assert meta["grid_shape"] == [21, 21]
    # ~0.1 s on a dev machine; generous bound for slow CI runners
    assert elapsed < 10.0, f"frame-series parse took {elapsed:.2f}s"


def test_memory_guard_runs_before_parsing_everything(monkeypatch):
    from io_utils import binary_loader as bl

    monkeypatch.setattr(bl, "MAX_LONG_ROWS", 100)
    with pytest.raises(ValueError, match="too large"):
        process_frame_series(frames_text(9))  # 9 × 50 = 450 rows > 100
