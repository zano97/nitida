"""Renishaw "Frame N (Position: X)" exports, honest data_mode, clean failures.

A tester's WiRE map came back as a CSV re-save that no format could read:

    Frame;1;(Position:;-25
    1089.767;2346;;
    ...
    ;;;
    Frame;2;(Position:;-8.333333333

Four separate things broke on it and each has its own section below:

  1. ``detect_format`` sent any line holding "Frame" + "Position" to the
     Leuven parser, which needs TWO coordinates; this export kept one (the
     re-save clipped every line to four fields, so the Y never made it).
     A header with fewer than two coordinates is now a frame series.
  2. The frame grid comes from the repeating stage position when the
     positions prove one, and degrades to a collection rather than invent a
     wrong grid. ``x``/``y`` stay pixel indices; the µm go to the metadata.
  3. ``_detect_separator`` knew tab, comma and whitespace but not ';', so a
     forced "Custom" load found no numbers at all, and our own semicolon
     export could not be read back.
  4. The text pipeline hard-coded ``data_mode = "map"`` for every file it
     touched, and a failed upload left the PREVIOUS dataset loaded.

Fixtures are synthetic and generated in-test -- no customer data in the repo.
"""

import asyncio
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import api.routes_data as routes_data  # noqa: E402
from api.routes_data import _load_any  # noqa: E402
from io_utils.file_loader import (  # noqa: E402
    data_mode_from_coordinates,
    detect_format,
    process_custom_format,
    process_frame_series,
    process_leuven_format,
    process_standard_format,
)
from services.session import SessionData  # noqa: E402

# The four stage positions of the tester's 4x4 map, as the file spells them.
POS4 = ["-25", "-8.333333333", "8.333333333", "25"]


# ---------------------------------------------------------------------------
# fixtures (synthetic replicas of the export's traits)
# ---------------------------------------------------------------------------

def positioned_text(positions, n=6, eol="\r\n", pad=True, blank=";;;"):
    """A ';'-delimited frame export whose headers carry ONE stage position.

    Reproduces every trait of the real file: CRLF, four fields per row with
    the last two empty ("1089.767;2346;;"), a ";;;" row between frames (the
    CSV form of the blank line the .txt export uses) and the truncated
    header "Frame;{i};(Position:;{x}" with its unclosed paren.

    Frame k holds intensities ``k * 1000 + 0.5 + j`` so a spectrum can be
    traced back to the frame it came from.
    """
    tail = ";;" if pad else ""
    shift = np.linspace(1089.767, 4366.766, n)
    out = []
    for k, x in enumerate(positions):
        out.append(f"Frame;{k + 1};(Position:;{x}{eol}")
        for j in range(n):
            out.append(f"{shift[j]:.3f};{k * 1000 + 0.5 + j}{tail}{eol}")
        if blank and k < len(positions) - 1:
            out.append(f"{blank}{eol}")
    return "".join(out)


def _expected(k, n=6):
    return k * 1000 + 0.5 + np.arange(n)


def _load(tmp_path, text, name="frames.csv", data_format="Auto", **opts):
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return _load_any(str(p), name, data_format, None, **opts)


def _frame_at(df, x, y):
    sub = df[(df["x"] == x) & (df["y"] == y)]
    return sub["Intensity"].to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# 1. detection: one coordinate is a frame series, two is Leuven
# ---------------------------------------------------------------------------

def test_positioned_frame_header_is_a_frame_series_not_leuven():
    text = positioned_text(POS4 * 4)
    assert detect_format(text) == "FrameSeries"


def test_two_and_three_coordinate_headers_are_still_leuven():
    assert detect_format("Frame 1 Position: (0; 1)\n1 2\n") == "Leuven"
    assert detect_format("Frame 1 (Position: -25;-25;0)\n1 2\n") == "Leuven"
    # a bare header first must not stop a later Leuven header from winning
    assert detect_format("Frame 1\n1 2\nFrame 2 Position: (0; 1)\n1 2\n") == "Leuven"
    # a European Leuven header has 2 coordinates, not 4
    assert detect_format("Frame 1 (Position: 0,5; 1,5)\n1 2\n") == "Leuven"


# ---------------------------------------------------------------------------
# 2. the grid comes from the repeating stage position
# ---------------------------------------------------------------------------

def test_positioned_frames_build_the_grid_from_the_position_cycle():
    df, mode, label, meta = process_frame_series(positioned_text(POS4 * 4))
    assert mode == "map"
    assert label == "Renishaw frame series (text, 4×4 map from frame positions)"
    assert meta["layout"] == "positions_row_major"
    assert meta["grid_shape"] == [4, 4]
    assert meta["frame_positions_present"] is True
    assert meta["position_grid_rejected"] is None
    np.testing.assert_allclose(
        meta["x_positions_um"], [-25.0, -8.333333333, 8.333333333, 25.0]
    )

    groups = df.groupby(["x", "y"])
    assert groups.ngroups == 16
    assert sorted(df["x"].unique()) == [0, 1, 2, 3]
    assert sorted(df["y"].unique()) == [0, 1, 2, 3]
    for k in range(16):
        np.testing.assert_allclose(_frame_at(df, k % 4, k // 4), _expected(k))


def test_positions_override_a_wrong_square_guess():
    """16 frames over EIGHT positions are an 8x2 map, not the 4x4 the
    square-count rule would silently assume."""
    pos = [str(v) for v in range(0, 80, 10)]      # 8 distinct positions
    df, mode, label, meta = process_frame_series(positioned_text(pos * 2))
    assert mode == "map"
    assert meta["layout"] == "positions_row_major"
    assert meta["grid_shape"] == [2, 8]
    assert label == "Renishaw frame series (text, 8×2 map from frame positions)"
    assert sorted(df["x"].unique()) == list(range(8))
    assert sorted(df["y"].unique()) == [0, 1]
    np.testing.assert_allclose(_frame_at(df, 5, 1), _expected(8 + 5))


def test_a_small_positioned_grid_becomes_a_map():
    """AUTO_MAP_MIN_SIDE refuses to GUESS a 3x3 map from a count of 9, but
    proven positions are not a guess."""
    df, mode, _, meta = process_frame_series(positioned_text(["0", "5", "10"] * 3))
    assert mode == "map"
    assert meta["grid_shape"] == [3, 3]
    assert meta["layout"] == "positions_row_major"


def test_serpentine_position_scan_maps_by_position_rank():
    """A return sweep puts each frame under its own stage position."""
    pos = POS4 + POS4[::-1] + POS4 + POS4[::-1]
    df, mode, _, meta = process_frame_series(positioned_text(pos))
    assert mode == "map" and meta["grid_shape"] == [4, 4]
    # frame 4 (index 4) sits at 25 µm -> rank 3, not at column 4 % 4 == 0
    np.testing.assert_allclose(_frame_at(df, 3, 1), _expected(4))
    np.testing.assert_allclose(_frame_at(df, 0, 1), _expected(7))
    # every pixel is filled exactly once
    assert df.groupby(["x", "y"]).ngroups == 16


@pytest.mark.parametrize("positions,reason", [
    # 18 frames over a 4-position cycle: the last map row is incomplete
    (POS4 * 4 + POS4[:2], "incomplete_last_row"),
    # positions that never repeat: a line scan, not a map
    ([str(v) for v in range(5)], "never_repeats"),
    # a position repeated inside one row: not a clean grid
    (["0", "5", "5", "10", "0", "5", "10", "10", "0"], "duplicate_in_row"),
])
def test_positions_that_cannot_prove_a_grid_degrade_to_a_collection(positions, reason):
    df, mode, label, meta = process_frame_series(positioned_text(positions))
    assert mode == "collection"
    assert meta["grid_shape"] is None
    assert meta["position_grid_rejected"] == reason
    assert (df["y"] == 0).all()
    assert sorted(df["x"].unique()) == list(range(len(positions)))
    # the label says WHY there is no map
    assert "collection" in label and "—" in label


def test_identical_positions_fall_back_to_the_square_count_rule():
    """One distinct position carries no layout information, so the 16-frame
    square rule still applies -- it must not be blocked by the new branch."""
    df, mode, label, meta = process_frame_series(positioned_text(["-25"] * 16))
    assert mode == "map"
    assert meta["layout"] == "square_row_major_assumed"
    assert meta["position_grid_rejected"] == "single_position"
    assert label == "Renishaw frame series (text, 4×4 map)"


def test_an_explicit_map_width_that_contradicts_the_positions_is_refused():
    with pytest.raises(ValueError) as exc:
        process_frame_series(positioned_text(POS4 * 4), layout="map", map_width=8)
    msg = str(exc.value)
    assert "4 pixels per map row" in msg and "set it to 4" in msg
    # the width the positions agree with is accepted
    _, mode, _, meta = process_frame_series(
        positioned_text(POS4 * 4), layout="map", map_width=4
    )
    assert mode == "map" and meta["grid_shape"] == [4, 4]


def test_bare_frame_series_is_completely_unchanged(tmp_path):
    """Regression fence around the tester's OLD, working 441-frame export."""
    text = "".join(
        f"Frame {k + 1}\r\n" + "".join(
            f"{s:.3f} {k * 1000 + 0.5 + j}\r\n"
            for j, s in enumerate(np.linspace(500.0, 1500.0, 4))
        ) + "\r\n"
        for k in range(441)
    )
    df, mode, label, meta = _load(tmp_path, text, name="bare.txt")
    assert mode == "map"
    assert label == "Renishaw frame series (text, 21×21 map)"
    assert meta["layout"] == "square_row_major_assumed"
    assert meta["grid_shape"] == [21, 21]
    assert df.groupby(["x", "y"]).ngroups == 441
    # no position ever reached the metadata
    assert meta["frame_positions_present"] is False
    assert meta["x_positions_um"] == []
    assert meta["position_grid_rejected"] is None


# ---------------------------------------------------------------------------
# 3. end to end: the whole export, through the same helper the routes use
# ---------------------------------------------------------------------------

def test_real_renishaw_semicolon_csv_shape_loads_as_a_map(tmp_path):
    """A byte-for-byte replica of the tester's file: 16 frames x 1024 points,
    CRLF, ';', trailing empty fields, ";;;" between frames."""
    blob = positioned_text(POS4 * 4, n=1024).encode("utf-8")
    assert b"\r\n" in blob and b"1089.767;0.5;;\r\n" in blob and b";;;\r\n" in blob

    df, mode, label, meta = _load(tmp_path, blob, name="HOPG.csv")
    assert mode == "map"
    assert meta["frame_count"] == 16 and meta["points_per_frame"] == 1024
    assert meta["shared_shift_axis"] is True
    assert label.endswith("4×4 map from frame positions)")

    sizes = df.groupby(["x", "y"]).size()
    assert sizes.nunique() == 1 and sizes.iloc[0] == 1024  # never ragged
    pivot = df.groupby(["y", "x"])["Intensity"].max().unstack()
    assert pivot.shape == (4, 4)
    assert not pivot.isna().to_numpy().any()


# ---------------------------------------------------------------------------
# 4. forced formats: ';' support and actionable errors
# ---------------------------------------------------------------------------

def test_forced_custom_reads_semicolon_and_trailing_empty_fields():
    df, mode = process_custom_format("100.0;1.0\n101.0;2.0\n")
    assert mode == "single" and len(df) == 2
    padded, mode2 = process_custom_format("100.0;1.0;;\n101.0;2.0;;\n")
    assert mode2 == "single"
    np.testing.assert_allclose(padded.to_numpy(), df.to_numpy())
    # a decimal comma is unambiguous next to a ';' delimiter
    euro, _ = process_custom_format("100,0;1,0;;\n101,0;2,0;;\n")
    np.testing.assert_allclose(euro.to_numpy(), df.to_numpy())


def test_an_interior_empty_field_is_still_a_malformed_row():
    """Only TRAILING padding is dropped: a hole in the middle of a row must
    not silently become a 2-column spectrum."""
    with pytest.raises(ValueError, match="numeric data columns"):
        process_custom_format("100.0;;1.0\n101.0;;2.0\n")


def test_forced_custom_splits_positioned_frame_headers():
    df, mode = process_custom_format(positioned_text(POS4 * 4, blank=""))
    assert mode == "collection"
    assert df.groupby(["x", "y"]).ngroups == 16


def test_forced_leuven_on_a_single_coordinate_export_raises_an_actionable_error():
    with pytest.raises(ValueError) as exc:
        process_leuven_format(positioned_text(POS4 * 4))
    msg = str(exc.value)
    assert "TWO map coordinates" in msg
    assert "Frame;1;(Position:;-25" in msg
    assert "'Auto'" in msg


def test_forced_leuven_on_a_bare_frame_series_raises_instead_of_indexerror():
    """``line.split("Position")[1]`` used to raise IndexError('list index out
    of range'), which reached the user as an unreadable 400."""
    with pytest.raises(ValueError, match="has no position"):
        process_leuven_format("Frame 1\n1 2\n3 4\n")


def test_forced_standard_error_names_the_delimiter():
    with pytest.raises(ValueError) as exc:
        process_standard_format(positioned_text(POS4))
    msg = str(exc.value)
    assert "TAB" in msg and "semicolons" in msg
    assert "'Frame;1;(Position:;-25'" in msg


# ---------------------------------------------------------------------------
# 5. honest data_mode
# ---------------------------------------------------------------------------

def test_data_mode_from_coordinates_only_singles_out_one_pixel():
    """Only the one-pixel case is corrected. A 1xN line scan stays a "map":
    the Map page has no line-scan view, so calling it a collection would take
    a working page away from every line-scan user."""
    def frame(xs, ys):
        return pd.DataFrame({"x": xs, "y": ys, "Raman_shift": [1.0] * len(xs),
                             "Intensity": [1.0] * len(xs)})

    assert data_mode_from_coordinates(frame([0, 0], [0, 0])) == "single"
    assert data_mode_from_coordinates(frame([0, 1], [0, 0])) == "map"
    assert data_mode_from_coordinates(frame([0, 0], [0, 1])) == "map"
    assert data_mode_from_coordinates(frame([0, 1, 0, 1], [0, 0, 1, 1])) == "map"


@pytest.mark.parametrize("rows,expected", [
    # one pixel: a single spectrum, NOT a one-pixel heatmap with ±0.5 µm axes
    ([(0, 0, 100, 1), (0, 0, 101, 2)], "single"),
    # a line scan keeps the Map page it has always had
    ([(0, 0, 100, 1), (1, 0, 100, 2), (2, 0, 100, 3)], "map"),
    # a real 2x2 map
    ([(x, y, 100, 1) for x in (0, 1) for y in (0, 1)], "map"),
])
def test_standard_text_reports_the_mode_it_actually_has(tmp_path, rows, expected):
    text = "\n".join("\t".join(str(v) for v in r) for r in rows) + "\n"
    _, mode, label, _ = _load(tmp_path, text, name="std.txt")
    assert (label, mode) == ("Standard", expected)


def test_leuven_reports_the_mode_it_actually_has(tmp_path):
    single = "Frame 1 (Position: 3; 7)\n100 1\n101 2\n"
    _, mode, label, _ = _load(tmp_path, single, name="leuven.txt")
    assert (label, mode) == ("Leuven", "single")


def test_leuven_reads_a_semicolon_csv_re_save(tmp_path):
    """Leuven rows used to be split on whitespace only, so a ';' re-save
    parsed to zero rows and surfaced as the generic 400."""
    text = "".join(
        f"Frame {i + 1} (Position: {x}; {y})\r\n100.0;1.0\r\n101.0;2.0\r\n"
        for i, (x, y) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)])
    )
    df, mode, label, _ = _load(tmp_path, text, name="leuven.csv")
    assert (label, mode) == ("Leuven", "map")
    assert df.groupby(["x", "y"]).ngroups == 4


def test_leuven_ignores_max_lines_rather_than_returning_half_a_map():
    """A line cut through a pixel grid drops whole pixels off the end AND
    leaves the last survivor holding a fraction of its spectrum, which then
    blows up peak fitting -- and a bare DataFrame has nowhere to report that
    the map is incomplete. So the Advanced "Limit lines" toggle must leave a
    Leuven map alone, exactly as it always has."""
    text = "".join(
        f"Frame {i + 1} (Position: {x}; {y})\n"
        + "".join(f"{100 + j} {j}\n" for j in range(5))
        for i, (x, y) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)])
    )
    full = process_leuven_format(text)
    limited = process_leuven_format(text, max_lines=8)
    np.testing.assert_allclose(limited.to_numpy(), full.to_numpy())
    # all four pixels, none of them a stump
    assert limited.groupby(["x", "y"]).size().to_dict() == {
        (0, 0): 5, (1, 0): 5, (0, 1): 5, (1, 1): 5,
    }


# ---------------------------------------------------------------------------
# 6. a failed load must not leave the previous dataset live
# ---------------------------------------------------------------------------

def _upload(client, blob, name="f.txt", **data):
    return client.post(
        "/api/data/upload",
        files={"file": (name, blob, "text/plain")},
        data={"data_format": "Auto", **data},
    )


def test_failed_upload_clears_the_previous_dataset(client, fixtures_dir):
    with open(fixtures_dir / "small_map_standard.txt", "rb") as f:
        assert _upload(client, f.read(), name="small.txt").status_code == 200
    info = client.get("/api/data/info").json()
    assert info["loaded"] is True and info["num_spectra"] == 9

    r = _upload(client, b"not a spectrum at all\n", name="garbage.txt")
    assert r.status_code == 400

    info = client.get("/api/data/info").json()
    assert info["loaded"] is False
    assert info["num_spectra"] is None
    # and the pipeline is closed behind it
    assert client.get("/api/data/spectrum", params={"x": 0, "y": 0}).status_code == 400


def test_a_missing_path_does_not_clear_the_current_dataset(client, fixtures_dir):
    """Nothing was attempted, so there is nothing to invalidate."""
    with open(fixtures_dir / "small_map_standard.txt", "rb") as f:
        assert _upload(client, f.read(), name="small.txt").status_code == 200

    r = client.post("/api/data/load-path",
                    json={"file_path": "/nope/does/not/exist.txt",
                          "data_format": "Auto"})
    assert r.status_code == 404
    assert client.get("/api/data/info").json()["loaded"] is True


@pytest.mark.parametrize("typed", ["{path}", '"{path}"', "'{path}'", "  {path} ", "~/a map.txt", '"~/a map.txt"'])
def test_a_typed_path_may_be_quoted_or_start_from_home(client, fixtures_dir, tmp_path, monkeypatch, typed):
    """Windows copies a path in quotes; on a Mac and on Linux people write ~."""
    path = tmp_path / "a map.txt"
    path.write_bytes((fixtures_dir / "small_map_standard.txt").read_bytes())
    for home in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(home, str(tmp_path))
    r = client.post("/api/data/load-path", json={"file_path": typed.format(path=path)})
    assert r.status_code == 200, r.text
    assert client.get("/api/data/info").json()["file"] == "a map.txt"


def test_a_folder_is_not_a_file(client, tmp_path):
    r = client.post("/api/data/load-path", json={"file_path": str(tmp_path)})
    assert (r.status_code, r.json()["detail"]) == (404, f"File not found: {tmp_path}")


def test_a_cancelled_upload_keeps_the_current_dataset():
    """A user-cancelled upload is not a parse failure: the dataset they are
    working on has to survive it."""
    session = SessionData()
    session.data = pd.DataFrame({"x": [0.0], "y": [0.0],
                                 "Raman_shift": [100.0], "Intensity": [1.0]})
    session.data_format = "Standard"

    class _CancelledUpload:
        filename = "cancelled.txt"

        async def read(self, _size):
            raise asyncio.CancelledError

    request = types.SimpleNamespace(state=types.SimpleNamespace(session=session))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(routes_data.upload_file(
            request, file=_CancelledUpload(), data_format="Auto",
            max_lines=None, downsample=None, frame_layout="auto",
            frame_map_width=None,
        ))
    assert session.data is not None
    assert session.data_format == "Standard"
