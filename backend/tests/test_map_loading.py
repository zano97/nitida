"""Map-specific loading tests (v2.1.0 vendor formats).

Maps take a different path from single spectra: stage positions must become a
clean pixel grid, the long DataFrame must survive the map pipeline's
pivot(index='y', columns='x'), and point-spectrum retrieval must work with
the frontend's 0.5-tolerance coordinate matching. These tests exercise that
whole chain — including the full HTTP upload flow — for the vendor-format
map layouts (WITec .mat, HDF5 cubes, Renishaw WDF map/line branches) and for
the coordinate-less Renishaw "Frame N" text series, whose grid is inferred
(square count) or chosen by the user (frame_layout / frame_map_width).
"""

import io
import pathlib
import sys

import numpy as np
import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from io_utils import binary_loader as bl  # noqa: E402
from api.routes_data import get_spectrum_from_point  # noqa: E402

CANON = ["x", "y", "Raman_shift", "Intensity"]


def _witec_mat_bytes(w=4, h=3, n=30, seed=0):
    """Build a WITec-Suite-style .mat map in memory."""
    import scipy.io as spio

    shift = np.linspace(200, 1800, n)
    data = np.random.default_rng(seed).random((w * h, n))
    axisscale = np.empty((2,), dtype=object)
    axisscale[0] = np.empty((0,))
    entry = np.empty((2,), dtype=object)
    entry[0] = shift
    entry[1] = "rel. 1/cm"
    axisscale[1] = entry
    buf = io.BytesIO()
    spio.savemat(buf, {"Struct": {"data": data, "axisscale": axisscale,
                                  "imagesize": np.array([w, h])}})
    return buf.getvalue(), shift


# ---------------------------------------------------------------------------
# 1. Map survives the downstream pipeline primitives
# ---------------------------------------------------------------------------

def test_witec_map_pivot_compatibility(tmp_path):
    """core/map_analysis pivots per-spectrum results on (y, x) — a loaded map
    must produce a complete, duplicate-free grid or the whole Map page dies."""
    blob, shift = _witec_mat_bytes(w=5, h=4, n=20)
    p = tmp_path / "map.mat"
    p.write_bytes(blob)
    df, mode, label, meta = bl.try_load(str(p), "map.mat")
    assert mode == "map"

    # simulate the map-analysis result pivot
    results = df.groupby(["x", "y"], as_index=False)["Intensity"].mean()
    pivot = results.pivot(index="y", columns="x", values="Intensity")
    assert pivot.shape == (4, 5)
    assert not pivot.isna().any().any(), "grid has holes"


def test_map_point_spectrum_retrieval(tmp_path):
    """get_spectrum_from_point must find each pixel's spectrum, including with
    the frontend's slightly-off float coordinates (atol 0.5 matching)."""
    blob, shift = _witec_mat_bytes(w=4, h=3, n=25)
    p = tmp_path / "map.mat"
    p.write_bytes(blob)
    df, mode, label, meta = bl.try_load(str(p), "map.mat")
    assert mode == "map"

    exact = get_spectrum_from_point(df, 2, 1)
    assert len(exact) == 25
    assert (exact["Raman_shift"].to_numpy() == np.sort(exact["Raman_shift"].to_numpy())).all()

    # frontend click drift: Plotly heatmap coords come back as floats
    drifted = get_spectrum_from_point(df, 2.3, 0.7)
    assert len(drifted) == 25
    assert (drifted["x"].iloc[0], drifted["y"].iloc[0]) == (2.0, 1.0)


def test_map_every_pixel_has_full_spectrum(tmp_path):
    blob, shift = _witec_mat_bytes(w=3, h=3, n=15)
    p = tmp_path / "m.mat"
    p.write_bytes(blob)
    df, mode, label, meta = bl.try_load(str(p), "m.mat")
    sizes = df.groupby(["x", "y"]).size()
    assert sizes.nunique() == 1 and sizes.iloc[0] == 15
    assert sizes.count() == 9


# ---------------------------------------------------------------------------
# 2. Renishaw WDF map / line branches (reader mocked — the branch logic and
#    grid snapping are OURS; the real single-spectrum .wdf is tested elsewhere)
# ---------------------------------------------------------------------------

class _FakeUnit:
    name = "RamanShift"


class _FakeWDF:
    """Mimics renishawWiRE.WDFReader for a StreamLine map measurement."""

    def __init__(self, path):
        rng = np.random.default_rng(42)
        self.xdata = np.linspace(300, 1900, 40)
        h, w = 3, 4
        # measurement_type 3 → spectra come back (h*w, n) with stage positions
        self.spectra = rng.random((h * w, 40))
        xs = np.array([10.0, 12.5, 15.0, 17.5])
        ys = np.array([-5.0, 0.0, 5.0])
        gx, gy = np.meshgrid(xs, ys)
        jitter = rng.normal(0, 1e-4, gx.size)
        self.xpos = gx.ravel() + jitter
        self.ypos = gy.ravel() - jitter
        self.laser_length = 785.0
        self.accumulation_count = 1
        self.spectral_unit = _FakeUnit()
        self.xlist_unit = _FakeUnit()
        self.application_name = "WiRE"
        self.application_version = "5"


def _write_valid_wdf_skeleton(path):
    """One structurally-valid 16-byte block so _validate_wdf_blocks passes
    (the actual parsing is mocked)."""
    import struct

    path.write_bytes(b"WDF1" + b"\x00" * 4 + struct.pack("<Q", 16))


def test_wdf_map_branch_snaps_to_pixel_grid(monkeypatch, tmp_path):
    import types

    fake_mod = types.SimpleNamespace(WDFReader=_FakeWDF)
    monkeypatch.setitem(sys.modules, "renishawWiRE", fake_mod)

    p = tmp_path / "fake.wdf"
    _write_valid_wdf_skeleton(p)
    df, mode, label, meta = bl._load_wdf(str(p))
    assert mode == "map"
    assert list(df.columns) == CANON
    assert df.groupby(["x", "y"]).ngroups == 12
    assert set(df["x"].unique()) == {0.0, 1.0, 2.0, 3.0}
    assert set(df["y"].unique()) == {0.0, 1.0, 2.0}
    # physical stage positions preserved in metadata
    assert meta["x_positions_um"] == pytest.approx([10.0, 12.5, 15.0, 17.5], abs=1e-2)
    # pivot-safe
    results = df.groupby(["x", "y"], as_index=False)["Intensity"].mean()
    pivot = results.pivot(index="y", columns="x", values="Intensity")
    assert pivot.shape == (3, 4) and not pivot.isna().any().any()


class _FakeWDFLine(_FakeWDF):
    def __init__(self, path):
        super().__init__(path)
        rng = np.random.default_rng(7)
        self.spectra = rng.random((6, 40))
        self.xpos = np.linspace(0, 50, 6)   # line scan: y constant
        self.ypos = np.zeros(6)


def test_wdf_line_scan_becomes_collection(monkeypatch, tmp_path):
    import types

    monkeypatch.setitem(sys.modules, "renishawWiRE", types.SimpleNamespace(WDFReader=_FakeWDFLine))
    p = tmp_path / "line.wdf"
    _write_valid_wdf_skeleton(p)
    df, mode, label, meta = bl._load_wdf(str(p))
    assert mode == "collection"
    assert df.groupby(["x", "y"]).ngroups == 6


def test_cube_line_scan_becomes_collection():
    cube = np.random.default_rng(3).random((1, 8, 12))
    df, mode, label, meta = bl._normalize_map(np.linspace(100, 200, 12), cube, "t", {})
    assert mode == "collection"
    assert df.groupby(["x", "y"]).ngroups == 8


# ---------------------------------------------------------------------------
# 3. Full HTTP upload flow (the exact path the frontend uses)
# ---------------------------------------------------------------------------

def test_http_upload_witec_map(client):
    blob, shift = _witec_mat_bytes(w=4, h=3, n=20, seed=5)
    r = client.post(
        "/api/data/upload",
        files={"file": ("witec_map.mat", blob, "application/octet-stream")},
        data={"data_format": "Auto"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_mode"] == "map"
    assert body["num_spectra"] == 12
    assert "WITec" in body["data_format"]

    info = client.get("/api/data/info").json()
    assert info["data_mode"] == "map"

    spec = client.get("/api/data/spectrum", params={"x": 1, "y": 2})
    assert spec.status_code == 200, spec.text


def test_http_upload_hdf5_cube_map(client):
    import h5py

    shift = np.linspace(300, 3200, 16)
    cube = np.random.default_rng(9).random((3, 4, 16))
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.create_dataset("wavenumber", data=shift)
        f.create_dataset("intensity_cube", data=cube)
    r = client.post(
        "/api/data/upload",
        files={"file": ("cube.h5", buf.getvalue(), "application/octet-stream")},
        data={"data_format": "Auto"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_mode"] == "map"
    assert body["num_spectra"] == 12


def test_http_upload_text_map_regression(client):
    """The pre-existing text path must be byte-identical through the new dispatcher."""
    rows = []
    for x in (0.0, 1.0, 2.0):
        for y in (0.0, 1.0):
            for s in np.linspace(100, 200, 5):
                rows.append(f"{x}\t{y}\t{s}\t{1.0}")
    r = client.post(
        "/api/data/upload",
        files={"file": ("map.txt", "\n".join(rows).encode(), "text/plain")},
        data={"data_format": "Auto"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_format"] == "Standard"
    assert body["data_mode"] == "map"
    assert body["num_spectra"] == 6


def test_http_upload_map_with_downsample(client):
    blob, _ = _witec_mat_bytes(w=6, h=4, n=10, seed=6)
    r = client.post(
        "/api/data/upload",
        files={"file": ("big_map.mat", blob, "application/octet-stream")},
        data={"data_format": "Auto", "downsample": "2"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["num_spectra"] == 12  # 24 spectra → every 2nd


def test_http_upload_corrupt_wdf_clean_400(client):
    r = client.post(
        "/api/data/upload",
        files={"file": ("broken.wdf", b"WDF1" + b"\x00" * 100, "application/octet-stream")},
        data={"data_format": "Auto"},
    )
    assert r.status_code == 400
    assert "WDF" in r.json()["detail"]


# ---------------------------------------------------------------------------
# 4. Coordinate-less Renishaw "Frame N" text series → map
#    (grid inferred from a square frame count, or frame_layout="map" +
#    frame_map_width chosen by the user)
# ---------------------------------------------------------------------------

def _frame_series_bytes(m, n=20, eol="\r\n"):
    """Frame k (0-based) has the constant intensity k + 0.5."""
    shift = np.linspace(500.0, 1500.0, n)
    out = []
    for k in range(m):
        out.append(f"Frame {k + 1}{eol}")
        out += [f"{s:.3f} {k + 0.5:.1f}{eol}" for s in shift]
        out.append(eol)
    return "".join(out).encode("ascii")


def _load_frames(tmp_path, m, **opts):
    from api.routes_data import _load_any

    p = tmp_path / "frames.txt"
    p.write_bytes(_frame_series_bytes(m))
    return _load_any(str(p), "frames.txt", "Auto", None, **opts)


def test_frame_series_square_map_pivot_compatibility(tmp_path):
    df, mode, label, meta = _load_frames(tmp_path, 25)
    assert mode == "map" and label.endswith("5×5 map)")
    assert list(df.columns) == CANON
    results = df.groupby(["x", "y"], as_index=False)["Intensity"].mean()
    pivot = results.pivot(index="y", columns="x", values="Intensity")
    assert pivot.shape == (5, 5) and not pivot.isna().any().any()
    # row-major: pivot[y][x] is frame y * 5 + x
    expected = np.arange(25).reshape(5, 5) + 0.5
    np.testing.assert_allclose(pivot.to_numpy(), expected)


def test_frame_series_user_width_map_pivot_compatibility(tmp_path):
    """28 frames, width 7 → 7 columns × 4 rows; pivot is (rows, columns)."""
    df, mode, label, meta = _load_frames(tmp_path, 28, frame_layout="map",
                                         frame_map_width=7)
    assert mode == "map" and label.endswith("7×4 map)")
    assert set(df["x"].unique()) == {float(v) for v in range(7)}
    assert set(df["y"].unique()) == {0.0, 1.0, 2.0, 3.0}
    sizes = df.groupby(["x", "y"]).size()
    assert sizes.count() == 28 and sizes.nunique() == 1 and sizes.iloc[0] == 20

    results = df.groupby(["x", "y"], as_index=False)["Intensity"].mean()
    pivot = results.pivot(index="y", columns="x", values="Intensity")
    assert pivot.shape == (4, 7) and not pivot.isna().any().any()
    np.testing.assert_allclose(pivot.to_numpy(), np.arange(28).reshape(4, 7) + 0.5)

    # frontend click drift resolves to the right pixel: (5, 2) = frame 19
    drifted = get_spectrum_from_point(df, 5.3, 1.6)
    assert len(drifted) == 20
    assert (drifted["x"].iloc[0], drifted["y"].iloc[0]) == (5.0, 2.0)
    np.testing.assert_allclose(drifted["Intensity"].to_numpy(dtype=float), 19.5)


def test_frame_series_collection_layouts_are_not_maps(tmp_path):
    for opts in ({}, {"frame_layout": "collection"}):
        df, mode, _, _ = _load_frames(tmp_path, 28, **opts)
        assert mode == "collection"
        assert (df["y"] == 0).all() and df["x"].max() == 27
    # a square count the user does not want as a map
    df, mode, _, _ = _load_frames(tmp_path, 25, frame_layout="collection")
    assert mode == "collection" and df.groupby(["x", "y"]).ngroups == 25


def test_http_upload_frame_series_user_width_map(client):
    blob = _frame_series_bytes(28)
    r = client.post(
        "/api/data/upload",
        files={"file": ("BEC_like.txt", blob, "text/plain")},
        data={"data_format": "Auto", "frame_layout": "map", "frame_map_width": "4"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_mode"] == "map" and body["num_spectra"] == 28
    assert body["data_format"] == "Renishaw frame series (text, 4×7 map)"

    info = client.get("/api/data/info").json()
    assert info["data_mode"] == "map"
    assert info["x_range"] == [0.0, 3.0] and info["y_range"] == [0.0, 6.0]

    spec = client.get("/api/data/spectrum", params={"x": 3, "y": 6})
    assert spec.status_code == 200, spec.text
    np.testing.assert_allclose(spec.json()["intensity"], 27.5)

    # impossible width: clean, actionable 400 (count + the widths that fit)
    r = client.post(
        "/api/data/upload",
        files={"file": ("BEC_like.txt", blob, "text/plain")},
        data={"data_format": "Auto", "frame_layout": "map", "frame_map_width": "5"},
    )
    assert r.status_code == 400
    assert "28 frames" in r.json()["detail"] and "2, 4, 7, 14" in r.json()["detail"]
