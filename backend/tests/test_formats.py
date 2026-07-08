"""Tests for the v2.1.0 binary/vendor format ingestion (io_utils/binary_loader).

Three layers:
  1. Sniffing — magic bytes / extension dispatch, including the "not ours →
     None" contract that protects the legacy text pipeline.
  2. Normalizer invariants — canonical columns, pixel-grid maps, duplicate
     positions degrading to collections, NaN dropping, the memory guard.
  3. Real-file end-to-end — synthetic fixtures for the container formats
     (npy/npz/mat/HDF5/JCAMP) plus optional vendor samples in
     tests/fixtures/ (skipped when absent).
"""

import pathlib
import sys

import numpy as np
import pytest

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from io_utils import binary_loader as bl  # noqa: E402
from api.routes_data import _load_any  # noqa: E402

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

CANON = ["x", "y", "Raman_shift", "Intensity"]


def _check_invariants(df, mode):
    assert list(df.columns) == CANON
    assert mode in ("map", "single", "collection")
    for col in CANON:
        assert np.isfinite(df[col].to_numpy(dtype=float)).all(), f"non-finite in {col}"
    groups = df.groupby(["x", "y"])
    if mode == "single":
        assert groups.ngroups == 1
    if mode == "map":
        # pivot-safety: each (x, y) appears once per shift value
        sizes = groups.size().to_numpy()
        assert sizes.max() == sizes.min(), "ragged groups in map"


# ---------------------------------------------------------------------------
# 1. Sniffing
# ---------------------------------------------------------------------------

def test_sniff_wdf_magic(tmp_path):
    p = tmp_path / "sample.wdf"
    p.write_bytes(b"WDF1" + b"\x00" * 64)
    assert bl.sniff_format(str(p), "sample.wdf") == "wdf"


def test_sniff_opus_magic_numeric_ext(tmp_path):
    p = tmp_path / "sample.0"
    p.write_bytes(b"\n\n\xfe\xfe" + b"\x00" * 64)
    assert bl.sniff_format(str(p), "sample.0") == "opus"


def test_sniff_jcamp_by_content(tmp_path):
    p = tmp_path / "spectrum.weird"
    p.write_bytes(b"##TITLE=demo\n##END=\n")
    assert bl.sniff_format(str(p), "spectrum.weird") == "jcamp"


def test_sniff_plain_text_is_none(tmp_path):
    p = tmp_path / "map.txt"
    p.write_text("1.0\t2.0\t100.0\t5.0\n")
    assert bl.sniff_format(str(p), "map.txt") is None


def test_sniff_npy(tmp_path):
    p = tmp_path / "arr.npy"
    np.save(p, np.zeros((4, 2)))
    assert bl.sniff_format(str(p), "arr.npy") == "npy"


def _build_synthetic_wxd(path, spectra, axis, origins=None):
    """Emit a WiRE 2/3 .wxd container per the reverse-engineered layout."""
    import struct
    import zlib

    def tagged(vals):
        return b"".join(struct.pack("<Hd", 5, float(v)) for v in vals)

    blobs = [zlib.compress(struct.pack("<Q", len(axis)) + tagged(axis) + b"\xc0\xff\xee\x01")]
    for i, s in enumerate(spectra):
        name = f"DataList{i}".encode("utf-16-le") + b"\x00\x00"
        hdr = struct.pack("<II", 9, 0) + struct.pack("<I", len(name)) + name
        hdr += b"\x0d\x00" + b"\x00" * 16 + struct.pack("<II", len(s), 0)
        footer = b"\xc0\xff\xee\x01"
        if origins is not None:
            x, y = origins[i]
            for pname, val in (("DataOriginValue0", y), ("DataOriginValue1", x)):
                nb = pname.encode("utf-16-le") + b"\x00\x00"
                footer += struct.pack("<I", len(nb)) + nb + struct.pack("<Hd", 5, float(val))
        footer += b"\xc0\xff\xee\x01" + struct.pack("<I", 3)
        blobs.append(zlib.compress(hdr + tagged(s) + footer))
    path.write_bytes(b"#WXD" + b"0" * 40 + b".\n" + b"".join(blobs))


def test_wxd_synthetic_map(tmp_path):
    axis = np.linspace(1800, 1000, 24)
    rng = np.random.default_rng(12)
    origins = [(x, y) for y in (0.0, 100.0) for x in (0.0, 100.0, 200.0)]
    spectra = rng.random((6, 24)) * 500
    p = tmp_path / "map.wxd"
    _build_synthetic_wxd(p, spectra, axis, origins)
    df, mode, label, meta = bl.try_load(str(p), "map.wxd")
    assert mode == "map"
    assert "WXD" in label
    _check_invariants(df, mode)
    assert df.groupby(["x", "y"]).ngroups == 6
    # pixel (1,1) = stage position (100, 100) = spectra[4]
    got = df[(df.x == 1.0) & (df.y == 1.0)]["Intensity"].to_numpy()
    assert np.allclose(np.sort(got), np.sort(spectra[4].astype(np.float32)))


def test_wxd_synthetic_single(tmp_path):
    axis = np.linspace(400, 1800, 32)
    spec = np.random.default_rng(13).random((1, 32))
    p = tmp_path / "single.wxd"
    _build_synthetic_wxd(p, spec, axis)
    df, mode, label, meta = bl.try_load(str(p), "single.wxd")
    assert mode == "single"
    _check_invariants(df, mode)
    assert len(df) == 32


def test_wxd_corrupt_gives_guidance(tmp_path):
    p = tmp_path / "old_wire.wxd"
    p.write_bytes(b"#WXD" + b"\x01\x02\x03\x04" * 32)
    with pytest.raises(ValueError, match="Batch File Converter"):
        bl.try_load(str(p), "old_wire.wxd")


def test_recognized_but_corrupt_raises_clean_error(tmp_path):
    p = tmp_path / "broken.wdf"
    p.write_bytes(b"WDF1" + b"\x01" * 32)  # magic ok, body garbage
    with pytest.raises(ValueError):
        bl.try_load(str(p), "broken.wdf")


# ---------------------------------------------------------------------------
# 2. Normalizer invariants
# ---------------------------------------------------------------------------

def test_positions_jitter_snaps_to_pixel_grid():
    shift = np.linspace(100, 200, 11)
    m = 6  # 3 x-positions × 2 y-positions with float jitter
    xpos = np.array([12.4999, 17.5001, 22.5000, 12.5001, 17.4999, 22.4999])
    ypos = np.array([0.0001, 0.0000, -0.0001, 5.0001, 4.9999, 5.0000])
    spectra = np.random.default_rng(0).random((m, 11))
    df, mode, label, meta = bl._normalize_positions(shift, spectra, xpos, ypos, "t", {})
    assert mode == "map"
    _check_invariants(df, mode)
    assert sorted(df["x"].unique()) == [0.0, 1.0, 2.0]
    assert sorted(df["y"].unique()) == [0.0, 1.0]
    assert "x_positions_um" in meta


def test_duplicate_positions_degrade_to_collection():
    shift = np.linspace(100, 200, 5)
    spectra = np.ones((4, 5))
    xpos = np.array([0.0, 0.0, 1.0, 1.0])
    ypos = np.array([0.0, 0.0, 1.0, 1.0])  # each point twice (Z-stack)
    df, mode, label, meta = bl._normalize_positions(shift, spectra, xpos, ypos, "t", {})
    assert mode == "collection"
    _check_invariants(df, mode)


def test_nan_rows_are_dropped():
    shift = np.linspace(100, 200, 5)
    y = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
    df, mode, label, meta = bl._normalize_single(shift, y, "t", {})
    assert len(df) == 3
    _check_invariants(df, mode)


def test_memory_guard_raises():
    with pytest.raises(ValueError, match="Downsample"):
        bl._guard_rows(100_000, 10_000)


def test_map_cube_uses_pixel_indices():
    cube = np.random.default_rng(1).random((3, 4, 7))
    shift = np.linspace(400, 500, 7)
    df, mode, label, meta = bl._normalize_map(shift, cube, "t", {})
    assert mode == "map"
    _check_invariants(df, mode)
    assert df.groupby(["x", "y"]).ngroups == 12
    assert set(df["x"].unique()) == {0.0, 1.0, 2.0, 3.0}
    assert set(df["y"].unique()) == {0.0, 1.0, 2.0}


# ---------------------------------------------------------------------------
# 3. Container formats end-to-end (synthetic fixtures)
# ---------------------------------------------------------------------------

def test_npy_two_columns(tmp_path):
    shift = np.linspace(100, 3000, 50)
    inten = np.random.default_rng(2).random(50)
    p = tmp_path / "spec.npy"
    np.save(p, np.column_stack([shift, inten]))
    df, mode, label, meta = bl.try_load(str(p), "spec.npy")
    assert mode == "single"
    _check_invariants(df, mode)
    assert len(df) == 50


def test_npz_named_keys(tmp_path):
    shift = np.linspace(100, 3000, 40)
    spectra = np.random.default_rng(3).random((5, 40))
    p = tmp_path / "coll.npz"
    np.savez(p, wavenumber=shift, spectra=spectra)
    df, mode, label, meta = bl.try_load(str(p), "coll.npz")
    assert mode == "collection"
    _check_invariants(df, mode)
    assert df.groupby(["x", "y"]).ngroups == 5


def test_mat_witec_like_map(tmp_path):
    import scipy.io as spio

    shift = np.linspace(200, 1800, 30)
    w, h = 4, 3
    data = np.random.default_rng(4).random((w * h, 30))
    axisscale = np.empty((2,), dtype=object)
    axisscale[0] = np.empty((0,))
    entry = np.empty((2,), dtype=object)
    entry[0] = shift
    entry[1] = "rel. 1/cm"
    axisscale[1] = entry
    p = tmp_path / "witec.mat"
    spio.savemat(str(p), {"Struct": {"data": data, "axisscale": axisscale,
                                     "imagesize": np.array([w, h])}})
    df, mode, label, meta = bl.try_load(str(p), "witec.mat")
    assert mode == "map"
    _check_invariants(df, mode)
    assert df.groupby(["x", "y"]).ngroups == w * h
    assert "WITec" in label


def test_mat_generic_axis_plus_matrix(tmp_path):
    import scipy.io as spio

    shift = np.linspace(150, 2000, 25)
    spectra = np.random.default_rng(5).random((6, 25))
    p = tmp_path / "generic.mat"
    spio.savemat(str(p), {"wavenumber": shift, "intensities": spectra})
    df, mode, label, meta = bl.try_load(str(p), "generic.mat")
    assert mode == "collection"
    _check_invariants(df, mode)


def test_hdf5_nexus_nxdata(tmp_path):
    import h5py

    shift = np.linspace(300, 3200, 20)
    spectra = np.random.default_rng(6).random((4, 20))
    p = tmp_path / "raman.nxs"
    with h5py.File(p, "w") as f:
        entry = f.create_group("entry")
        nxd = entry.create_group("data")
        nxd.attrs["NX_class"] = "NXdata"
        nxd.attrs["signal"] = "counts"
        nxd.attrs["axes"] = ["spectrum", "raman_shift"]
        nxd.create_dataset("counts", data=spectra)
        nxd.create_dataset("raman_shift", data=shift)
    df, mode, label, meta = bl.try_load(str(p), "raman.nxs")
    assert mode == "collection"
    assert "NeXus" in label
    _check_invariants(df, mode)


def test_hdf5_generic(tmp_path):
    import h5py

    shift = np.linspace(300, 3200, 15)
    cube = np.random.default_rng(7).random((3, 3, 15))
    p = tmp_path / "map.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("wavenumber", data=shift)
        f.create_dataset("intensity_cube", data=cube)
    df, mode, label, meta = bl.try_load(str(p), "map.h5")
    assert mode == "map"
    _check_invariants(df, mode)


def test_jcamp_single(tmp_path):
    shift = np.linspace(400, 1800, 20)
    inten = np.random.default_rng(8).random(20) * 100
    lines = ["##TITLE=test spectrum", "##JCAMP-DX=4.24", "##DATA TYPE=RAMAN SPECTRUM",
             f"##NPOINTS={len(shift)}", "##XYDATA=(XY..XY)"]
    lines += [f"{x:.2f}, {y:.4f}" for x, y in zip(shift, inten)]
    lines += ["##END="]
    p = tmp_path / "spec.jdx"
    p.write_text("\n".join(lines))
    df, mode, label, meta = bl.try_load(str(p), "spec.jdx")
    assert mode == "single"
    _check_invariants(df, mode)
    assert len(df) == 20


# ---------------------------------------------------------------------------
# 4. _load_any: text fallback still byte-identical to the legacy pipeline
# ---------------------------------------------------------------------------

def test_load_any_standard_text(tmp_path):
    rows = []
    for x in (0.0, 1.0):
        for y in (0.0, 1.0):
            for s in np.linspace(100, 200, 5):
                rows.append(f"{x}\t{y}\t{s}\t{np.random.default_rng(9).random():.4f}")
    p = tmp_path / "map.txt"
    p.write_text("\n".join(rows))
    df, mode, label, meta = _load_any(str(p), "map.txt", "Auto", None)
    assert label == "Standard"
    assert mode == "map"
    _check_invariants(df, mode)


def test_load_any_two_column_text(tmp_path):
    p = tmp_path / "single.csv"
    p.write_text("\n".join(f"{s},{i}" for s, i in zip(np.linspace(100, 200, 30),
                                                       np.random.default_rng(10).random(30))))
    df, mode, label, meta = _load_any(str(p), "single.csv", "Auto", None)
    assert mode == "single"
    _check_invariants(df, mode)


def test_load_any_leuven_text(tmp_path):
    lines = []
    for (x, y) in ((0, 0), (1, 0)):
        lines.append(f"Frame 1 Position: ({x}; {y})")
        lines += [f"{s} {v}" for s, v in zip(np.linspace(100, 200, 4), (1, 2, 3, 4))]
    p = tmp_path / "leuven.txt"
    p.write_text("\n".join(lines))
    df, mode, label, meta = _load_any(str(p), "leuven.txt", "Auto", None)
    assert label == "Leuven"
    _check_invariants(df, mode)


def test_load_any_explicit_format_skips_binary(tmp_path):
    """When the user forces a text format, binary sniffing must not interfere."""
    p = tmp_path / "map.txt"
    p.write_text("0.0\t0.0\t100.0\t1.0\n0.0\t0.0\t101.0\t2.0\n")
    df, mode, label, meta = _load_any(str(p), "map.txt", "Standard", None)
    assert label == "Standard"


# ---------------------------------------------------------------------------
# 5. Vendor samples (real files, optional — skipped when not present)
# ---------------------------------------------------------------------------

def _fixture(name):
    p = FIXTURES / name
    if not p.exists():
        pytest.skip(f"fixture {name} not present")
    return str(p)


def test_real_wdf():
    p = _fixture("sample.wdf")
    df, mode, label, meta = bl.try_load(p, "sample.wdf")
    _check_invariants(df, mode)
    assert "Renishaw" in label


def test_real_spc():
    p = _fixture("sample.spc")
    df, mode, label, meta = bl.try_load(p, "sample.spc")
    _check_invariants(df, mode)


def test_real_opus():
    p = _fixture("sample.0")
    df, mode, label, meta = bl.try_load(p, "sample.0")
    _check_invariants(df, mode)


def test_real_spa():
    p = _fixture("sample.spa")
    df, mode, label, meta = bl.try_load(p, "sample.spa")
    _check_invariants(df, mode)


def test_synthetic_spa(tmp_path):
    """Build a minimal .spa byte-layout (offsets 386/564/576) and read it back."""
    import struct

    n = 64
    w_min, w_max = 400.0, 1800.0
    inten = np.random.default_rng(11).random(n).astype("<f4")
    data_offset = 600
    buf = bytearray(data_offset + 4 * n)
    struct.pack_into("i", buf, 386, data_offset)
    struct.pack_into("i", buf, 564, n)
    struct.pack_into("f", buf, 576, w_max)
    struct.pack_into("f", buf, 580, w_min)
    buf[data_offset:data_offset + 4 * n] = inten.tobytes()
    p = tmp_path / "synth.spa"
    p.write_bytes(bytes(buf))
    df, mode, label, meta = bl.try_load(str(p), "synth.spa")
    assert mode == "single"
    _check_invariants(df, mode)
    assert len(df) == n


def test_real_ngs():
    p = _fixture("sample.ngs")
    df, mode, label, meta = bl.try_load(p, "sample.ngs")
    _check_invariants(df, mode)


def test_real_spe():
    p = _fixture("sample.spe")
    df, mode, label, meta = bl.try_load(p, "sample.spe")
    _check_invariants(df, mode)
