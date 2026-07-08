"""Minimal Princeton Instruments .spe reader (WinSpec v2.x and LightField v3).

Written in-house against the publicly documented SPE layout (fixed 4100-byte
header + raw frames; v3 appends an XML footer). Kept dependency-free on
purpose: spe2py (MIT) hard-depends on matplotlib, which we don't want in the
PyInstaller bundle, so we read the handful of header fields we need directly.

Returns (wavelength_or_pixel_axis, frames_2d, meta):
  - axis: 1D float array. For v3 files with a wavelength calibration this is
    in nm (meta["axis_unit"] == "nm"); otherwise it's a pixel index.
  - frames_2d: (n_spectra, n_points) — frames × (rows flattened as spectra).
"""

import struct
import xml.etree.ElementTree as ET

import numpy as np

_HEADER_LEN = 4100
# datatype code at offset 108 → numpy dtype
_DTYPES = {
    0: "<f4",   # 32-bit float
    1: "<i4",   # 32-bit signed int
    2: "<i2",   # 16-bit signed int
    3: "<u2",   # 16-bit unsigned int
    5: "<f8",   # 64-bit float
    6: "<u1",   # 8-bit unsigned int
    8: "<u4",   # 32-bit unsigned int
}


def _u16(buf, off):
    return struct.unpack_from("<H", buf, off)[0]


def _i16(buf, off):
    return struct.unpack_from("<h", buf, off)[0]


def _i32(buf, off):
    return struct.unpack_from("<i", buf, off)[0]


def read_spe(path: str):
    with open(path, "rb") as f:
        header = f.read(_HEADER_LEN)
        if len(header) < _HEADER_LEN:
            raise ValueError("Not a readable .spe file (header too short).")

        xdim = _u16(header, 42)
        ydim = _u16(header, 656)
        dtype_code = _i16(header, 108)
        num_frames = _i32(header, 1446)
        version = struct.unpack_from("<f", header, 1992)[0]

        if xdim <= 0 or ydim <= 0 or num_frames <= 0:
            raise ValueError("Not a readable .spe file (bad dimensions).")
        if dtype_code not in _DTYPES:
            raise ValueError(f"Unsupported .spe datatype code {dtype_code}.")
        n_px = xdim * ydim
        if n_px * num_frames > 100_000_000:
            raise ValueError(".spe file too large to load.")

        dt = np.dtype(_DTYPES[dtype_code])
        raw = f.read(n_px * num_frames * dt.itemsize)
        if len(raw) < n_px * num_frames * dt.itemsize:
            raise ValueError("Truncated .spe file.")
        data = np.frombuffer(raw, dtype=dt).reshape(num_frames, ydim, xdim)

        meta = {"spe_version": round(float(version), 2), "frames": num_frames}

        # v3: XML footer holds the wavelength mapping (nm). Footer offset is a
        # 64-bit little-endian integer at header offset 678.
        axis = np.arange(xdim, dtype=np.float64)
        axis_unit = "pixel"
        if version >= 3.0:
            try:
                footer_offset = struct.unpack_from("<Q", header, 678)[0]
                if footer_offset > _HEADER_LEN:
                    f.seek(footer_offset)
                    xml_text = f.read().decode("utf-8", errors="replace")
                    wl = _wavelengths_from_footer(xml_text, xdim)
                    if wl is not None:
                        axis = wl
                        axis_unit = "nm"
                        laser = _laser_from_footer(xml_text)
                        if laser:
                            meta["laser_wavelength_nm"] = laser
            except Exception:  # noqa: BLE001 — calibration is best-effort
                pass
        meta["axis_unit"] = axis_unit

    # Flatten rows: each (frame, row) is one spectrum.
    frames_2d = data.reshape(num_frames * ydim, xdim).astype(np.float64)
    return axis, frames_2d, meta


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _wavelengths_from_footer(xml_text: str, xdim: int):
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if _localname(el.tag) == "wavelength" and el.text:
            try:
                vals = np.asarray([float(v) for v in el.text.split(",")], dtype=np.float64)
            except ValueError:
                continue
            if len(vals) == xdim:
                return vals
    return None


def _laser_from_footer(xml_text: str):
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter():
        if "laserline" in _localname(el.tag) and el.text:
            try:
                return float(el.text)
            except ValueError:
                continue
        laser_attr = next((v for k, v in el.attrib.items() if "laser" in k.lower()), None)
        if laser_attr:
            try:
                return float(laser_attr)
            except ValueError:
                continue
    return None
