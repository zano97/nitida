"""Thermo Nicolet .spa and Horiba LabSpec .ngs binary readers.

Adapted from ramanchada2 (MIT License, Copyright (c) 2021-2024 CHARISMA H2020
project) — src/ramanchada2/io/experimental/rc1_parser/binary_readers.py.
Changes from upstream: prints removed, hard failures raise ValueError instead
of returning None, and metadata parsing is wrapped so a malformed parameter
block never kills an otherwise-readable spectrum.
"""

import struct

import numpy as np


def read_spa(filename: str, flip: bool = True):
    """Read axis + spectrum from a Thermo Nicolet/OMNIC ``.spa`` file.

    Returns ``(x, y, meta)`` where x is the wavenumber axis (cm⁻¹).
    """
    with open(filename, "rb") as f:
        # the data offset is saved at offset 386
        f.seek(386, 0)
        offset = struct.unpack("i", f.read(4))[0]
        # the number of data points is saved at offset 564
        f.seek(564, 0)
        n = struct.unpack("i", f.read(4))[0]
        if n <= 0 or n > 10_000_000:
            raise ValueError("Not a readable .spa file (bad point count).")
        # the max and min wavenumbers are saved at 576 and 580 respectively
        f.seek(576, 0)
        w_max = struct.unpack("f", f.read(4))[0]
        w_min = struct.unpack("f", f.read(4))[0]
        k = np.linspace(w_min, w_max, n)
        f.seek(offset, 0)
        raw = f.read(4 * n)
        if len(raw) < 4 * n:
            raise ValueError("Truncated .spa file.")
        spec = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        if flip:
            spec = np.flip(spec)
        # set corrupt counts to zero
        spec = np.where(spec > 1e5, 0.0, spec)
    return k, spec, {}


def _read_4byte_datablock(f, length, skip=8):
    f.seek(skip, 1)
    raw = f.read(4 * length)
    if len(raw) < 4 * length:
        raise ValueError("Truncated .ngs data block.")
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def _read_bytestring(f):
    ll = int.from_bytes(f.read(1), "big")
    return f.read(ll).decode("iso-8859-1")


def read_ngs(file: str):
    """Read a Horiba LabSpec ``.ngs`` (NextGen) spectrum.

    Returns ``(x, y, meta)``.
    """
    with open(file, "rb") as f:
        s = f.read(10)
        if s.decode("utf-8", errors="replace").lower() != "ngsnextgen":
            raise ValueError("Not a readable .ngs file (missing NGSNextGen header).")
        f.seek(18)
        ll = int.from_bytes(f.read(1), "big")
        if f.read(ll).decode("utf-8", errors="replace").lower() != "datamatrix":
            raise ValueError("Not a readable .ngs file (missing DataMatrix block).")
        f.seek(38)
        ll = int.from_bytes(f.read(1), "big")
        f.read(ll)  # embedded file name (unused)
        # Number of channels: 32-bit int, 16 bytes past the filename.
        f.seek(16, 1)
        n = struct.unpack("i", f.read(4))[0]
        if n <= 0 or n > 10_000_000:
            raise ValueError("Not a readable .ngs file (bad channel count).")
        # Data block starts 8 bytes past the channel count.
        y = _read_4byte_datablock(f, n, 8)
        # Parameter block: skip a rather complicated sequence of obsolete fields.
        f.seek(2, 1)
        ll = int.from_bytes(f.read(1), "big")
        if ll == 0:
            while ll == 0:
                ll = int.from_bytes(f.read(1), "big")
            f.seek(1, 1)
            ll = int.from_bytes(f.read(1), "big")
        f.seek(ll, 1)
        ll = int.from_bytes(f.read(1), "big")
        f.seek(ll, 1)
        f.seek(2, 1)
        ll = int.from_bytes(f.read(1), "big")
        f.seek(ll, 1)
        ll = int.from_bytes(f.read(1), "big")
        f.seek(ll, 1)
        f.seek(16, 1)
        start_x = struct.unpack("f", f.read(4))[0]
        end_x = struct.unpack("f", f.read(4))[0]
        if end_x == n:
            x = _read_4byte_datablock(f, n, 20)
        else:
            x = np.linspace(start_x, end_x, n)
        # Metadata is best-effort: never fail the load over it.
        try:
            meta = _read_ngs_meta(f)
        except Exception:  # noqa: BLE001
            meta = {}
    return x, y, meta


def _read_ngs_meta(f):
    """Scan forward for the ACQ parameter table (names/values/units)."""
    position = f.tell() + 1
    f.seek(position)
    abl = ""
    guard = 0
    while abl != "Table":
        guard += 1
        if guard > 200_000:
            return {}
        ll = int.from_bytes(f.read(1), "big")
        if ll == 5:
            f.seek(-1, 1)
            abl = _read_bytestring(f)
        else:
            position += 1
            f.seek(position)
    abl = ""
    position = f.tell()
    f.seek(position)
    guard = 0
    while abl != "Table":
        guard += 1
        if guard > 200_000:
            return {}
        ll = int.from_bytes(f.read(1), "big")
        if ll == 5:
            f.seek(-1, 1)
            abl = _read_bytestring(f)
            position = f.tell()
        else:
            position += 1
            f.seek(position)
    abl = _read_bytestring(f)
    meta = {}
    if abl.upper() == "ACQ":
        _read_bytestring(f)
        f.seek(4, 1)
        ll = int.from_bytes(f.read(1), "big")
        f.seek(1, 1)
        par_names = [_read_bytestring(f) for _ in range(ll)]
        f.seek(2, 1)
        _read_bytestring(f)
        _read_bytestring(f)
        f.seek(10, 1)
        ll = int.from_bytes(f.read(1), "big")
        f.seek(1, 1)
        par_values = [_read_bytestring(f) for _ in range(ll)]
        f.seek(2, 1)
        par_units = [_read_bytestring(f) for _ in range(ll)]
        par = [f"{name} [{unit}]" for name, unit in zip(par_names, par_units)]
        meta = dict(zip(par, par_values))
    return meta
