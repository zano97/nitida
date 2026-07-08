"""Renishaw WiRE 2/3 ``.wxd`` reader (clean-room, reverse-engineered).

No open-source reader existed for the old WiRE format (2026) — this one was
built in-house by structural analysis of a real instrument file, validated
value-by-value against WiRE's own ``.txt`` export of the same dataset.

Format summary (as reverse-engineered):
  - File magic: ``#WXD`` + zero-padded text header, then a serialized
    object store whose file *contents* are zlib streams.
  - Each spectrum is one stream:
      ``[u32 9][u32 0][u32 name_len]["DataListN" utf16][u16][GUID 16B]
      [u32 count][u32 0]`` then ``count`` × ``[u16 tag=5][f64 LE]`` values,
      then a property footer of ``[u32 name_len][utf16 name][u16 type]
      [payload]`` entries — including ``DataOriginValue0/1`` (the spectrum's
      stage Y/X position in µm), ``dataListLabelsN`` ("Counts"),
      ``ScanCompletionStatus`` — terminated by the ``C0 FF EE 01`` marker.
  - Bare tagged lists (``[u64 count]`` + tagged f64s) hold the shared
    spectral axis (length == points-per-spectrum, monotonic) and the map
    position lists (length == number of spectra).

Tag types observed: 5=f64, 3=i32, 7=f64 date, 8=utf16 string, 0x16=bool/u8.
"""

import re
import struct
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"#WXD"
_END_MARKER = b"\xc0\xff\xee\x01"
_ZLIB_HEAD = re.compile(b"\x78[\x01\x5e\x9c\xda]")


class WxdError(ValueError):
    pass


def _decompress_streams(data: bytes) -> List[bytes]:
    """All complete zlib streams in the container, in file order."""
    streams = []
    candidates = [m.start() for m in _ZLIB_HEAD.finditer(data)]
    i = 0
    while i < len(candidates):
        off = candidates[i]
        d = zlib.decompressobj()
        try:
            out = d.decompress(data[off:], 200_000_000)
            if d.eof:
                consumed = len(data) - off - len(d.unused_data)
                streams.append(out)
                end = off + consumed
                while i < len(candidates) and candidates[i] < end:
                    i += 1
                continue
        except zlib.error:
            pass
        i += 1
    return streams


_TAGGED_DT = np.dtype([("tag", "<u2"), ("val", "<f8")])  # itemsize 10, packed


def _read_tagged_f64(buf: bytes, start: int, count: int) -> Optional[np.ndarray]:
    """``count`` × [u16 tag=5][f64] starting at ``start``; None on mismatch."""
    need = start + count * 10
    if need > len(buf):
        return None
    rec = np.frombuffer(buf, dtype=_TAGGED_DT, count=count, offset=start)
    if not (rec["tag"] == 5).all():
        return None
    return rec["val"].astype(np.float64)


def _parse_footer_props(buf: bytes, start: int) -> Dict[str, object]:
    """[u32 name_len][utf16 name][u16 type][payload] entries until C0FFEE01."""
    props: Dict[str, object] = {}
    i = start
    while i + 4 <= len(buf):
        if buf[i:i + 4] == _END_MARKER:
            # C0FFEE01 is a section separator (it also OPENS the footer), not
            # only a terminator — skip it and keep parsing.
            i += 4
            continue
        try:
            name_len = struct.unpack_from("<I", buf, i)[0]
            if name_len == 0 or name_len > 512 or i + 4 + name_len + 2 > len(buf):
                i += 1
                continue
            name = buf[i + 4:i + 4 + name_len].decode("utf-16-le").rstrip("\x00")
            if not name.isprintable() or not name:
                i += 1
                continue
            j = i + 4 + name_len
            tag = struct.unpack_from("<H", buf, j)[0]
            j += 2
            if tag == 5 or tag == 7:  # f64 / date
                props[name] = struct.unpack_from("<d", buf, j)[0]
                j += 8
            elif tag == 3:  # i32
                props[name] = struct.unpack_from("<i", buf, j)[0]
                j += 4
            elif tag == 8:  # utf16 string (u32 byte-length prefixed)
                slen = struct.unpack_from("<I", buf, j)[0]
                j += 4
                if slen > 4096 or j + slen > len(buf):
                    i += 1
                    continue
                props[name] = buf[j:j + slen].decode("utf-16-le", errors="replace").rstrip("\x00")
                j += slen
            elif tag == 0x16:  # bool/u8
                props[name] = buf[j]
                j += 1
            else:
                i += 1
                continue
            i = j
        except (struct.error, UnicodeDecodeError):
            i += 1
    return props


_DATALIST_RE = re.compile(r"^DataList\d+$")


def _parse_spectrum_stream(out: bytes) -> Optional[Tuple[np.ndarray, Dict[str, object]]]:
    """(values, props) if the stream is a DataListN spectrum, else None."""
    if len(out) < 64 or struct.unpack_from("<I", out, 0)[0] != 9:
        return None
    name_len = struct.unpack_from("<I", out, 8)[0]
    if name_len == 0 or name_len > 128 or 12 + name_len > len(out):
        return None
    try:
        name = out[12:12 + name_len].decode("utf-16-le").rstrip("\x00")
    except UnicodeDecodeError:
        return None
    if not _DATALIST_RE.match(name):
        return None
    # [u16][GUID 16B][u32 count][u32 0] then tagged values
    p = 12 + name_len + 2 + 16
    if p + 8 > len(out):
        return None
    count = struct.unpack_from("<I", out, p)[0]
    if count == 0 or count > 10_000_000:
        return None
    vals = _read_tagged_f64(out, p + 8, count)
    if vals is None:
        return None
    props = _parse_footer_props(out, p + 8 + count * 10)
    return vals, props


def _parse_bare_list(out: bytes) -> Optional[np.ndarray]:
    """[u64 count] + tagged f64s (axis / position lists)."""
    if len(out) < 18:
        return None
    count = struct.unpack_from("<Q", out, 0)[0]
    if count == 0 or count > 50_000_000:
        return None
    if len(out) not in (8 + count * 10, 8 + count * 10 + 4):
        return None
    return _read_tagged_f64(out, 8, int(count))


def read_wxd(path: str):
    """Read a WiRE 2/3 .wxd file.

    Returns ``(axis, spectra_2d, xpos, ypos, meta)`` where spectra_2d is
    (n_spectra, n_points); xpos/ypos are None for single spectra.
    """
    with open(path, "rb") as f:
        data = f.read()
    if not data.startswith(MAGIC):
        raise WxdError("Not a WXD file (missing #WXD magic).")

    spectra: List[np.ndarray] = []
    origins: List[Tuple[Optional[float], Optional[float]]] = []
    bare: List[np.ndarray] = []
    meta: Dict[str, object] = {}

    for out in _decompress_streams(data):
        spec = _parse_spectrum_stream(out)
        if spec is not None:
            vals, props = spec
            spectra.append(vals)
            # DataOriginValue1 = stage X, DataOriginValue0 = stage Y (µm) —
            # validated against WiRE's own txt export of the same map.
            origins.append((props.get("DataOriginValue1"), props.get("DataOriginValue0")))
            if not meta and props:
                for k in ("ScanCompletionStatus", "OriginalDate", "ScanDuration(ms)"):
                    if k in props:
                        meta[k] = props[k]
            continue
        lst = _parse_bare_list(out)
        if lst is not None:
            bare.append(lst)

    if not spectra:
        raise WxdError("No spectra (DataList streams) found in WXD file.")

    counts = {len(s) for s in spectra}
    if len(counts) != 1:
        raise WxdError(f"Spectra with mixed lengths ({sorted(counts)}) are not supported.")
    n = counts.pop()
    spectra_2d = np.vstack(spectra)

    # Axis: a bare list of length n with monotonic values.
    axis = None
    for lst in bare:
        if len(lst) == n:
            d = np.diff(lst)
            if np.all(d > 0) or np.all(d < 0):
                axis = lst
                break
    if axis is None:
        raise WxdError("No spectral axis list found in WXD file.")

    xpos = ypos = None
    if len(spectra) > 1:
        xs = [o[0] for o in origins]
        ys = [o[1] for o in origins]
        if all(v is not None for v in xs) and all(v is not None for v in ys):
            xpos = np.asarray(xs, dtype=np.float64)
            ypos = np.asarray(ys, dtype=np.float64)

    meta["n_spectra"] = len(spectra)
    return axis, spectra_2d, xpos, ypos, meta
