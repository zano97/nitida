"""Binary / vendor Raman file ingestion.

Sits IN FRONT of the legacy text parsers (io_utils/file_loader.py) — never
replaces them. `try_load(path, filename)` sniffs magic bytes (extension as
tiebreaker); if the file is not a recognized binary/vendor format it returns
None and the caller falls back to the existing text pipeline, so every flow
that worked before this module existed is untouched.

Every reader converges into `_normalize(...)`, which produces the app's
canonical long DataFrame ['x','y','Raman_shift','Intensity'] + data_mode
("map" | "single" | "collection"), enforcing the invariants downstream code
assumes (see routes_data.get_spectrum_from_point and core/map_analysis.pivot):
  - map coordinates are integer PIXEL indices (like the Leuven parser): exact
    float equality for groupby, pivot-safe, and immune to the atol=0.5
    point-matcher merging sub-µm stage steps;
  - duplicate (x, y) pairs are impossible by construction (dup positions
    become a "collection");
  - non-finite samples are dropped (the fitting stack cannot digest NaN);
  - Intensity/coords are float32, the shift axis stays float64;
  - a row-count guard refuses to materialise maps that would explode the
    long format into RAM-killing sizes.

Licenses: every reader used here is MIT/BSD (renishawWiRE, brukeropus,
spc_io, jcamp, h5py, scipy) or vendored MIT code (io_utils/vendored/*). The
WITec .mat layout handling is ported from RamanSPy (BSD-3-Clause, Copyright
(c) 2023 Dimitar Georgiev) load.witec().
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Hard ceiling for the long-format explosion: n_spectra × n_points. 60M rows
# ≈ 1.4 GB as float32 columns — already generous for weak customer machines.
MAX_LONG_ROWS = 60_000_000

LoadResult = Tuple[pd.DataFrame, str, str, dict]  # (df, data_mode, label, meta)


class UnsupportedBinaryFormat(ValueError):
    """Recognized as binary, but we can't parse it — carries a user-facing hint."""


# ---------------------------------------------------------------------------
# Capabilities (lazy imports — mirrors the MVA optional_deps pattern)
# ---------------------------------------------------------------------------

def capabilities() -> dict:
    caps = {}
    for key, mod in (
        ("wdf", "renishawWiRE"),
        ("opus", "brukeropus"),
        ("spc", "spc_io"),
        ("jcamp", "jcamp"),
        ("hdf5", "h5py"),
        ("mat", "scipy.io"),
    ):
        try:
            __import__(mod)
            caps[key] = True
        except Exception:  # noqa: BLE001
            caps[key] = False
    # Vendored readers are always present.
    caps.update({"spa": True, "ngs": True, "spe": True, "npy": True})
    return caps


# ---------------------------------------------------------------------------
# Sniffing
# ---------------------------------------------------------------------------

def _ext(filename: Optional[str]) -> str:
    import os
    return os.path.splitext(filename or "")[1].lower()


def _is_numeric_ext(filename: Optional[str]) -> bool:
    """OPUS files use numbered extensions: sample.0, sample.1, …"""
    import re
    return bool(re.search(r"\.\d+$", filename or ""))


def sniff_format(path: str, filename: Optional[str] = None) -> Optional[str]:
    """Return a format key, or None → not ours (fall back to the text pipeline)."""
    name = filename or path
    ext = _ext(name)
    try:
        with open(path, "rb") as f:
            head = f.read(512)
    except OSError:
        return None
    if not head:
        return None

    if head.startswith(b"WDF1"):
        return "wdf"
    if head.startswith(b"#WXD"):
        return "wxd"
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return "mat73" if ext == ".mat" else "hdf5"
    if b"MATLAB 5.0 MAT-file" in head[:116]:
        return "mat"
    if head.startswith(b"\x93NUMPY"):
        return "npy"
    if head.startswith(b"PK\x03\x04") and ext == ".npz":
        return "npz"
    if head.startswith(b"\n\n\xfe\xfe"):  # Bruker OPUS magic
        return "opus"
    if head[:10].lower() == b"ngsnextgen" or ext == ".ngs":
        return "ngs"
    if ext == ".spc" and len(head) > 1 and head[1] in (0x4B, 0x4C, 0x4D):
        return "spc"
    if ext == ".spa":
        return "spa"
    if ext == ".spe":
        return "spe"
    if ext in (".jdx", ".dx"):
        return "jcamp"
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"##TITLE"):
        return "jcamp"
    if ext in (".h5", ".hdf5", ".nxs"):
        return "hdf5"
    if ext == ".xml" and stripped.startswith(b"<"):
        return "xml"
    if ext in (".wxd", ".wxc"):
        return "wxd"
    if _is_numeric_ext(name):
        return "opus"
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def try_load(path: str, filename: Optional[str] = None) -> Optional[LoadResult]:
    """Load a binary/vendor file, or return None if it's not one.

    Raises ValueError (with a user-actionable message) when the file IS a
    recognized vendor format but cannot be parsed.
    """
    kind = sniff_format(path, filename)
    if kind is None:
        return None
    loader = _LOADERS[kind]
    try:
        return loader(path)
    except (UnsupportedBinaryFormat, ValueError):
        raise
    except ImportError as e:
        raise ValueError(f"Reader for this format is not available in this build: {e}") from e
    except Exception as e:  # normalize reader crashes into a clean 400
        raise ValueError(f"Could not parse {kind.upper()} file: {e}") from e


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

def _nm_to_cm1(axis_nm: np.ndarray, laser_nm: float) -> np.ndarray:
    return 1e7 / float(laser_nm) - 1e7 / axis_nm


def _guard_rows(n_spectra: int, n_points: int) -> None:
    if n_spectra * n_points > MAX_LONG_ROWS:
        raise ValueError(
            f"Map too large: {n_spectra} spectra × {n_points} points "
            f"= {n_spectra * n_points:,} rows. Use the Downsample option "
            f"(Advanced) or crop/export a smaller region."
        )


def _finite_frame(x, y, shift, intensity) -> pd.DataFrame:
    df = pd.DataFrame({
        "x": np.asarray(x, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "Raman_shift": np.asarray(shift, dtype=np.float64),
        "Intensity": np.asarray(intensity, dtype=np.float32),
    })
    mask = np.isfinite(df["Raman_shift"].to_numpy()) & np.isfinite(df["Intensity"].to_numpy())
    if not mask.all():
        df = df[mask].reset_index(drop=True)
    if df.empty:
        raise ValueError("File parsed but contained no finite data points.")
    return df


def _normalize_single(shift: np.ndarray, intensity: np.ndarray, label: str, meta: dict) -> LoadResult:
    shift = np.asarray(shift, dtype=np.float64).ravel()
    intensity = np.asarray(intensity, dtype=np.float64).ravel()
    n = min(len(shift), len(intensity))
    if n < 2:
        raise ValueError("File parsed but contained fewer than 2 data points.")
    df = _finite_frame(np.zeros(n), np.zeros(n), shift[:n], intensity[:n])
    return df, "single", label, meta


def _normalize_collection(shift: np.ndarray, spectra: np.ndarray, label: str, meta: dict) -> LoadResult:
    """spectra: (m, n) — one row per spectrum, shared axis."""
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    shift = np.asarray(shift, dtype=np.float64).ravel()
    m, n = spectra.shape
    if n != len(shift):
        raise ValueError(f"Axis length {len(shift)} does not match spectra width {n}.")
    if m == 1:
        return _normalize_single(shift, spectra[0], label, meta)
    _guard_rows(m, n)
    df = _finite_frame(
        np.repeat(np.arange(m, dtype=np.float64), n),
        np.zeros(m * n),
        np.tile(shift, m),
        spectra.ravel(),
    )
    return df, "collection", label, meta


def _normalize_map(shift: np.ndarray, cube: np.ndarray, label: str, meta: dict) -> LoadResult:
    """cube: (h, w, n) — pixel-grid map, shared axis. Coordinates = pixel indices."""
    cube = np.asarray(cube, dtype=np.float64)
    shift = np.asarray(shift, dtype=np.float64).ravel()
    h, w, n = cube.shape
    if n != len(shift):
        raise ValueError(f"Axis length {len(shift)} does not match cube depth {n}.")
    if h == 1 and w == 1:
        return _normalize_single(shift, cube[0, 0], label, meta)
    if h == 1 or w == 1:
        return _normalize_collection(shift, cube.reshape(h * w, n), label, meta)
    _guard_rows(h * w, n)
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    df = _finite_frame(
        np.repeat(xs.ravel(), n),
        np.repeat(ys.ravel(), n),
        np.tile(shift, h * w),
        cube.reshape(h * w, n).ravel(),
    )
    return df, "map", label, meta


def _cluster_axis(vals: np.ndarray):
    """Map noisy stage positions to integer grid indices by gap-clustering.

    Sorted unique values whose gap is below span×1e-4 are one grid line
    (jitter); larger gaps start the next line. Returns (indices, centers).
    """
    vals = np.asarray(vals, dtype=np.float64).ravel()
    u = np.sort(np.unique(vals))
    if len(u) == 1:
        return np.zeros(len(vals)), [float(u[0])]
    span = float(u[-1] - u[0])
    thr = max(span * 1e-4, 1e-12)
    centers = []
    bounds = []  # cluster upper edges for np.searchsorted
    prev = u[0]
    cluster_vals = [u[0]]
    for v in u[1:]:
        if v - prev > thr:
            centers.append(float(np.mean(cluster_vals)))
            bounds.append((prev + v) / 2.0)
            cluster_vals = []
        cluster_vals.append(v)
        prev = v
    centers.append(float(np.mean(cluster_vals)))
    idx = np.searchsorted(np.asarray(bounds), vals).astype(np.float64)
    return idx, centers


def _normalize_positions(shift: np.ndarray, spectra: np.ndarray,
                         xpos: np.ndarray, ypos: np.ndarray,
                         label: str, meta: dict) -> LoadResult:
    """spectra: (m, n) with per-spectrum stage positions → snap to pixel grid.

    Rank-based snapping: unique sorted stage values become pixel indices, so
    jittered floats (12.4999/12.5001) and sub-µm steps can never corrupt the
    pivot or collide with the frontend's 0.5-tolerance point matcher. If
    positions do not form a unique grid (Z-stacks, time series, repeated
    points) the data degrades gracefully to a collection.
    """
    spectra = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    xpos = np.asarray(xpos, dtype=np.float64).ravel()
    ypos = np.asarray(ypos, dtype=np.float64).ravel()
    m = spectra.shape[0]
    if len(xpos) != m or len(ypos) != m:
        return _normalize_collection(shift, spectra, label, meta)

    # Snap each axis by gap-clustering: stage jitter (12.4999 vs 12.5001) is
    # tiny relative to the axis span, real grid steps are not. Rounding alone
    # cannot merge values that straddle a rounding boundary — clustering can.
    xi, x_centers = _cluster_axis(xpos)
    yi, y_centers = _cluster_axis(ypos)

    pairs = set(zip(xi.tolist(), yi.tolist()))
    if len(pairs) != m:
        # duplicate positions → not a clean 2D grid
        return _normalize_collection(shift, spectra, label + " (duplicate positions → collection)", meta)

    n = spectra.shape[1]
    shift = np.asarray(shift, dtype=np.float64).ravel()
    if n != len(shift):
        raise ValueError(f"Axis length {len(shift)} does not match spectra width {n}.")
    if len(x_centers) == 1 or len(y_centers) == 1:
        return _normalize_collection(shift, spectra, label, meta)
    _guard_rows(m, n)
    meta = {**meta, "x_positions_um": [float(v) for v in x_centers][:512],
            "y_positions_um": [float(v) for v in y_centers][:512]}
    df = _finite_frame(
        np.repeat(xi, n),
        np.repeat(yi, n),
        np.tile(shift, m),
        spectra.ravel(),
    )
    return df, "map", label, meta


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

def _validate_wdf_blocks(path: str) -> None:
    """Cheap structural scan BEFORE handing the file to WDFReader.

    A corrupt/truncated .wdf whose block headers contain a zero size sends
    renishawWiRE's block walker into an infinite loop (the offset never
    advances), hanging the upload thread forever. WDF blocks are
    [4s magic][u32 uid][u64 size(includes header)] — walk them and reject
    anything that cannot terminate.
    """
    import os
    import struct

    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        offset = 0
        guard = 0
        while offset < fsize:
            guard += 1
            if guard > 100_000:
                raise ValueError("Corrupt WDF file (unreasonable block count).")
            f.seek(offset)
            hdr = f.read(16)
            if len(hdr) < 16:
                break
            size = struct.unpack("<Q", hdr[8:16])[0]
            if size < 16 or offset + size > fsize:
                raise ValueError("Corrupt WDF file (invalid block structure).")
            offset += size


def _load_wdf(path: str) -> LoadResult:
    from renishawWiRE import WDFReader

    _validate_wdf_blocks(path)
    r = WDFReader(path)
    shift = np.asarray(r.xdata, dtype=np.float64)
    spectra = np.asarray(r.spectra, dtype=np.float64)
    meta = {
        "laser_wavelength_nm": getattr(r, "laser_length", None),
        "accumulations": getattr(r, "accumulation_count", None),
        "spectral_unit": str(getattr(getattr(r, "spectral_unit", None), "name", "")),
        "software": f"{getattr(r, 'application_name', '')} {getattr(r, 'application_version', '')}".strip(),
    }
    # Convert a wavelength axis to Raman shift when the laser line is known.
    unit = str(getattr(getattr(r, "xlist_unit", None), "name", "")).lower()
    if "nanomet" in unit or unit == "nm":
        laser = meta.get("laser_wavelength_nm")
        if laser:
            shift = _nm_to_cm1(shift, laser)

    label = "Renishaw WDF"
    if spectra.ndim == 1:
        return _normalize_single(shift, spectra, label, meta)
    if spectra.ndim == 2:
        xpos = getattr(r, "xpos", None)
        ypos = getattr(r, "ypos", None)
        if xpos is not None and ypos is not None and len(np.ravel(xpos)) == spectra.shape[0]:
            return _normalize_positions(shift, spectra, np.ravel(xpos), np.ravel(ypos),
                                        label + " map", meta)
        return _normalize_collection(shift, spectra, label + " series", meta)
    if spectra.ndim == 3:
        return _normalize_map(shift, spectra, label + " map", meta)
    raise ValueError(f"Unsupported WDF spectra shape: {spectra.shape}")


def _load_opus(path: str) -> LoadResult:
    from brukeropus import read_opus

    f = read_opus(path)
    if not getattr(f, "is_opus", True):
        raise ValueError("Not a valid OPUS file.")
    # Use the file's own data-key list; prefer Raman ('ra'), then
    # single-channel sample spectra, then absorbance/transmittance.
    keys = list(getattr(f, "data_keys", None) or [])
    priority = ["ra", "sm", "rsm", "a", "ab", "t", "r", "sc"]
    keys.sort(key=lambda k: priority.index(k) if k in priority else len(priority))
    for key in keys or priority:
        d = getattr(f, key, None)
        if d is not None and getattr(d, "y", None) is not None:
            shift = np.asarray(d.x, dtype=np.float64)
            intensity = np.asarray(d.y, dtype=np.float64)
            meta = {"opus_block": key}
            laser = None
            params = getattr(f, "params", None)
            if params is not None:
                laser = getattr(params, "rlw", None) or getattr(params, "lwn", None)
                if laser:
                    meta["laser_info"] = float(laser)
            return _normalize_single(shift, intensity, "Bruker OPUS", meta)
    raise ValueError("No spectral data block found in OPUS file.")


def _load_spc(path: str) -> LoadResult:
    from spc_io import SPC

    with open(path, "rb") as fh:
        spc = SPC.from_bytes_io(fh)
    subs = list(spc)
    if not subs:
        raise ValueError("SPC file contains no sub-spectra.")
    if len(subs) == 1:
        return _normalize_single(np.asarray(subs[0].xarray, dtype=np.float64),
                                 np.asarray(subs[0].yarray, dtype=np.float64),
                                 "Thermo GRAMS SPC", {})
    # Multifile: shared axis → collection; ragged axes → interpolate onto first.
    x0 = np.asarray(subs[0].xarray, dtype=np.float64)
    rows = []
    for s in subs:
        xi = np.asarray(s.xarray, dtype=np.float64)
        yi = np.asarray(s.yarray, dtype=np.float64)
        if len(xi) == len(x0) and np.allclose(xi, x0):
            rows.append(yi)
        else:
            order = np.argsort(xi)
            rows.append(np.interp(x0, xi[order], yi[order]))
    return _normalize_collection(x0, np.vstack(rows), f"Thermo GRAMS SPC ({len(subs)} subs)", {})


def _load_jcamp(path: str) -> LoadResult:
    from jcamp import jcamp_readfile

    d = jcamp_readfile(path)
    blocks = d.get("children") or [d]
    spectra, x0 = [], None
    for b in blocks:
        if "x" not in b or "y" not in b:
            continue
        xi = np.asarray(b["x"], dtype=np.float64)
        yi = np.asarray(b["y"], dtype=np.float64)
        if x0 is None:
            x0 = xi
            spectra.append(yi)
        elif len(xi) == len(x0) and np.allclose(xi, x0):
            spectra.append(yi)
        else:
            order = np.argsort(xi)
            spectra.append(np.interp(x0, xi[order], yi[order]))
    if x0 is None:
        raise ValueError("No XYDATA found in JCAMP-DX file.")
    meta = {k: str(d[k]) for k in ("title", "origin", "owner") if k in d}
    if len(spectra) == 1:
        return _normalize_single(x0, spectra[0], "JCAMP-DX", meta)
    return _normalize_collection(x0, np.vstack(spectra), f"JCAMP-DX ({len(spectra)} blocks)", meta)


def _load_ngs(path: str) -> LoadResult:
    from io_utils.vendored.ramanchada2_readers import read_ngs

    x, y, meta = read_ngs(path)
    return _normalize_single(x, y, "Horiba LabSpec NGS", dict(meta))


def _load_spa(path: str) -> LoadResult:
    from io_utils.vendored.ramanchada2_readers import read_spa

    x, y, meta = read_spa(path)
    return _normalize_single(x, y, "Thermo Nicolet SPA", dict(meta))


def _load_spe(path: str) -> LoadResult:
    from io_utils.vendored.spe_reader import read_spe

    axis, frames, meta = read_spe(path)
    label = "Princeton SPE"
    if meta.get("axis_unit") == "nm":
        laser = meta.get("laser_wavelength_nm")
        if laser:
            axis = _nm_to_cm1(axis, laser)
            label += " (nm → cm⁻¹)"
        else:
            label += " (axis in nm — laser line unknown)"
    elif meta.get("axis_unit") == "pixel":
        label += " (pixel axis — no wavelength calibration)"
    if frames.shape[0] == 1:
        return _normalize_single(axis, frames[0], label, meta)
    return _normalize_collection(axis, frames, label, meta)


def _load_npy(path: str) -> LoadResult:
    arr = np.load(path, allow_pickle=False)
    return _array_to_result(arr, "NumPy array", {})


def _load_npz(path: str) -> LoadResult:
    z = np.load(path, allow_pickle=False)
    keys = list(z.keys())
    axis = None
    for k in keys:
        if k.lower() in ("wavenumber", "wavenumbers", "raman_shift", "shift", "x", "axis"):
            a = z[k]
            if a.ndim == 1:
                axis = np.asarray(a, dtype=np.float64)
                break
    data_key = next(
        (k for k in keys if k.lower() in ("intensity", "intensities", "spectra", "data", "y")),
        None,
    )
    if data_key is None:
        # largest array wins
        data_key = max(keys, key=lambda k: z[k].size)
    arr = z[data_key]
    if axis is not None:
        arr2 = np.atleast_2d(np.asarray(arr, dtype=np.float64))
        if arr2.shape[-1] != len(axis) and arr2.T.shape[-1] == len(axis):
            arr2 = arr2.T
        if arr2.shape[0] == 1:
            return _normalize_single(axis, arr2[0], "NumPy archive", {})
        return _normalize_collection(axis, arr2, "NumPy archive", {})
    return _array_to_result(arr, "NumPy archive", {})


def _array_to_result(arr: np.ndarray, label: str, meta: dict) -> LoadResult:
    """Interpret a bare numeric array the same way the text parsers would."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        raise ValueError("1D array has no axis — save as (n, 2) [shift, intensity].")
    if arr.ndim == 2:
        r, c = arr.shape
        if c == 2:  # columns: shift, intensity
            return _normalize_single(arr[:, 0], arr[:, 1], label, meta)
        if r == 2:  # rows: shift / intensity
            return _normalize_single(arr[0], arr[1], label, meta)
        if c == 4:  # x, y, shift, intensity long format
            df = _finite_frame(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
            mode = "map" if df.groupby(["x", "y"]).ngroups > 1 else "single"
            return df, mode, label + " (long XYI)", meta
        # (m, n) matrix: first row monotonic → axis + spectra rows
        first = arr[0]
        if np.all(np.diff(first) > 0) or np.all(np.diff(first) < 0):
            return _normalize_collection(first, arr[1:], label + " (matrix)", meta)
        raise ValueError(f"Ambiguous 2D array shape {arr.shape} — save with an explicit axis row.")
    if arr.ndim == 3:
        h, w, n = arr.shape
        return _normalize_map(np.arange(n, dtype=np.float64), arr, label + " (cube, pixel axis)", meta)
    raise ValueError(f"Unsupported array ndim: {arr.ndim}")


# ---- MATLAB ----------------------------------------------------------------

def _mat_to_result(matdict: dict, label: str) -> LoadResult:
    """WITec Suite export first (ported from RamanSPy load.witec, BSD-3),
    then a generic key heuristic."""
    def find(d, key):
        for k, v in d.items():
            if k == key:
                return v
            if isinstance(v, dict):
                r = find(v, key)
                if r is not None:
                    return r
        return None

    axisscale = find(matdict, "axisscale")
    data = find(matdict, "data")
    if axisscale is not None and data is not None:
        try:
            ax_entry = axisscale[1]
            axis = np.asarray(ax_entry[0], dtype=np.float64).ravel()
            unit = str(ax_entry[1]) if len(ax_entry) > 1 else ""
            meta = {"axis_unit_raw": unit}
            data = np.asarray(data, dtype=np.float64)
            if unit and "1/cm" not in unit:
                meta["axis_note"] = f"axis unit '{unit}' loaded as-is"
            if data.ndim == 1:
                return _normalize_single(axis, data, "WITec export (.mat)", meta)
            imagesize = find(matdict, "imagesize")
            if imagesize is not None and np.size(imagesize) >= 2:
                w, h = int(np.ravel(imagesize)[0]), int(np.ravel(imagesize)[1])
                if w * h == data.shape[0]:
                    cube = data.reshape(h, w, -1)
                    return _normalize_map(axis, cube, "WITec export map (.mat)", meta)
            return _normalize_collection(axis, data, "WITec export (.mat)", meta)
        except (IndexError, TypeError, ValueError):
            pass  # fall through to the generic heuristic

    # Generic: look for an axis vector + a data matrix
    numeric = {k: np.asarray(v) for k, v in matdict.items()
               if not k.startswith("__") and isinstance(v, np.ndarray) and v.size > 1
               and np.issubdtype(np.asarray(v).dtype, np.number)}
    if not numeric:
        raise ValueError("No numeric arrays found in .mat file.")
    axis = None
    for k, v in numeric.items():
        if k.lower() in ("wavenumber", "wavenumbers", "raman_shift", "ramanshift", "shift", "x", "axis", "wn"):
            if v.ndim == 1 or 1 in v.shape:
                axis = np.asarray(v, dtype=np.float64).ravel()
                break
    data_key = max(numeric, key=lambda k: numeric[k].size)
    arr = np.asarray(numeric[data_key], dtype=np.float64)
    if axis is not None and arr is not None and axis.size > 1:
        arr2 = np.atleast_2d(arr)
        if arr2.shape[-1] != len(axis) and arr2.T.shape[-1] == len(axis):
            arr2 = arr2.T
        if arr2.shape[-1] == len(axis):
            if arr2.shape[0] == 1:
                return _normalize_single(axis, arr2[0], label, {})
            return _normalize_collection(axis, arr2, label, {})
    return _array_to_result(arr, label, {})


def _load_mat(path: str) -> LoadResult:
    import scipy.io as spio

    try:
        raw = spio.loadmat(path, struct_as_record=False, squeeze_me=True)
    except NotImplementedError:  # v7.3 = HDF5
        return _load_mat73(path)

    def todict(obj):
        if isinstance(obj, spio.matlab.mat_struct):
            return {f: todict(getattr(obj, f)) for f in obj._fieldnames}
        if isinstance(obj, np.ndarray) and obj.dtype == object:
            return [todict(o) for o in obj.ravel()]
        return obj

    matdict = {k: todict(v) for k, v in raw.items() if not k.startswith("__")}
    return _mat_to_result(matdict, "MATLAB .mat")


def _load_mat73(path: str) -> LoadResult:
    import h5py

    matdict = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.size > 1:
                try:
                    matdict[name.split("/")[-1]] = np.asarray(obj[()])
                except Exception:  # noqa: BLE001
                    pass
        f.visititems(visit)
    if not matdict:
        raise ValueError("No numeric datasets found in .mat (v7.3) file.")
    return _mat_to_result(matdict, "MATLAB .mat v7.3")


# ---- HDF5 / NeXus ----------------------------------------------------------

_AXIS_NAMES = ("raman_shift", "ramanshift", "wavenumber", "wavenumbers", "shift", "wn", "x", "axis", "energy")


def _load_hdf5(path: str) -> LoadResult:
    import h5py

    with h5py.File(path, "r") as f:
        # 1) NeXus NXdata: group attrs declare signal + axes.
        result = _try_nexus(f)
        if result is not None:
            return result
        # 2) Generic: largest float dataset + a matching 1D axis.
        datasets = []

        def _collect(name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append((name, obj))

        f.visititems(_collect)
        numeric = [(n, d) for n, d in datasets
                   if d.dtype.kind in "fiu" and d.ndim in (1, 2, 3) and d.size > 1]
        if not numeric:
            raise ValueError("No numeric datasets found in HDF5 file.")
        name, dset = max(numeric, key=lambda t: t[1].size)
        arr = np.asarray(dset[()], dtype=np.float64)
        n_last = arr.shape[-1]
        axis = None
        # prefer datasets whose NAME says axis; fall back to any 1D of length n_last
        for cand_name, cand in numeric:
            base = cand_name.split("/")[-1].lower()
            if cand.ndim == 1 and cand.shape[0] == n_last and base in _AXIS_NAMES:
                axis = np.asarray(cand[()], dtype=np.float64)
                break
        if axis is None:
            for cand_name, cand in numeric:
                if cand_name != name and cand.ndim == 1 and cand.shape[0] == n_last:
                    a = np.asarray(cand[()], dtype=np.float64)
                    d = np.diff(a)
                    if np.all(d > 0) or np.all(d < 0):
                        axis = a
                        break
        if axis is None:
            axis = np.arange(n_last, dtype=np.float64)
        label = f"HDF5 ({name.split('/')[-1]})"
        if arr.ndim == 1:
            return _normalize_single(axis, arr, label, {})
        if arr.ndim == 2:
            return _normalize_collection(axis, arr, label, {})
        return _normalize_map(axis, arr, label, {})


def _try_nexus(f) -> Optional[LoadResult]:
    import h5py

    def as_str(v):
        return v.decode() if isinstance(v, bytes) else str(v)

    found = []
    def visit(name, obj):
        if isinstance(obj, h5py.Group):
            nx = obj.attrs.get("NX_class")
            if nx is not None and as_str(nx) == "NXdata" and "signal" in obj.attrs:
                found.append(obj)
    f.visititems(visit)
    for g in found:
        try:
            signal = g[as_str(g.attrs["signal"])]
            arr = np.asarray(signal[()], dtype=np.float64)
            axes_attr = g.attrs.get("axes")
            axis = None
            if axes_attr is not None:
                axes_names = [as_str(a) for a in np.atleast_1d(axes_attr)]
                spectral = axes_names[-1]
                if spectral in g:
                    axis = np.asarray(g[spectral][()], dtype=np.float64).ravel()
            if axis is None or len(axis) != arr.shape[-1]:
                axis = np.arange(arr.shape[-1], dtype=np.float64)
            label = "NeXus NXdata"
            if arr.ndim == 1:
                return _normalize_single(axis, arr, label, {})
            if arr.ndim == 2:
                return _normalize_collection(axis, arr, label, {})
            if arr.ndim == 3:
                return _normalize_map(axis, arr, label, {})
        except Exception:  # noqa: BLE001 — try the next NXdata group
            continue
    return None


# ---- Horiba / generic XML (best-effort) ------------------------------------

def _load_xml(path: str) -> LoadResult:
    """Conservative spectral-XML salvage (e.g. LabSpec .xml exports).

    Looks for two same-length float arrays (one monotonic → the axis). Raises
    with an actionable hint when the structure isn't recognizably spectral.
    """
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(path)
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML: {e}") from e

    arrays = []
    for el in tree.getroot().iter():
        text = (el.text or "").strip()
        if len(text) < 16:
            continue
        for sep in (None, ",", ";"):
            parts = text.split(sep) if sep else text.split()
            if len(parts) < 8:
                continue
            try:
                vals = np.asarray([float(p.replace(",", ".")) if sep != "," else float(p)
                                   for p in parts], dtype=np.float64)
            except ValueError:
                continue
            arrays.append(vals)
            break
    # pair a monotonic axis with a same-length intensity array
    for i, a in enumerate(arrays):
        d = np.diff(a)
        if len(a) >= 8 and (np.all(d > 0) or np.all(d < 0)):
            for j, b in enumerate(arrays):
                if j != i and len(b) == len(a):
                    return _normalize_single(a, b, "XML spectrum", {})
    raise ValueError(
        "XML structure not recognized as a spectrum. For Horiba LabSpec native "
        "files, export as .txt (or .ngs) from LabSpec and load that instead."
    )


def _load_wxd(path: str) -> LoadResult:
    """Renishaw WiRE 2/3 .wxd — in-house clean-room reader.

    Reverse-engineered from a real instrument map and validated value-by-value
    (8.4M points) against WiRE's own .txt export of the same dataset. See
    io_utils/vendored/wxd_reader.py for the format description.
    """
    from io_utils.vendored.wxd_reader import read_wxd, WxdError

    try:
        axis, spectra, xpos, ypos, meta = read_wxd(path)
    except WxdError as e:
        raise UnsupportedBinaryFormat(
            f"{e} Se il file non viene letto: in WiRE usa il Batch File "
            f"Converter per convertirlo in .wdf, oppure esporta come .txt."
        ) from e
    label = "Renishaw WXD (WiRE 2/3)"
    m = spectra.shape[0]
    if m == 1:
        return _normalize_single(axis, spectra[0], label, meta)
    if xpos is not None and ypos is not None:
        return _normalize_positions(axis, spectra, xpos, ypos, label + " map", meta)
    return _normalize_collection(axis, spectra, label + " series", meta)


_LOADERS = {
    "wdf": _load_wdf,
    "wxd": _load_wxd,
    "opus": _load_opus,
    "spc": _load_spc,
    "jcamp": _load_jcamp,
    "ngs": _load_ngs,
    "spa": _load_spa,
    "spe": _load_spe,
    "npy": _load_npy,
    "npz": _load_npz,
    "mat": _load_mat,
    "mat73": _load_mat73,
    "hdf5": _load_hdf5,
    "xml": _load_xml,
}
