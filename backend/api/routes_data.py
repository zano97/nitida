"""
Data management API routes: file upload, parsing, spectrum retrieval.
"""

import asyncio
import os
import tempfile
import numpy as np
import pandas as pd
from fastapi import APIRouter, Request, UploadFile, File, Form, HTTPException
from typing import Optional, Tuple

# 4 MB chunks keep RAM bounded during streaming uploads of multi-GB files.
UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024

from models.schemas import (
    LoadPathRequest, SpectrumRequest, SetSampleRequest,
    DataInfoResponse, SpectrumResponse,
)
from io_utils.file_loader import (
    process_standard_format, process_leuven_format, process_custom_format,
    process_frame_series, detect_format, normalize_frame_options,
    data_mode_from_coordinates,
)
from io_utils import binary_loader

router = APIRouter()


def _load_any(path: str, original_filename: str, data_format: str,
              max_lines: Optional[int], frame_layout: str = "auto",
              frame_map_width: Optional[int] = None):
    """Synchronous load helper — runs in a thread executor.

    Order: binary/vendor sniffing first (magic bytes + extension); if the file
    isn't a recognized vendor format, fall back to the legacy text pipeline
    unchanged. Returns (DataFrame, data_mode, format_label, metadata).

    ``frame_layout`` / ``frame_map_width`` are the user's layout override for
    coordinate-less "Frame N" series; every other file type ignores them.
    """
    fmt = str(data_format).lower()
    if fmt in ("auto", ""):
        result = binary_loader.try_load(path, original_filename)
        if result is not None:
            return result
    # Text pipeline (pre-existing behavior + the "Frame N" series export)
    file_content = _read_text_file(path)
    return _parse_file_content(
        file_content, data_format, max_lines, frame_layout, frame_map_width,
    )


def _parse_file_content(
    file_content: str, data_format: str, max_lines: Optional[int],
    frame_layout: str = "auto", frame_map_width: Optional[int] = None,
) -> Tuple[pd.DataFrame, str, str, dict]:
    """Synchronous parse helper — runs in a thread executor.

    Returns (DataFrame, data_mode, resolved_format, metadata) where data_mode
    is "map", "single", or "collection", and resolved_format is the concrete
    format used ("Standard", "Leuven", "Custom", or a descriptive
    "Renishaw frame series (…)" label) — useful when the caller asked for
    "Auto".
    """
    fmt = str(data_format).lower()
    if fmt in ("auto", ""):
        resolved = detect_format(file_content)
        fmt = resolved.lower()
    else:
        resolved = str(data_format)

    # data_mode is computed from the coordinates the parser actually produced,
    # never assumed: answering "map" for every text file drew a single
    # spectrum as one giant heatmap and left the Map step enabled on data
    # that has no grid. The vendor pipeline has always done it this way.
    if fmt == "leuven":
        df = process_leuven_format(file_content, max_lines)
        return df, data_mode_from_coordinates(df), "Leuven", {}
    if fmt.replace("_", "").replace("-", "").replace(" ", "") == "frameseries":
        # Coordinate-less "Frame N" export. Layout "auto": square count (from
        # 4x4) → map, else collection; "collection" / "map" (+ width) are the
        # user's override. Impossible requests raise an actionable ValueError.
        return process_frame_series(
            file_content, max_lines, layout=frame_layout, map_width=frame_map_width,
        )
    if fmt == "custom":
        df, mode = process_custom_format(file_content, max_lines)
        return df, mode, "Custom", {}
    df = process_standard_format(file_content, max_lines)
    return df, data_mode_from_coordinates(df), "Standard", {}


# Byte-order marks → codec. UTF-32 first: its LE mark starts with UTF-16's.
_BOM_CODECS = (
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe", "utf-16"),   # Excel "Unicode Text" (UTF-16 LE)
    (b"\xfe\xff", "utf-16"),
)


def _sniff_text_encoding(path: str) -> Optional[str]:
    """Codec announced by the file's byte-order mark, or None (no BOM)."""
    with open(path, 'rb') as f:
        head = f.read(4)
    for bom, codec in _BOM_CODECS:
        if head.startswith(bom):
            return codec
    return None


def _read_text_file(path: str) -> str:
    """Synchronous file read — runs in a thread executor.

    A byte-order mark decides the codec: a UTF-8 BOM decoded with a
    double-byte locale codec (GBK / Big5 / cp949 on Chinese / Korean Windows)
    swallows the first letter of the file (the third BOM byte pairs up with
    the "F" of "Frame 1" into one CJK character) and the format detection
    fails; UTF-16 (Excel "Unicode Text") is unreadable with any 8-bit codec. Files without a BOM are read exactly as before:
    locale codec, undecodable bytes replaced.
    """
    encoding = _sniff_text_encoding(path)
    with open(path, 'r', encoding=encoding, errors='replace') as f:
        return f.read()


def _clear_session(session) -> None:
    """Drop the dataset and every result derived from it.

    Used by /data/clear and by both load routes when a parse fails. A failed
    load used to leave the PREVIOUS file loaded: /data/info still answered
    loaded=true, every pipeline step stayed enabled, and the user went on
    fitting the old dataset with nothing but a red box on the Data page to
    say the new file had never arrived.
    """
    session.data = None
    session.data_format = "Standard"
    session.data_mode = "map"
    session.custom_sample_coords = None
    session.data_metadata = {}
    session.reset_processing()


def _frame_options(frame_layout, frame_map_width):
    """Validated ``(frame_layout, frame_map_width)`` or a clean HTTP 400."""
    try:
        return normalize_frame_options(frame_layout, frame_map_width)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def get_spectrum_from_point(data: pd.DataFrame, x, y) -> pd.DataFrame:
    """Get spectrum data for a specific point in the map.

    Pipeline:
      1. Resolve which columns hold x / y / Raman_shift (handles the three
         schemas we've seen in the wild: canonical names, case-variants,
         integer-indexed columns).
      2. Try a strict match with `np.isclose(atol=0.5)` — covers normal
         float drift from the frontend.
      3. If that returns empty, fall back to the nearest unique (x, y) pair
         by Euclidean distance. This saves us from spurious 404s on
         `/viz/fitted-spectrum-plot` after a refit when the frontend passes
         coordinates that drift slightly past the 0.5 tolerance (e.g. from
         Plotly's click-event on a continuous heatmap axis).

    Returns an empty DataFrame only when the data itself is unusable.
    """
    if data is None or data.empty:
        return pd.DataFrame()

    COORD_TOLERANCE = 0.5

    # ---- Step 1: figure out which columns hold coords + Raman shift ----
    xcol: object | None = None
    ycol: object | None = None
    scol: object | None = None
    rename_to_canonical: dict = {}

    required_cols = ['x', 'y', 'Raman_shift']
    if all(col in data.columns for col in required_cols):
        xcol, ycol, scol = 'x', 'y', 'Raman_shift'
    else:
        data_cols_lower = {str(col).lower(): col for col in data.columns}
        if all(req.lower() in data_cols_lower for req in required_cols):
            xcol = data_cols_lower['x']
            ycol = data_cols_lower['y']
            scol = data_cols_lower['raman_shift']
        else:
            cols = list(data.columns)
            if len(cols) >= 3:
                try:
                    first_three = cols[:3]
                    if (all(isinstance(c, int) for c in first_three)
                            and 0 in cols and 1 in cols and 2 in cols):
                        xcol, ycol, scol = 0, 1, 2
                        rename_to_canonical = {0: 'x', 1: 'y', 2: 'Raman_shift'}
                        if 3 in cols:
                            rename_to_canonical[3] = 'Intensity'
                except (KeyError, TypeError):
                    pass

    if xcol is None or ycol is None or scol is None:
        return pd.DataFrame()

    # ---- Step 2: strict match with 0.5 tolerance ----
    mask = (
        np.isclose(data[xcol], x, atol=COORD_TOLERANCE) &
        np.isclose(data[ycol], y, atol=COORD_TOLERANCE)
    )
    point_data = data[mask].sort_values(scol)

    # ---- Step 3: closest-pixel fallback if strict match is empty ----
    if point_data.empty:
        try:
            unique_pts = data[[xcol, ycol]].drop_duplicates()
            if unique_pts.empty:
                return pd.DataFrame()
            dx = unique_pts[xcol].to_numpy(dtype=float) - float(x)
            dy = unique_pts[ycol].to_numpy(dtype=float) - float(y)
            d2 = dx * dx + dy * dy
            idx = int(np.argmin(d2))
            nearest = unique_pts.iloc[idx]
            nx, ny = nearest[xcol], nearest[ycol]
            print(
                f"[get_spectrum_from_point] strict lookup ({x}, {y}) empty — "
                f"using nearest ({nx}, {ny}), dist={float(np.sqrt(d2[idx])):.3f}",
                flush=True,
            )
            point_data = data[
                (data[xcol] == nx) & (data[ycol] == ny)
            ].sort_values(scol)
        except Exception as exc:  # noqa: BLE001
            print(f"[get_spectrum_from_point] nearest fallback failed: {exc}", flush=True)
            return pd.DataFrame()

    if rename_to_canonical and not point_data.empty:
        point_data = point_data.rename(columns=rename_to_canonical)

    return point_data


@router.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    data_format: str = Form("Auto"),
    max_lines: Optional[int] = Form(None),
    downsample: Optional[int] = Form(None),
    frame_layout: str = Form("auto"),
    # Declared as a string, not an int: a multipart field is text on the wire,
    # and a form that renders the width box but leaves it blank sends "". With
    # Optional[int] pydantic rejects that with a 422 before our code runs, even
    # though normalize_frame_options has always read "" as "not given". A
    # non-numeric value still lands there and comes back as an actionable 400.
    frame_map_width: Optional[str] = Form(None),
):
    """Upload and parse a Raman data file.

    ``frame_layout`` ("auto" | "collection" | "map") and ``frame_map_width``
    (int >= 1, frames per map row) override the layout of coordinate-less
    "Frame N" series; they are ignored for every other file type.

    Streams the multipart payload to a temporary file in 4 MB chunks so that
    arbitrarily large uploads (multi-GB Raman maps) do not materialise the
    whole body in RAM. The temp file is deleted in a finally block even if
    the client cancels the request mid-upload (FastAPI raises CancelledError
    which still triggers finally).
    """
    session = request.state.session
    frame_layout, frame_map_width = _frame_options(frame_layout, frame_map_width)

    tmp_path: Optional[str] = None
    try:
        # Stream the upload to a temp file on disk. UploadFile internally uses a
        # SpooledTemporaryFile so chunks are already spilled to disk after ~1 MB;
        # we just avoid the double-materialisation that `await file.read()` causes.
        # Preserve the original extension: the binary dispatcher uses it as a
        # sniffing tiebreaker (e.g. OPUS .0/.1, .spa, .spe have weak magic).
        orig_suffix = os.path.splitext(file.filename or '')[1] or '.upload'
        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix=orig_suffix) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                tmp.write(chunk)

        # Sniff + parse from disk in a worker thread (binary vendor formats
        # first, legacy text pipeline as fallback).
        data, data_mode, resolved_format, file_meta = await asyncio.to_thread(
            _load_any, tmp_path, file.filename or '', data_format, max_lines,
            frame_layout, frame_map_width,
        )

        if data.empty:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"The file was recognised as {resolved_format} but every "
                    f"row was empty or non-numeric. Check the column "
                    f"separator and the decimal mark."
                ),
            )

        # Apply downsampling if requested
        if downsample and downsample > 1:
            coords = data.groupby(['x', 'y']).ngroup()
            unique_coords = coords.unique()
            selected = unique_coords[::downsample]
            data = data[coords.isin(selected)]

        session.data = data
        session.data_format = resolved_format
        session.data_mode = data_mode
        session.custom_sample_coords = None
        session.data_metadata = file_meta or {}
        session.reset_processing()

        num_spectra = len(data.groupby(['x', 'y']))

        return {
            "success": True,
            "message": f"Loaded {len(data)} data points ({num_spectra} spectra)",
            "num_points": len(data),
            "num_spectra": num_spectra,
            "data_format": resolved_format,
            "data_mode": data_mode,
        }

    except asyncio.CancelledError:
        # The user hit Cancel: nothing was parsed, so the dataset they are
        # currently working on stays exactly as it was.
        raise
    except HTTPException:
        _clear_session(session)
        raise
    except Exception as e:
        _clear_session(session)
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/load-path")
async def load_from_path(request: Request, body: LoadPathRequest):
    """Load file from a server file path (for large files).

    Both the file read and parse run in a worker thread so the event loop
    stays responsive (concurrent /api/data/info polls etc. keep working).
    """
    session = request.state.session
    frame_layout, frame_map_width = _frame_options(
        body.frame_layout, body.frame_map_width
    )

    if not body.file_path or not os.path.exists(body.file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {body.file_path}")

    try:
        # Sniff + parse in a thread (binary vendor formats first, legacy text
        # pipeline as fallback; 267 MB+ files freeze the event loop otherwise).
        data_format_str = (
            body.data_format.value if hasattr(body.data_format, 'value') else str(body.data_format)
        )
        data, data_mode, resolved_format, file_meta = await asyncio.to_thread(
            _load_any, body.file_path, body.file_path, data_format_str,
            body.max_lines, frame_layout, frame_map_width,
        )

        if data.empty:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"The file was recognised as {resolved_format} but every "
                    f"row was empty or non-numeric. Check the column "
                    f"separator and the decimal mark."
                ),
            )

        if body.downsample and body.downsample > 1:
            coords = data.groupby(['x', 'y']).ngroup()
            unique_coords = coords.unique()
            selected = unique_coords[::body.downsample]
            data = data[coords.isin(selected)]

        session.data = data
        session.data_format = resolved_format
        session.data_mode = data_mode
        session.custom_sample_coords = None
        session.data_metadata = file_meta or {}
        session.reset_processing()

        num_spectra = len(data.groupby(['x', 'y']))

        return {
            "success": True,
            "message": f"Loaded {len(data)} data points ({num_spectra} spectra)",
            "num_points": len(data),
            "num_spectra": num_spectra,
            "data_format": resolved_format,
            "data_mode": data_mode,
        }
    except asyncio.CancelledError:
        raise
    except HTTPException:
        _clear_session(session)
        raise
    except Exception as e:
        _clear_session(session)
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/clear")
async def clear_data(request: Request):
    """Reset the session's dataset and all derived state.

    Called when the user clicks "Change file" on the data loading screen to
    make sure nothing from a previous load (data, format, fit, map, MVA,
    AI chat, …) leaks into the next run.
    """
    _clear_session(request.state.session)
    return {"success": True}


@router.get("/info")
async def get_data_info(request: Request):
    """Get information about the loaded data."""
    session = request.state.session

    if session.data is None:
        return DataInfoResponse(loaded=False)

    data = session.data
    num_spectra = len(data.groupby(['x', 'y']))

    return DataInfoResponse(
        loaded=True,
        num_points=len(data),
        num_spectra=num_spectra,
        x_range=[float(data['x'].min()), float(data['x'].max())],
        y_range=[float(data['y'].min()), float(data['y'].max())],
        shift_range=[float(data['Raman_shift'].min()), float(data['Raman_shift'].max())],
        data_format=session.data_format,
        data_mode=session.data_mode,
        sample_coords=list(session.custom_sample_coords) if session.custom_sample_coords else None,
        background_subtracted=session.background_subtracted,
        has_crop=session.crop_min is not None and session.crop_max is not None,
        has_fit=session.fit_params is not None,
        has_map_results=session.map_results is not None,
        mva_version=getattr(session, "mva_version", 0),
    )


@router.get("/spectrum")
async def get_spectrum(request: Request, x: float, y: float):
    """Get spectrum at specific coordinates."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    point_data = get_spectrum_from_point(session.data, x, y)
    if point_data.empty:
        raise HTTPException(status_code=404, detail=f"No data at coordinates ({x}, {y})")

    return SpectrumResponse(
        raman_shift=point_data['Raman_shift'].tolist(),
        intensity=point_data['Intensity'].tolist(),
        x=x,
        y=y,
    )


@router.get("/initial-spectrum")
async def get_initial_spectrum(request: Request):
    """Get the sample/initial spectrum for preview."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    data = session.data
    unique_x = data['x'].unique()
    unique_y = data['y'].unique()

    if session.custom_sample_coords:
        cx, cy = session.custom_sample_coords
        point_data = get_spectrum_from_point(data, cx, cy)
        if not point_data.empty:
            return SpectrumResponse(
                raman_shift=point_data['Raman_shift'].tolist(),
                intensity=point_data['Intensity'].tolist(),
                x=cx, y=cy,
            )

    # For single spectrum or collection, use the first spectrum
    if session.data_mode == "single":
        first = data.sort_values('Raman_shift')
        return SpectrumResponse(
            raman_shift=first['Raman_shift'].tolist(),
            intensity=first['Intensity'].tolist(),
            x=0.0, y=0.0,
        )

    # Default: center of the map (or middle of collection)
    mid_x = unique_x[len(unique_x) // 2]
    mid_y = unique_y[len(unique_y) // 2]
    mid_spectrum = data[
        (data['x'] == mid_x) & (data['y'] == mid_y)
    ].sort_values('Raman_shift')

    if mid_spectrum.empty:
        raise HTTPException(status_code=404, detail="Could not find a sample spectrum")

    return SpectrumResponse(
        raman_shift=mid_spectrum['Raman_shift'].tolist(),
        intensity=mid_spectrum['Intensity'].tolist(),
        x=float(mid_x), y=float(mid_y),
    )


@router.post("/set-sample")
async def set_sample_coords(request: Request, body: SetSampleRequest):
    """Set custom sample coordinates."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    point_data = get_spectrum_from_point(session.data, body.x, body.y)
    if point_data.empty:
        raise HTTPException(status_code=404, detail=f"No data at ({body.x}, {body.y})")

    session.custom_sample_coords = (body.x, body.y)
    session.subtracted_spectrum = None
    session.original_spectrum = None

    return {"success": True, "message": f"Sample set to ({body.x}, {body.y})"}
