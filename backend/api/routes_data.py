"""
Data management API routes: file upload, parsing, spectrum retrieval.
"""

import asyncio
import codecs
import locale
import os
import tempfile
import numpy as np
import pandas as pd
from fastapi import APIRouter, Request, UploadFile, File, Form, HTTPException
from typing import Optional, Tuple

# 4 MB chunks keep RAM bounded during streaming uploads of multi-GB files.
UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024

from models.schemas import (
    LoadPathRequest, SetSampleRequest,
    DataInfoResponse, SpectrumResponse,
)
from io_utils.file_loader import (
    process_standard_format, process_leuven_format, process_custom_format,
    process_frame_series, detect_format, normalize_frame_options,
    at_their_places,
)
from io_utils import binary_loader
from io_utils.tables import read_table, tidy
from io_utils.settings_manager import in_use, read_settings
from services.fitting_service import pixel_at

router = APIRouter()


def _load_any(path: str, original_filename: str, data_format: str,
              max_lines: Optional[int], frame_layout: str = "auto",
              frame_map_width: Optional[int] = None):
    """Synchronous load helper — runs in a thread executor.

    Order: binary/vendor sniffing first (magic bytes + extension); if the file
    isn't a recognized vendor format, fall back to the legacy text pipeline
    unchanged. Returns (DataFrame, data_mode, format_label, metadata).

    ``frame_layout`` / ``frame_map_width`` are the user's layout override for
    spectra without coordinates ("Frame N" series, tables with one spectrum
    per column); every other file type ignores them.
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
    "Renishaw frame series (…)" or "Table, one spectrum per …" label) —
    useful when the caller asked for "Auto".
    """
    file_content = tidy(file_content)
    fmt = str(data_format).lower()
    if fmt in ("auto", ""):
        resolved = detect_format(file_content)
        fmt = resolved.lower()
        if fmt in ("custom", "standard"):
            table = read_table(file_content, max_lines, frame_layout, frame_map_width)
            if table is not None:
                return table
    else:
        resolved = str(data_format)

    # data_mode is computed from the coordinates the parser actually produced,
    # never assumed: answering "map" for every text file drew a single
    # spectrum as one giant heatmap and left the Map step enabled on data
    # that has no grid. The vendor pipeline has always done it this way.
    if fmt == "leuven":
        return (*at_their_places(process_leuven_format(file_content, max_lines)), "Leuven", {})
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
    return (*at_their_places(process_standard_format(file_content, max_lines)), "Standard", {})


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
    fails; UTF-16 (Excel "Unicode Text") is unreadable with any 8-bit codec.

    Without a mark the file is UTF-8 if it can be, which no other text with a "µ" in it can by chance: Python writes that
    on Windows too. If not, it has the codec of the locale; where that is UTF-8 itself, on a Mac, the file comes from a
    Windows of Western Europe, whose "50 µW" and "1 234,5" would lose the µ and the mark between the thousands.
    """
    encoding = _sniff_text_encoding(path)
    if encoding is None:
        try:
            with open(path, 'r', encoding="utf-8") as f:
                return f.read()
        except UnicodeDecodeError:
            encoding = locale.getpreferredencoding(False)
            if codecs.lookup(encoding).name == "utf-8":
                encoding = "cp1252"
    with open(path, 'r', encoding=encoding, errors='replace') as f:
        return f.read()


def _clear_session(session) -> None:
    """Drop the dataset and every result derived from it.

    Used by both load routes when a parse fails. A failed
    load used to leave the PREVIOUS file loaded: /data/info still answered
    loaded=true, every pipeline step stayed enabled, and the user went on
    fitting the old dataset with nothing but a red box on the Data page to
    say the new file had never arrived.
    """
    session.save_work()
    with session.lock:
        session.data = None
        session.data_name = None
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


def _install(session, loaded, downsample: Optional[int], name: Optional[str]) -> dict:
    """Put a parsed file in the session. Runs in a worker thread.

    Nothing of the session changes before the file is known to be usable.
    """
    data, data_mode, resolved_format, metadata = loaded
    if data.empty:
        raise ValueError(
            f"The file was recognised as {resolved_format} but every "
            f"row was empty or non-numeric. Check the column "
            f"separator and the decimal mark."
        )
    if downsample and downsample > 1:
        coords = data.groupby(['x', 'y']).ngroup()
        selected = coords.unique()[::downsample]
        data = data[coords.isin(selected)]
    if data_mode == "collection":
        # Counted without a gap, as every page counts them, also where some were left out.
        kept, number = np.unique(data["x"], return_inverse=True)
        data = data.assign(x=number.ravel().astype(float))
        if names := (metadata or {}).get("spectrum_names"):
            metadata = {**metadata, "spectrum_names": [names[int(place)] for place in kept]}

    session.save_work()
    with session.lock:                      # never saved half old, half new
        session.data = data
        session.data_name = os.path.basename(name) if name else None
        session.data_format = resolved_format
        session.data_mode = data_mode
        session.custom_sample_coords = None
        session.data_metadata = metadata or {}
        session.reset_processing()
        # A preset chosen while no file was loaded.
        waiting, session.settings_for_next_file = session.settings_for_next_file, None
        if waiting is not None:
            session.apply_settings(read_settings(waiting).session)
            waiting = in_use(session, waiting)

    num_spectra = len(session.spectra)      # builds the index of the spectra, here in the thread
    return {
        "success": True,
        "message": f"Loaded {len(data)} data points ({num_spectra} spectra)",
        "num_points": len(data),
        "num_spectra": num_spectra,
        "data_format": resolved_format,
        "data_mode": data_mode,
        "applied_settings": waiting,        # the interface must show what was applied
    }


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
    (int >= 1, spectra per map row) override the layout of spectra without
    coordinates ("Frame N" series, tables with one spectrum per column); they
    are ignored for every other file type.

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
        loaded = await asyncio.to_thread(
            _load_any, tmp_path, file.filename or '', data_format, max_lines,
            frame_layout, frame_map_width,
        )
        return await asyncio.to_thread(_install, session, loaded, downsample, file.filename)

    except asyncio.CancelledError:
        # The user hit Cancel: nothing was parsed, so the dataset they are
        # currently working on stays exactly as it was.
        raise
    except HTTPException:
        await asyncio.to_thread(_clear_session, session)
        raise
    except Exception as e:
        await asyncio.to_thread(_clear_session, session)
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _typed_path(text: str) -> str:
    """The file a user means: Windows copies a path in quotes, and ``~`` is the home folder."""
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return os.path.expanduser(text)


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

    path = _typed_path(body.file_path)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    try:
        # Sniff + parse in a thread (binary vendor formats first, legacy text
        # pipeline as fallback; 267 MB+ files freeze the event loop otherwise).
        loaded = await asyncio.to_thread(
            _load_any, path, path, body.data_format.value,
            body.max_lines, frame_layout, frame_map_width,
        )
        return await asyncio.to_thread(_install, session, loaded, body.downsample, path)
    except asyncio.CancelledError:
        raise
    except HTTPException:
        await asyncio.to_thread(_clear_session, session)
        raise
    except Exception as e:
        await asyncio.to_thread(_clear_session, session)
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/info")
async def get_data_info(request: Request):
    """Get information about the loaded data."""
    session = request.state.session

    if session.data is None:
        return DataInfoResponse(loaded=False)

    data = session.data
    return DataInfoResponse(
        loaded=True,
        file=session.data_name,
        num_points=len(data),
        num_spectra=len(session.spectra),
        grid=[len(session.spectra.xs), len(session.spectra.ys)] if session.data_mode == "map" else None,
        x_range=[float(data['x'].min()), float(data['x'].max())],
        y_range=[float(data['y'].min()), float(data['y'].max())],
        shift_range=[float(data['Raman_shift'].min()), float(data['Raman_shift'].max())],
        data_format=session.data_format,
        data_mode=session.data_mode,
        sample_coords=list(session.custom_sample_coords) if session.custom_sample_coords else None,
        spectrum_names=session.data_metadata.get("spectrum_names"),
        background_subtracted=session.background_subtracted,
        has_crop=session.crop_min is not None and session.crop_max is not None,
        has_fit=session.fit_params is not None,
        has_map_results=session.map_results is not None,
        mva_version=session.mva_version,
        mva_results=session.mva_results(),
    )


def _spectrum_response(session, x: Optional[float] = None, y: Optional[float] = None) -> SpectrumResponse:
    pixel = pixel_at(session, x, y)
    shift, intensity = session.spectra.spectrum(pixel)
    x, y = session.spectra.coords(pixel)
    return SpectrumResponse(raman_shift=shift.tolist(), intensity=intensity.tolist(), x=x, y=y)


@router.get("/spectrum", response_model=SpectrumResponse)
async def get_spectrum(request: Request, x: float, y: float):
    """The raw spectrum of the pixel at (or closest to) a position."""
    return _spectrum_response(request.state.session, x, y)


@router.get("/initial-spectrum", response_model=SpectrumResponse)
async def get_initial_spectrum(request: Request):
    """The spectrum every page works on: the picked sample, else the map centre."""
    return _spectrum_response(request.state.session)


@router.post("/set-sample")
async def set_sample_coords(request: Request, body: SetSampleRequest):
    """Pick the spectrum to work on. The pixel's own coordinates are stored."""
    session = request.state.session
    pixel = pixel_at(session, body.x, body.y)
    x, y = session.spectra.coords(pixel)
    session.custom_sample_coords = (x, y)
    return {"success": True, "message": f"Sample set to ({x:g}, {y:g})", "x": x, "y": y}
