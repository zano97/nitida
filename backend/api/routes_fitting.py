"""
Peak fitting and detection API routes.
"""

from enum import Enum
import io
import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from models.schemas import (
    PeakDetectionRequest, PeakDetectionResponse,
    FitRequest, FitResultResponse,
)
from core.peak_detection import detect_peaks, remove_cosmic_rays
from core.background import subtract_background
from core.fitting import (
    multi_lorentzian, lorentzian,
    multi_peak, _single_peak,
    compute_fwhm, eta_for_shape,
    robust_multi_peak_fit, robust_multi_peak_fit_lmfit, fit_multi_peaks,
    guess_initial_parameters, compare_fitting_methods,
    LMFIT_AVAILABLE,
)
from api.routes_data import get_spectrum_from_point

router = APIRouter()


class FitResultWithContext(FitResultResponse):
    """FitResultResponse + what the fit was run ON and WITH (captured at fit time).

    ``fit_context`` = ``{method, peak_shape, sample_coords, sample_is_default,
    data_mode, fitted_at}``. The UI's selectors (method, peak shape, sample point)
    can all be changed after a fit without refitting, so anything that labels the
    results — the CSV / JSON / XLSX exports — must read this, never the live state.
    """
    fit_context: Optional[Dict[str, Any]] = None


def _select_working_point(session):
    """Rows + (x, y) of the spectrum the fitting endpoints work on: the
    user-picked sample, else the map centre. ``(None, None)`` without data."""
    data = session.data
    if data is None:
        return None, None

    if session.custom_sample_coords:
        cx, cy = session.custom_sample_coords
        point_data = get_spectrum_from_point(data, cx, cy)
    else:
        unique_x = data['x'].unique()
        unique_y = data['y'].unique()
        cx = unique_x[len(unique_x) // 2]
        cy = unique_y[len(unique_y) // 2]
        point_data = data[(data['x'] == cx) & (data['y'] == cy)].sort_values('Raman_shift')

    if point_data.empty:
        return None, None

    coords = (float(cx), float(cy))
    # get_spectrum_from_point snaps a drifting click to the nearest pixel: report
    # the pixel that was actually used, not the requested position.
    try:
        if 'x' in point_data.columns and 'y' in point_data.columns:
            xs = point_data['x'].unique()
            ys = point_data['y'].unique()
            if len(xs) == 1 and len(ys) == 1:
                coords = (float(xs[0]), float(ys[0]))
    except Exception:
        pass
    return point_data, coords


def _despiked_point_spectrum(session):
    """Raw spectrum at the working point, with cosmic rays removed when enabled.

    Cosmic rays are removed FIRST, on the raw spectrum — the same order as the map
    workers, the plots and MVA. Judged after a background subtraction (possibly
    zero-clipped) and a crop, a real ray survived and was fitted as a band, and a
    clipped band top could be taken for a ray.
    """
    point_data, _coords = _select_working_point(session)
    if point_data is None:
        return None, None
    raman_shift = point_data['Raman_shift'].values.astype(float)
    intensity = point_data['Intensity'].values.astype(float)
    if getattr(session, 'cosmic_ray_removal', True):
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)
    return raman_shift, intensity


def _get_working_spectrum(session):
    """Get the current working spectrum: cosmic rays → background → crop."""
    raman_shift, intensity = _despiked_point_spectrum(session)
    if raman_shift is None:
        return None, None

    # Apply background subtraction if enabled
    if session.background_subtracted:
        bg_params = {k: v for k, v in session.background_params.items() if k != 'method'}
        method = session.background_params.get('method', 'polynomial')
        excluded = session.excluded_regions if session.excluded_regions else None
        _, intensity = subtract_background(raman_shift, intensity, method=method,
                                           exclude_regions=excluded, **bg_params)

    # Apply cropping if set
    if session.crop_min is not None and session.crop_max is not None:
        mask = (raman_shift >= session.crop_min) & (raman_shift <= session.crop_max)
        raman_shift = raman_shift[mask]
        intensity = intensity[mask]

    return raman_shift, intensity


@router.post("/detect", response_model=PeakDetectionResponse)
async def detect_peaks_endpoint(request: Request, body: PeakDetectionRequest):
    """Auto-detect peaks in the current spectrum."""
    session = request.state.session
    raman_shift, intensity = _get_working_spectrum(session)

    if raman_shift is None:
        raise HTTPException(status_code=400, detail="No spectrum data available")

    peaks = detect_peaks(
        raman_shift, intensity,
        prominence=body.prominence,
        width=body.width,
        adaptive=body.adaptive,
        snr_threshold=body.snr_threshold,
    )

    session.detected_peaks = peaks
    return PeakDetectionResponse(peaks=peaks)


@router.post("/fit")
async def fit_spectrum(request: Request, body: FitRequest):
    """Fit peaks to the current spectrum."""
    session = request.state.session
    raman_shift, intensity = _get_working_spectrum(session)

    if raman_shift is None:
        raise HTTPException(status_code=400, detail="No spectrum data available")

    # The point this fit runs on — resolved NOW, with the same rule as the spectrum
    # above; the user may pick another sample afterwards without refitting.
    _rows, fit_coords = _select_working_point(session)

    num_peaks = body.num_peaks

    # Build initial parameters
    initial_params = None
    if body.initial_params and len(body.initial_params) > 0:
        initial_params = np.array(body.initial_params)
    elif body.peaks and len(body.peaks) > 0:
        # Build from peak info
        params_list = []
        for peak in body.peaks:
            height = peak.height if peak.height else np.max(intensity) * 0.5
            width = peak.width if peak.width else 5.0
            params_list.extend([height, peak.position, width / 2, 0.0])
        params_list.append(np.min(intensity))
        initial_params = np.array(params_list)

    # Choose fitting method
    use_lmfit = body.method.value == 'lmfit' and LMFIT_AVAILABLE
    peak_shape = body.peak_shape.value

    # Build rigid constraints dict if provided
    rigid_constraints = None
    if body.use_rigid_constraints and body.rigid_constraints:
        rigid_constraints = body.rigid_constraints

    try:
        if use_lmfit:
            popt, fit_info = robust_multi_peak_fit_lmfit(
                raman_shift, intensity,
                initial_params=initial_params,
                num_peaks=num_peaks,
                max_iterations=body.max_iterations,
                use_rigid_constraints=body.use_rigid_constraints,
                rigid_constraints=rigid_constraints,
                peak_shape=peak_shape,
            )
        else:
            popt, fit_info = fit_multi_peaks(
                raman_shift, intensity,
                initial_params=initial_params,
                num_peaks=num_peaks,
                use_rigid_constraints=body.use_rigid_constraints,
                rigid_constraints=rigid_constraints,
                peak_shape=peak_shape,
            )

        # Calculate fitted curve and components
        fitted = multi_peak(raman_shift, peak_shape, *popt)
        residuals = intensity - fitted

        # Individual peak components
        components = []
        baseline = popt[-1] if len(popt) > num_peaks * 4 else 0
        for i in range(num_peaks):
            a = float(popt[i * 4])
            b = float(popt[i * 4 + 1])
            c = float(popt[i * 4 + 2])
            d = float(popt[i * 4 + 3])
            component = _single_peak(raman_shift, peak_shape, a, b, c, d) + baseline / num_peaks
            components.append(component.tolist())

        # What this fit was run on / with. Lives INSIDE fit_info so it is dropped
        # together with the fit (session.reset_processing() on a new dataset).
        fit_info = dict(fit_info or {})
        fit_context = {
            'method': 'lmfit' if use_lmfit else 'curve_fit',
            'peak_shape': peak_shape,
            'sample_coords': list(fit_coords) if fit_coords else None,
            'sample_is_default': not bool(session.custom_sample_coords),
            'data_mode': getattr(session, 'data_mode', None),
            'fitted_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        }
        fit_info['fit_context'] = fit_context

        # Store fit results in session
        session.fit_params = popt
        session.fit_info = fit_info
        session.num_peaks = num_peaks
        session.fit_method = body.method.value
        session.peak_shape = peak_shape

        # Build peak info for response
        peaks_info = []
        for i in range(num_peaks):
            c_slot = float(popt[i * 4 + 2])
            d_slot = float(popt[i * 4 + 3])
            peaks_info.append({
                'index': i + 1,
                'amplitude': float(popt[i * 4]),
                'position': float(popt[i * 4 + 1]),
                'sigma': abs(c_slot),
                'fwhm': compute_fwhm(peak_shape, c_slot, d_slot),
                'baseline': d_slot,
                'eta': eta_for_shape(peak_shape, d_slot),
            })

        return FitResultWithContext(
            fit_context=fit_context,
            success=fit_info.get('success', True),
            popt=popt.tolist(),
            num_peaks=num_peaks,
            r_squared=fit_info.get('r_squared'),
            redchi=fit_info.get('redchi'),
            peaks=peaks_info,
            stats=fit_info.get('stats'),
            raman_shift=raman_shift.tolist(),
            intensity=intensity.tolist(),
            fitted=fitted.tolist(),
            components=components,
            residuals=residuals.tolist(),
            message=fit_info.get('message'),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fitting error: {str(e)}")


@router.post("/compare")
async def compare_methods(request: Request, body: FitRequest):
    """Compare curve_fit and lmfit fitting methods."""
    session = request.state.session
    raman_shift, intensity = _get_working_spectrum(session)

    if raman_shift is None:
        raise HTTPException(status_code=400, detail="No spectrum data available")

    if not LMFIT_AVAILABLE:
        raise HTTPException(status_code=400, detail="lmfit not available for comparison")

    initial_params = np.array(body.initial_params) if body.initial_params else None

    try:
        results = compare_fitting_methods(
            raman_shift, intensity,
            initial_params=initial_params,
            num_peaks=body.num_peaks,
            peak_shape=body.peak_shape.value,
        )
        # JSON-sanitize: numpy arrays → lists, non-serializable info fields dropped
        def _clean(d):
            out = {}
            out['time'] = float(d.get('time', 0.0))
            out['r_squared'] = float(d.get('r_squared', 0.0))
            out['rmse'] = float(d.get('rmse', 0.0))
            popt = d.get('popt')
            if popt is not None:
                out['popt'] = popt.tolist() if hasattr(popt, 'tolist') else list(popt)
            info = d.get('info', {}) or {}
            peaks = info.get('peaks') or []
            out['peaks'] = [{
                'amplitude': float(p.get('amplitude', 0.0)),
                'position': float(p.get('position', 0.0)),
                'fwhm': float(p.get('fwhm', 0.0)),
            } for p in peaks]
            stats = info.get('stats') or d.get('stats') or {}
            out['stats'] = {k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}
            return out

        return {
            'curve_fit': _clean(results.get('curve_fit', {})),
            'lmfit': _clean(results.get('lmfit', {})),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _fit_context(session) -> Optional[Dict[str, Any]]:
    """The fit-time context stored by /fit (None when there is no fit)."""
    info = session.fit_info if isinstance(session.fit_info, dict) else None
    ctx = info.get('fit_context') if info else None
    return dict(ctx) if isinstance(ctx, dict) else None


def _fit_peak_shape(session) -> str:
    """Peak shape the CURRENT popt was fitted with. ``session.peak_shape`` is also
    a user setting (the AI assistant can change it without refitting), so the
    fit-time value wins."""
    ctx = _fit_context(session) or {}
    return str(ctx.get('peak_shape') or getattr(session, 'peak_shape', None) or 'lorentzian')


@router.get("/results")
async def get_fit_results(request: Request):
    """Get current fit results from session."""
    session = request.state.session

    if session.fit_params is None:
        return {"has_fit": False}

    raman_shift, intensity = _get_working_spectrum(session)
    popt = session.fit_params
    num_peaks = session.num_peaks
    peak_shape = _fit_peak_shape(session)

    fitted = multi_peak(raman_shift, peak_shape, *popt)
    residuals = intensity - fitted

    components = []
    baseline = popt[-1] if len(popt) > num_peaks * 4 else 0
    for i in range(num_peaks):
        a = float(popt[i * 4])
        b = float(popt[i * 4 + 1])
        c = float(popt[i * 4 + 2])
        d = float(popt[i * 4 + 3])
        component = _single_peak(raman_shift, peak_shape, a, b, c, d) + baseline / num_peaks
        components.append(component.tolist())

    peaks_info = []
    for i in range(num_peaks):
        c_slot = float(popt[i * 4 + 2])
        d_slot = float(popt[i * 4 + 3])
        peaks_info.append({
            'index': i + 1,
            'amplitude': float(popt[i * 4]),
            'position': float(popt[i * 4 + 1]),
            'sigma': abs(c_slot),
            'fwhm': compute_fwhm(peak_shape, c_slot, d_slot),
            'baseline': d_slot,
            'eta': eta_for_shape(peak_shape, d_slot),
        })

    return FitResultWithContext(
        fit_context=_fit_context(session),
        success=True,
        popt=popt.tolist(),
        num_peaks=num_peaks,
        r_squared=session.fit_info.get('r_squared') if session.fit_info else None,
        redchi=session.fit_info.get('redchi') if session.fit_info else None,
        peaks=peaks_info,
        stats=session.fit_info.get('stats') if session.fit_info else None,
        raman_shift=raman_shift.tolist(),
        intensity=intensity.tolist(),
        fitted=fitted.tolist(),
        components=components,
        residuals=(intensity - fitted).tolist(),
    )


# ---------------------------------------------------------------------------
# Fit results → Excel workbook
# ---------------------------------------------------------------------------

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class FitExportRequest(BaseModel):
    """Optional client-side metadata for ``POST /fitting/export-results``.

    Everything is optional — an empty body (or none) exports the session's fit as is.
    ``labels`` (the user's peak assignments) only exist in the UI. ``method`` /
    ``peak_shape`` / ``sample_coords`` are FALLBACKS: the values the server captured
    when the fit ran win, because those are what the numbers were computed with.
    """
    labels: Optional[List[Optional[str]]] = None
    method: Optional[str] = None
    peak_shape: Optional[str] = None
    sample_coords: Optional[List[Optional[float]]] = None
    data_label: Optional[str] = None


def _finite(value) -> Optional[float]:
    """float, or None for missing / NaN / inf (an empty cell — Excel rejects NaN)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_voigt(peak_shape: str) -> bool:
    return (peak_shape or '').lower() in ('voigt', 'pseudo_voigt', 'pseudovoigt')


def _peak_area(peak_shape: str, amplitude: float, c: float, d: float) -> Optional[float]:
    """Analytic integral of one peak over (-inf, +inf); amplitudes are peak heights."""
    a, w = _finite(amplitude), _finite(c)
    if a is None or w is None:
        return None
    w = abs(w)
    shape = (peak_shape or 'lorentzian').lower()
    if shape == 'gaussian':                       # c = sigma
        return a * w * math.sqrt(2.0 * math.pi)
    if _is_voigt(shape):                          # c = FWHM, d = eta (Lorentzian fraction)
        eta = eta_for_shape(shape, _finite(d) or 0.0)
        sigma = w / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        return a * (eta * math.pi * (w / 2.0) + (1.0 - eta) * sigma * math.sqrt(2.0 * math.pi))
    return math.pi * a * w                        # lorentzian: c = HWHM


def _xlsx_text(value) -> str:
    """Free text for a cell, without the control characters openpyxl raises on."""
    if isinstance(value, Enum):
        value = value.value          # "arPLS", not "BackgroundMethod.arPLS"
    return ''.join(ch for ch in str(value) if ch in '\t\n' or ord(ch) >= 32).strip()


def _force_text_cells(sheet, column: int) -> None:
    """Keep user text literal: openpyxl turns any string starting with "=" into a
    formula, so a peak label such as "=D band" would open as an error in Excel."""
    for (cell,) in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
        if isinstance(cell.value, str):
            cell.data_type = 's'


def _build_fit_workbook(session, meta: FitExportRequest, app_version: str) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    popt = np.asarray(session.fit_params, dtype=float).ravel()
    num_peaks = int(session.num_peaks or 0) or max((len(popt) - 1) // 4, 0)
    num_peaks = min(num_peaks, len(popt) // 4)
    ctx = _fit_context(session) or {}
    info = session.fit_info if isinstance(session.fit_info, dict) else {}
    stats = info.get('stats') if isinstance(info.get('stats'), dict) else {}

    # Fit-time record first, then the session, then whatever the client believes.
    peak_shape = str(ctx.get('peak_shape') or getattr(session, 'peak_shape', None)
                     or meta.peak_shape or 'lorentzian')
    shape = peak_shape.lower()
    voigt = _is_voigt(shape)
    method = ctx.get('method') or meta.method or getattr(session, 'fit_method', None)

    coords = ctx.get('sample_coords') or meta.sample_coords
    sample_x = _finite(coords[0]) if coords and len(coords) >= 2 else None
    sample_y = _finite(coords[1]) if coords and len(coords) >= 2 else None

    bold = Font(bold=True)
    wb = Workbook()

    # ---- Sheet 1: one row per peak (real numbers — Excel applies the user's
    # own decimal separator, which a comma-separated CSV cannot do) ----------
    ws = wb.active
    ws.title = "Peaks"
    width_header = None
    if shape == 'gaussian':
        width_header = "Sigma σ (cm⁻¹)"
    elif not voigt:
        width_header = "HWHM γ (cm⁻¹)"
    header = ["Peak", "Assignment", "Position (cm⁻¹)", "Amplitude", "FWHM (cm⁻¹)"]
    if width_header:
        header.append(width_header)
    if voigt:
        header.append("Eta (Lorentzian fraction)")
    header.append("Area")
    ws.append(header)

    labels = list(meta.labels or [])
    for i in range(num_peaks):
        a, b, c, d = (popt[i * 4 + k] for k in range(4))
        label = labels[i] if i < len(labels) and labels[i] else ""
        row = [
            i + 1,
            _xlsx_text(label),
            _finite(b),
            _finite(a),
            _finite(compute_fwhm(shape, c, d)),
        ]
        if width_header:
            row.append(_finite(abs(c)))
        if voigt:
            row.append(_finite(eta_for_shape(shape, d)))
        row.append(_finite(_peak_area(shape, a, c, d)))
        ws.append(row)

    # ---- Sheet 2: fit-level information ---------------------------------------
    wi = wb.create_sheet("Fit info")
    wi.append(["Quantity", "Value"])

    def add(name, value):
        if isinstance(value, (bool, np.bool_)):
            value = "yes" if value else "no"
        elif isinstance(value, (int, float, np.integer, np.floating)):
            value = _finite(value)
        elif value is not None:
            value = _xlsx_text(value)
        wi.append([name, value])

    add("R²", info.get('r_squared', stats.get('r_squared')))
    add("Reduced χ²", info.get('redchi', stats.get('redchi')))
    add("χ²", stats.get('chisqr'))
    for key, name in (('aic', "AIC"), ('bic', "BIC")):
        value = stats.get(key, info.get(key))
        if _finite(value) is not None:
            add(name, value)
    shown = {'r_squared', 'redchi', 'chisqr', 'aic', 'bic'}
    names = {'success': "Converged", 'nfev': "Function evaluations", 'rmse': "RMSE"}
    for key, value in stats.items():
        if key not in shown and isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
            add(names.get(key, str(key)), value)
    add("Baseline (global offset)", popt[-1] if len(popt) > num_peaks * 4 else None)
    add("Number of peaks", num_peaks)
    add("Method", method)
    add("Peak shape", peak_shape)
    add("Sample x", sample_x)
    add("Sample y", sample_y)
    if 'sample_is_default' in ctx:
        add("Sample point", "map centre (default)" if ctx['sample_is_default'] else "selected by the user")
    add("Data mode", ctx.get('data_mode') or getattr(session, 'data_mode', None))
    add("Data format", getattr(session, 'data_format', None))
    if meta.data_label:
        add("Data file / label", meta.data_label)
    if getattr(session, 'background_subtracted', False):
        add("Background subtracted", (session.background_params or {}).get('method', 'yes'))
    else:
        add("Background subtracted", False)
    if session.crop_min is not None and session.crop_max is not None:
        add("Crop min (cm⁻¹)", session.crop_min)
        add("Crop max (cm⁻¹)", session.crop_max)
    add("Fitted at (UTC)", ctx.get('fitted_at'))
    add("Exported at (UTC)", datetime.now(timezone.utc).isoformat(timespec='seconds'))
    add("Application", "Nitida")
    add("App version", app_version)

    _force_text_cells(ws, 2)   # "Assignment"
    _force_text_cells(wi, 2)   # "Value"

    for sheet in (ws, wi):
        for cell in sheet[1]:
            cell.font = bold
        sheet.freeze_panes = "A2"
        for idx, column in enumerate(sheet.columns, start=1):
            longest = max((len(str(c.value)) for c in column if c.value is not None), default=0)
            sheet.column_dimensions[get_column_letter(idx)].width = min(max(10, longest + 2), 48)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@router.post("/export-results")
async def export_fit_results(request: Request, body: Optional[FitExportRequest] = None):
    """The current single-spectrum fit as an Excel workbook (.xlsx).

    Sheet "Peaks": one row per peak. Sheet "Fit info": statistics, method, peak
    shape, the fitted sample point, app version. Numbers are real numeric cells, so
    the file opens correctly whatever the list / decimal separators of the user's
    locale are (a comma CSV lands in ONE column in e.g. Belgian or Italian Excel).
    """
    session = request.state.session
    if session.fit_params is None:
        raise HTTPException(
            status_code=400,
            detail="There is no fit to export yet — run a fit on the Fit page first.",
        )

    try:
        payload = _build_fit_workbook(session, body or FitExportRequest(), str(request.app.version))
    except ImportError as exc:  # openpyxl missing from the bundle
        raise HTTPException(
            status_code=500,
            detail=f"Excel export is unavailable in this build ({exc}). Use CSV or JSON instead.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not build the Excel file: {exc}")

    return Response(
        content=payload,
        media_type=XLSX_MIME,
        headers={"Content-Disposition": 'attachment; filename="nitida_fit_results.xlsx"'},
    )


@router.post("/crop")
async def set_crop(request: Request, min_shift: float, max_shift: float):
    """Set spectrum cropping range."""
    session = request.state.session
    session.crop_min = min_shift
    session.crop_max = max_shift
    session.invalidate_mva("crop")
    return {"success": True, "message": f"Crop set to [{min_shift}, {max_shift}] cm⁻¹"}


@router.delete("/crop")
async def clear_crop(request: Request):
    """Clear spectrum cropping."""
    session = request.state.session
    session.crop_min = None
    session.crop_max = None
    session.invalidate_mva("crop")
    return {"success": True, "message": "Crop cleared"}
