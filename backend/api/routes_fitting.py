"""
Peak fitting and detection API routes.
"""

import numpy as np
from fastapi import APIRouter, Request, HTTPException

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


def _get_working_spectrum(session):
    """Get the current working spectrum (subtracted or original)."""
    data = session.data
    if data is None:
        return None, None

    if session.custom_sample_coords:
        cx, cy = session.custom_sample_coords
        point_data = get_spectrum_from_point(data, cx, cy)
    else:
        unique_x = data['x'].unique()
        unique_y = data['y'].unique()
        mid_x = unique_x[len(unique_x) // 2]
        mid_y = unique_y[len(unique_y) // 2]
        point_data = data[(data['x'] == mid_x) & (data['y'] == mid_y)].sort_values('Raman_shift')

    if point_data.empty:
        return None, None

    raman_shift = point_data['Raman_shift'].values
    intensity = point_data['Intensity'].values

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

    # Remove cosmic rays (if enabled)
    if getattr(session, 'cosmic_ray_removal', True):
        raman_shift, intensity = remove_cosmic_rays(raman_shift, intensity)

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

        return FitResultResponse(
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


@router.get("/results")
async def get_fit_results(request: Request):
    """Get current fit results from session."""
    session = request.state.session

    if session.fit_params is None:
        return {"has_fit": False}

    raman_shift, intensity = _get_working_spectrum(session)
    popt = session.fit_params
    num_peaks = session.num_peaks
    peak_shape = getattr(session, 'peak_shape', 'lorentzian')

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

    return FitResultResponse(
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
