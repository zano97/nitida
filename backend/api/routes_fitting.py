"""
Peak fitting and detection API routes.
"""

import asyncio
import time
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from core.fitting import LMFIT_AVAILABLE, find_bands, fit_spectrum as run_fit, starting_model
from models.schemas import (
    FitRequest, FitResultResponse, PeakDetectionRequest, PeakDetectionResponse,
)
from services.fit_report import XLSX_MIME, fit_workbook
from services.fitting_service import (
    curves, fit_result, fit_working_spectrum, pixel_at, processed_spectrum, spec_from_request,
)

router = APIRouter()


@router.post("/detect", response_model=PeakDetectionResponse)
async def detect_peaks_endpoint(request: Request, body: PeakDetectionRequest):
    """Find the peaks of the working spectrum: a starting point for the peak table.

    ``height`` is above the local background, ``intensity`` is the value of the
    spectrum there (where to draw a marker), ``width`` is the FWHM.
    """
    spectrum = processed_spectrum(request.state.session)
    bands = await asyncio.to_thread(
        find_bands, spectrum.shift, spectrum.intensity, body.peak_shape.value,
        count=body.num_peaks, min_height=body.prominence, min_fwhm=body.width,
    )
    return PeakDetectionResponse(peaks=[{
        "position": band.position,
        "height": band.height,
        "width": band.fwhm,
        "intensity": float(np.interp(band.position, spectrum.shift, spectrum.intensity)),
    } for band in bands])


@router.post("/preview")
async def preview_start(request: Request, body: FitRequest):
    """The curves a fit with these peaks would start from. Nothing is stored.

    On the scale of the prepared spectrum: ``total`` is the sum of the ``components``, the
    peaks alone, and of the ``baseline``, one number. ``background`` is what was subtracted
    from the data, to draw the same curves over the original ones.
    """
    spec = spec_from_request(body)
    spectrum = processed_spectrum(request.state.session)
    popt = await asyncio.to_thread(starting_model, spectrum.shift, spectrum.intensity, spec)
    total, peaks = curves(spectrum.shift, spec.shape, popt)
    return {
        "raman_shift": spectrum.shift.tolist(),
        "total": total.tolist(),
        "components": [peak.tolist() for peak in peaks],
        "baseline": float(popt[-1]),
        "background": None if spectrum.background is None else spectrum.background.tolist(),
    }


@router.post("/fit", response_model=FitResultResponse)
async def fit_spectrum(request: Request, body: FitRequest):
    """Fit peaks to the working spectrum and keep the result."""
    session = request.state.session
    await asyncio.to_thread(fit_working_spectrum, session, spec_from_request(body))
    return fit_result(session)


@router.post("/compare")
async def compare_methods(request: Request, body: FitRequest):
    """The same fit with both engines, side by side. The stored fit does not change."""
    if not LMFIT_AVAILABLE:
        raise HTTPException(status_code=400, detail="lmfit not available for comparison")
    spec = spec_from_request(body)
    spectrum = processed_spectrum(request.state.session)

    def compare():
        out = {}
        for method in ("curve_fit", "lmfit"):
            began = time.perf_counter()
            fit = run_fit(spectrum.shift, spectrum.intensity, spec._replace(method=method))
            out[method] = {
                "time": time.perf_counter() - began,
                "r_squared": fit.stats["r_squared"],
                "rmse": fit.stats["rmse"],
                "popt": fit.popt.tolist(),
                "peaks": [{k: peak[k] for k in ("amplitude", "position", "fwhm")} for peak in fit.peaks()],
                "stats": fit.stats,
                "warnings": fit.warnings,
            }
        return out

    return await asyncio.to_thread(compare)


@router.get("/results")
async def get_fit_results(request: Request):
    """The stored fit, or ``{"has_fit": false}``."""
    session = request.state.session
    if session.fit_params is None:
        return {"has_fit": False}
    return FitResultResponse(**fit_result(session))


class FitExportRequest(BaseModel):
    """What only the interface knows. How the fit was made comes from the fit itself."""
    labels: Optional[List[Optional[str]]] = None      # the user's peak names
    data_label: Optional[str] = None


@router.post("/export-results")
async def export_fit_results(request: Request, body: Optional[FitExportRequest] = None):
    """The current single-spectrum fit as an Excel workbook (.xlsx).

    Numbers are real numeric cells, so the file opens correctly whatever the list /
    decimal separators of the user's locale are (a comma CSV lands in ONE column in
    e.g. Belgian or Italian Excel).
    """
    session = request.state.session
    if session.fit_params is None:
        raise HTTPException(
            status_code=400,
            detail="There is no fit to export yet — run a fit on the Fit page first.",
        )
    body = body or FitExportRequest()
    try:
        payload = await asyncio.to_thread(
            fit_workbook, session, body.labels or [], body.data_label, str(request.app.version))
    except ImportError as exc:  # openpyxl missing from the bundle
        raise HTTPException(
            status_code=500,
            detail=f"Excel export is unavailable in this build ({exc}). Use CSV or JSON instead.",
        )
    return Response(
        content=payload,
        media_type=XLSX_MIME,
        headers={"Content-Disposition": 'attachment; filename="nitida_fit_results.xlsx"'},
    )


@router.post("/crop")
async def set_crop(request: Request, min_shift: float, max_shift: float):
    """Set spectrum cropping range."""
    if not min_shift < max_shift:
        raise HTTPException(status_code=400, detail="The crop minimum must be smaller than the maximum.")
    session = request.state.session
    if session.data is not None:
        shift, _ = session.spectra.spectrum(pixel_at(session))
        if not ((shift >= min_shift) & (shift <= max_shift)).any():
            raise HTTPException(
                status_code=400,
                detail=f"No data points between {min_shift:g} and {max_shift:g} cm⁻¹. "
                       f"The spectrum goes from {shift[0]:g} to {shift[-1]:g} cm⁻¹.")
    with session.preparing():
        session.crop_min, session.crop_max = min_shift, max_shift
    return {"success": True, "message": f"Crop set to [{min_shift}, {max_shift}] cm⁻¹"}


@router.delete("/crop")
async def clear_crop(request: Request):
    """Clear spectrum cropping."""
    session = request.state.session
    with session.preparing():
        session.crop_min = session.crop_max = None
    return {"success": True, "message": "Crop cleared"}
