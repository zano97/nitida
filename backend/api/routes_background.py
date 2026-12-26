"""
Background subtraction API routes.
"""

import numpy as np
from fastapi import APIRouter, Request

from core.preprocess import Preprocessing, background_settings
from models.schemas import BackgroundMethod, BackgroundParams, BackgroundRequest, BackgroundResponse
from services.fitting_service import pixel_at, processed_spectrum

router = APIRouter()


@router.post("/preview", response_model=BackgroundResponse)
async def preview_background(request: Request, body: BackgroundRequest):
    """The background of one spectrum with these settings, without applying them."""
    session = request.state.session
    pixel = pixel_at(session, body.spectrum_x, body.spectrum_y)
    raw, out = background_preview(session, pixel, body.params, body.excluded_regions, body.cosmic_ray_removal)
    background = np.zeros_like(raw.intensity) if out.background is None else out.background
    return BackgroundResponse(
        raman_shift=raw.shift.tolist(),
        original=raw.intensity.tolist(),
        background=background.tolist(),
        subtracted=out.intensity.tolist(),
    )


def background_preview(session, pixel: int, params: BackgroundParams, excluded_regions, cosmic_rays: bool):
    """``(before, after)``: the spectrum of the file and what becomes of it, on the full range."""
    prep = Preprocessing(
        cosmic_rays=cosmic_rays,
        background=background_settings(params.model_dump()),
        excluded_regions=tuple(tuple(sorted(map(float, region))) for region in excluded_regions or ()),
    )
    return (processed_spectrum(session, pixel, Preprocessing(cosmic_rays=False)),
            processed_spectrum(session, pixel, prep))


@router.post("/apply")
async def apply_background(request: Request, body: BackgroundRequest):
    """Use these settings from now on, for every fit and map."""
    session = request.state.session
    # Settings that do not work on the current spectrum are refused here, not later.
    background_preview(session, pixel_at(session), body.params, body.excluded_regions, body.cosmic_ray_removal)
    with session.preparing():                           # they belong together, also when saved
        session.background_params = body.params.model_dump(mode="json")
        session.excluded_regions = [tuple(sorted(r)) for r in body.excluded_regions]
        session.background_subtracted = body.params.method != BackgroundMethod.none
        session.cosmic_ray_removal = body.cosmic_ray_removal
    return {
        "success": True,
        "message": f"Background subtraction applied ({session.background_params['method']})",
    }
