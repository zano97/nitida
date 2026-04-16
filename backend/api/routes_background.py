"""
Background subtraction API routes.
"""

import numpy as np
from fastapi import APIRouter, Request, HTTPException

from models.schemas import BackgroundRequest, BackgroundResponse
from core.background import subtract_background
from api.routes_data import get_spectrum_from_point

router = APIRouter()


@router.get("/methods")
async def list_methods():
    """List available background subtraction methods with their parameters."""
    return {
        "methods": [
            {
                "id": "polynomial",
                "name": "Polynomial",
                "description": "Fit a polynomial curve to estimate the background",
                "params": [
                    {"name": "degree", "type": "int", "default": 3, "min": 1, "max": 10,
                     "description": "Polynomial degree"}
                ],
            },
            {
                "id": "arPLS",
                "name": "arPLS",
                "description": "Asymmetrically Reweighted Penalized Least Squares",
                "params": [
                    {"name": "lambda_val", "type": "float", "default": 1000, "min": 1, "max": 1e8,
                     "description": "Smoothness parameter"},
                    {"name": "ratio", "type": "float", "default": 0.001, "min": 0.0001, "max": 0.1,
                     "description": "Asymmetry ratio"},
                    {"name": "iterations", "type": "int", "default": 10, "min": 1, "max": 100,
                     "description": "Number of iterations"},
                ],
            },
            {
                "id": "rolling_ball",
                "name": "Rolling Ball",
                "description": "Morphological rolling ball baseline estimation",
                "params": [
                    {"name": "window_size", "type": "int", "default": 50, "min": 5, "max": 500,
                     "description": "Window size"},
                    {"name": "iterations", "type": "int", "default": 3, "min": 1, "max": 20,
                     "description": "Number of iterations"},
                ],
            },
            {
                "id": "rubberband",
                "name": "Rubberband",
                "description": "Convex hull-based rubberband method",
                "params": [
                    {"name": "num_points", "type": "int", "default": 100, "min": 10, "max": 1000,
                     "description": "Number of interpolation points"},
                ],
            },
            {
                "id": "SNIP",
                "name": "SNIP",
                "description": "Statistics-sensitive Non-linear Iterative Peak-clipping",
                "params": [
                    {"name": "iterations", "type": "int", "default": 100, "min": 10, "max": 500,
                     "description": "Number of iterations"},
                    {"name": "smoothing", "type": "bool", "default": True,
                     "description": "Apply smoothing after SNIP"},
                    {"name": "window_size", "type": "int", "default": 5, "min": 3, "max": 50,
                     "description": "Smoothing window size"},
                ],
            },
        ]
    }


@router.post("/preview")
async def preview_background(request: Request, body: BackgroundRequest):
    """Preview background subtraction without applying it."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    # Get spectrum to preview
    data = session.data
    if body.spectrum_x is not None and body.spectrum_y is not None:
        point_data = get_spectrum_from_point(data, body.spectrum_x, body.spectrum_y)
    elif session.custom_sample_coords:
        cx, cy = session.custom_sample_coords
        point_data = get_spectrum_from_point(data, cx, cy)
    else:
        unique_x = data['x'].unique()
        unique_y = data['y'].unique()
        mid_x = unique_x[len(unique_x) // 2]
        mid_y = unique_y[len(unique_y) // 2]
        point_data = data[(data['x'] == mid_x) & (data['y'] == mid_y)].sort_values('Raman_shift')

    if point_data.empty:
        raise HTTPException(status_code=404, detail="No spectrum data found")

    raman_shift = point_data['Raman_shift'].values
    intensity = point_data['Intensity'].values

    # Convert excluded regions
    excluded_regions = [tuple(r) for r in body.excluded_regions] if body.excluded_regions else None

    # Build params dict
    bg_params = body.params.model_dump()
    method = bg_params.pop('method')

    background, subtracted = subtract_background(
        raman_shift, intensity, method=method,
        exclude_regions=excluded_regions, **bg_params
    )

    return BackgroundResponse(
        raman_shift=raman_shift.tolist(),
        original=intensity.tolist(),
        background=background.tolist(),
        subtracted=subtracted.tolist(),
    )


@router.post("/apply")
async def apply_background(request: Request, body: BackgroundRequest):
    """Apply background subtraction settings to the session."""
    session = request.state.session

    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")

    # Store background parameters in session
    session.background_params = body.params.model_dump()
    session.excluded_regions = [tuple(r) for r in body.excluded_regions] if body.excluded_regions else []
    session.background_subtracted = True
    session.cosmic_ray_removal = body.cosmic_ray_removal
    # Upstream mutation — invalidate any cached multivariate state.
    session.invalidate_mva("background")

    # Also compute and cache the subtracted spectrum for the sample point
    data = session.data
    if session.custom_sample_coords:
        cx, cy = session.custom_sample_coords
        point_data = get_spectrum_from_point(data, cx, cy)
    else:
        unique_x = data['x'].unique()
        unique_y = data['y'].unique()
        mid_x = unique_x[len(unique_x) // 2]
        mid_y = unique_y[len(unique_y) // 2]
        point_data = data[(data['x'] == mid_x) & (data['y'] == mid_y)].sort_values('Raman_shift')

    if not point_data.empty:
        raman_shift = point_data['Raman_shift'].values
        intensity = point_data['Intensity'].values

        excluded_regions = session.excluded_regions if session.excluded_regions else None
        bg_params = {k: v for k, v in session.background_params.items() if k != 'method'}
        method = session.background_params.get('method', 'polynomial')

        background, subtracted = subtract_background(
            raman_shift, intensity, method=method,
            exclude_regions=excluded_regions, **bg_params
        )

        session.subtracted_spectrum = {
            'raman_shift': raman_shift.tolist(),
            'intensity': subtracted.tolist(),
            'background': background.tolist(),
        }
        session.original_spectrum = {
            'raman_shift': raman_shift.tolist(),
            'intensity': intensity.tolist(),
        }

    return {
        "success": True,
        "message": f"Background subtraction applied ({session.background_params.get('method', 'polynomial')})"
    }
