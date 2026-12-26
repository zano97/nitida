"""
Map analysis API routes: the analysis job, its tables, custom parameters and refits
of single pixels. The work is in ``services/map_service``.
"""

import asyncio
from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from core.expressions import ExpressionError, identifier
from models.schemas import (
    CustomParameterRequest, MapAnalysisRequest, MapResultsResponse, MapStatusResponse, RefitPointRequest,
)
from services import map_service

router = APIRouter()


def _results(session) -> dict:
    if session.map_results is None:
        raise HTTPException(status_code=404, detail="No map results available")
    return session.map_results


def map_table(session, parameter: str, hide_noise: bool = False):
    """The table of one parameter of the map, or a 404."""
    results = _results(session)
    if parameter not in results or parameter == "popt_json":
        raise HTTPException(status_code=404, detail=f"Parameter '{parameter}' not found")
    return map_service.above_noise(session, parameter) if hide_noise else results[parameter]


@router.post("/analyze")
async def start_map_analysis(request: Request, body: Optional[MapAnalysisRequest] = None):
    """Start the map analysis (it runs in a background thread)."""
    session = request.state.session
    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")
    try:
        job = await asyncio.to_thread(map_service.start_map, session, body or MapAnalysisRequest())
    except map_service.MapRunning as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return {"job_id": job.id, "message": "Map analysis started"}


@router.post("/cancel")
async def cancel_map_analysis(request: Request):
    """Stop the running analysis. The results of the previous one stay."""
    return {"cancelled": map_service.cancel_map(request.state.session)}


@router.get("/status", response_model=MapStatusResponse)
async def get_map_status(request: Request):
    """Progress and outcome of the last analysis started on this dataset."""
    job = request.state.session.map_job
    if job is None:
        return MapStatusResponse(status="idle")
    return MapStatusResponse(job_id=job.id, status=job.status, progress=job.progress, message=job.message)


@router.get("/results", response_model=MapResultsResponse)
async def get_map_results(request: Request):
    """Parameters and axes of the map, and how it was obtained."""
    session = request.state.session
    results = _results(session)
    parameters = map_service.visible_parameters(session)
    table = results[parameters[0]]
    info = session.map_info
    return MapResultsResponse(
        available_parameters=parameters,
        formula_names=[identifier(name) for name in parameters],
        own_formulas=map_service.own_formulas(session),
        num_points=info["pixels"] if info else table.size,
        x_values=[float(x) for x in table.columns],
        y_values=[float(y) for y in table.index],
        map_results_version=session.map_results_version,
        info=info,
        refitted_pixels=len(session.refitted_points),
        stale=map_service.map_is_stale(session),
    )


@router.get("/point-params")
async def get_point_params(request: Request, x: float, y: float):
    """The fit of one pixel, or why it has none."""
    session = request.state.session
    _results(session)
    return await asyncio.to_thread(map_service.point_parameters, session, x, y)


@router.post("/refit-point")
async def refit_single_point(request: Request, body: RefitPointRequest):
    """Fit one pixel again; with a map, the result replaces the one in the map."""
    session = request.state.session
    if session.data is None:
        raise HTTPException(status_code=400, detail="No data loaded")
    return await asyncio.to_thread(map_service.refit_pixel, session, body)


@router.post("/revert-point")
async def revert_point(request: Request, x: float, y: float):
    """Give a refitted pixel back the values of the map analysis."""
    session = request.state.session
    await asyncio.to_thread(map_service.revert_pixel, session, x, y)
    return {
        "success": True,
        "message": "Reverted to original fit",
        "map_results_version": session.map_results_version,
    }


@router.get("/table")
async def get_table(request: Request, parameter: str):
    """One parameter as a grid of numbers: rows y, columns x, ``null`` where a pixel has no value."""
    table = map_table(request.state.session, parameter)
    return {"x": [float(x) for x in table.columns], "y": [float(y) for y in table.index],
            "z": map_service.grid_json(table)}


@router.post("/custom-parameter")
async def calculate_custom_parameter(request: Request, body: CustomParameterRequest):
    """A new parameter computed from the others. It follows every later refit."""
    session = request.state.session
    _results(session)
    try:
        name = map_service.add_custom_parameter(session, body.name, body.expression)
    except ExpressionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    table = session.map_results[name]
    return {
        "parameter": name,
        "x": [float(x) for x in table.columns],
        "y": [float(y) for y in table.index],
        "z": map_service.grid_json(table),
        "map_results_version": session.map_results_version,
    }


@router.delete("/custom-parameter")
async def remove_custom_parameter(request: Request, name: str):
    """Take a parameter the user made out of this map and of the next ones."""
    session = request.state.session
    _results(session)
    try:
        map_service.remove_custom_parameter(session, name)
    except ExpressionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"map_results_version": session.map_results_version}
