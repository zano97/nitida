"""
Settings API routes: save, load and apply analysis settings and presets.
The file format is in ``io_utils/settings_manager.py``.
"""

from typing import Optional

from fastapi import APIRouter, HTTPException, Request

from io_utils.settings_manager import (
    SettingsError, build_settings, get_built_in_presets, in_use, on_top_of, read_settings,
)
from models.schemas import (
    ApplySettingsRequest, CurrentSettingsRequest, SettingsResponse,
)
from services.session import SessionData

router = APIRouter()


@router.get("/presets")
async def list_presets():
    """The built-in presets for common materials."""
    return {"presets": get_built_in_presets()}


@router.post("/current")
async def current_settings(request: Request, body: Optional[CurrentSettingsRequest] = None):
    """The current settings, peak table included, as a dictionary."""
    session, body = request.state.session, body or CurrentSettingsRequest()
    fit = body.fit
    if session.data is None and session.settings_for_next_file:
        waiting = read_settings(session.settings_for_next_file)
        session, fit = SessionData(session.id), fit or waiting.fit
        session.apply_settings(waiting.session)
    return {"settings": build_settings(session, fit, body.name)}


@router.post("/apply", response_model=SettingsResponse)
async def apply_settings(request: Request, body: ApplySettingsRequest):
    """Apply what a settings file or a preset holds.

    The processing goes into the session; ``fit`` goes back to the interface, which owns
    the peak table. Without a file loaded the processing waits for the next one.
    """
    session, settings = request.state.session, body.settings
    try:
        loaded = read_settings(settings)
    except SettingsError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if session.data is None:
        session.settings_for_next_file = on_top_of(session.settings_for_next_file, settings)
        message = "Preset ready: it will be applied to the next file you load."
    else:
        session.apply_settings(loaded.session)
        settings = in_use(session, settings)
        message = "Settings applied successfully!"
    fit = {name: value for name, value in loaded.fit.model_dump(mode="json").items()
           if name in loaded.fit.model_fields_set}
    return SettingsResponse(success=True, message=message, settings=settings, fit=fit, notes=loaded.notes)
