"""
Settings API routes: export / import / apply analysis settings and presets.
Thin wrapper around io_utils/settings_manager.py.
"""

import io
import json
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import Response

from models.schemas import (
    SettingsResponse,
    SettingsImportRequest,
    PresetRequest,
)
from io_utils.settings_manager import (
    export_settings_to_json,
    import_settings_from_json,
    apply_pending_settings,
    get_built_in_presets,
)

router = APIRouter()


def _session_to_settings_dict(session) -> dict:
    """Convert a SessionData instance into the dict shape expected by
    ``export_settings_to_json``. Keeps the export logic decoupled from the
    Streamlit session_state shape."""
    return {
        "background_subtracted": session.background_subtracted,
        "background_params": session.background_params,
        "excluded_regions": session.excluded_regions,
        "is_cropped": session.crop_min is not None and session.crop_max is not None,
        "crop_params": (
            [session.crop_min, session.crop_max]
            if session.crop_min is not None and session.crop_max is not None
            else {}
        ),
        "fit_method": session.fit_method,
        "num_peaks": session.num_peaks,
        "literature_peaks": session.literature_peaks,
        "filtered_peaks": session.selected_peaks,
        "peak_source": "automatic",
        "manual_peak_mode": False,
        "peak_data_preset": [],
        "use_rigid_constraints": session.use_rigid_constraints,
        "peak_constraints": session.peak_constraints,
    }


@router.get("/presets")
async def list_presets():
    """Return the built-in presets for common materials."""
    return {"presets": get_built_in_presets()}


@router.post("/presets/load")
async def load_preset(request: Request, body: PresetRequest):
    """Load a built-in preset into pending_settings."""
    session = request.state.session
    presets = get_built_in_presets()
    if body.preset_name not in presets:
        raise HTTPException(status_code=404, detail=f"Preset '{body.preset_name}' not found")
    session.pending_settings = presets[body.preset_name]
    return SettingsResponse(
        success=True,
        message=f"Preset '{body.preset_name}' loaded into pending settings",
        settings=session.pending_settings,
    )


@router.post("/export")
async def export_settings(request: Request):
    """Export current session settings as a downloadable JSON file."""
    session = request.state.session
    settings_dict = export_settings_to_json(_session_to_settings_dict(session))
    payload = json.dumps(settings_dict, indent=2, ensure_ascii=False).encode("utf-8")
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="ramanlab_settings.json"',
        },
    )


@router.post("/import")
async def import_settings(request: Request, body: SettingsImportRequest):
    """Validate and stage a settings dict in pending_settings."""
    session = request.state.session
    success, message, validated = import_settings_from_json(body.settings)
    if not success:
        return SettingsResponse(success=False, message=message, settings=None)
    session.pending_settings = validated
    return SettingsResponse(success=True, message=message, settings=validated)


@router.post("/apply")
async def apply_settings(request: Request):
    """Merge pending_settings into the session state."""
    session = request.state.session
    if not session.pending_settings:
        raise HTTPException(status_code=400, detail="No pending settings to apply")
    success, message, updated = apply_pending_settings(
        session.pending_settings, _session_to_settings_dict(session)
    )
    if not success:
        return SettingsResponse(success=False, message=message, settings=None)
    session.apply_dict(updated)
    session.pending_settings = None
    return SettingsResponse(success=True, message=message, settings=updated)


@router.get("/current")
async def get_current_settings(request: Request):
    """Return the current session settings (for pre-filling the UI)."""
    session = request.state.session
    return {"settings": _session_to_settings_dict(session)}
