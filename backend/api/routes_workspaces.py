"""
Workspaces API routes: the saved analyses, open or not. One workspace is one session and its
id is the session id. The work is in ``services/workspaces.py`` and ``services/session.py``.

Plain functions, not coroutines: they read and write files, so FastAPI runs them in a thread.
"""

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from services.session import SessionData, SessionManager, get_session_manager
from services.workspaces import WorkspaceError, entry_of, overview


router = APIRouter()


class NewWorkspace(BaseModel):
    name: Optional[str] = None


class WorkspaceName(BaseModel):
    name: str


def _manager() -> SessionManager:
    manager = get_session_manager()
    if manager.store is None:
        raise HTTPException(status_code=404, detail="Workspaces are not available on this server.")
    return manager


def _unknown() -> HTTPException:
    return HTTPException(status_code=404, detail="This workspace does not exist.")


def _workspace(workspace_id: str) -> SessionData:
    """The workspace, read from the disk if it is not open."""
    try:
        session = _manager().get_session(workspace_id)
    except WorkspaceError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if session is None:
        raise _unknown()
    return session


@router.get("")
def list_workspaces():
    """Every analysis on disk or in memory, the one that changed last first."""
    return overview(get_session_manager())


@router.post("")
def create_workspace(body: Optional[NewWorkspace] = None):
    """A new empty session. It gets a folder when it gets a dataset."""
    name = (body and body.name or "").strip()
    return {"id": get_session_manager().create_session(name or None)}


@router.patch("/{workspace_id}")
def rename_workspace(workspace_id: str, body: WorkspaceName):
    """Give it a name; an empty one means the name of the file again."""
    session = _workspace(workspace_id)
    with session.lock:
        session.name = body.name.strip() or None
    session.request_save()
    return entry_of(session, session.store.size(workspace_id))


@router.post("/{workspace_id}/duplicate")
def duplicate_workspace(workspace_id: str):
    """An independent copy, saved on disk. It is not opened."""
    manager = _manager()
    session = manager.in_memory(workspace_id)
    if session is None and not manager.store.exists(workspace_id):
        raise _unknown()
    if session is not None and session.data is None:
        raise HTTPException(status_code=400, detail="This workspace is empty: load a file first.")
    try:
        return {"id": manager.store.duplicate(workspace_id, session)}
    except WorkspaceError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except OSError as exc:
        if not manager.store.exists(workspace_id):          # deleted meanwhile
            raise _unknown() from None
        raise HTTPException(status_code=500,
                            detail=f"The copy could not be saved: {manager.store.explain(exc)}") from None


@router.delete("/{workspace_id}")
def delete_workspace(workspace_id: str):
    """Delete it for good, also while its map analysis is running. Nothing but the user's own click may ask for it."""
    manager = _manager()
    try:
        found = manager.delete_session(workspace_id)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="This workspace could not be deleted: "
                                                    f"{manager.store.explain(exc)}") from None
    if not found:
        raise _unknown()
    return {"deleted": True}


@router.get("/{workspace_id}/ui")
def get_interface_state(workspace_id: str) -> Dict[str, Any]:
    """What the interface stored with the analysis: `app`, the peak table and the options, and the
    `page` that was open. The server does not look into them."""
    return _workspace(workspace_id).ui


@router.put("/{workspace_id}/ui")
def put_interface_state(workspace_id: str, body: Dict[str, Any]):
    """The keys of the body replace the stored ones, the others stay."""
    session = _workspace(workspace_id)
    with session.lock:                  # two requests at once must not lose each other's keys
        state = {**session.ui, **body}
        changed = json.dumps(state) != json.dumps(session.ui)
        if changed:
            session.ui = state
    if changed:
        session.request_save()
    return {"success": True}
