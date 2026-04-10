"""
AI / Literature search API routes.

Thin wrapper around ai/literature.py that exposes the literature search
workflow as a background-threaded job so the frontend can poll progress.
"""

import threading
import uuid
from fastapi import APIRouter, Request, HTTPException

from models.schemas import (
    AIKeysRequest,
    AISearchRequest,
    AIResultResponse,
    AIKeysStatusResponse,
    AIStatusResponse,
)

try:
    from ai.literature import run_literature_analysis
    LITERATURE_AVAILABLE = True
except Exception:  # pragma: no cover - optional dep
    LITERATURE_AVAILABLE = False
    run_literature_analysis = None  # type: ignore

try:
    from anthropic import Anthropic  # noqa: F401
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

router = APIRouter()


def _run_search(session, material: str, claude_key: str, brave_key: str, job_id: str):
    """Run the literature analysis in a background thread and update the session."""
    try:
        session.ai_running = True
        session.ai_progress = 0.0
        session.ai_message = "Starting literature search..."

        def _progress(msg: str, prog: float):
            session.ai_message = msg
            if prog >= 0:
                session.ai_progress = float(prog)

        analysis, peaks, publications = run_literature_analysis(  # type: ignore[misc]
            material_name=material,
            claude_api_key=claude_key,
            brave_api_key=brave_key or None,
            progress_callback=_progress,
        )

        session.literature_analysis = analysis
        session.literature_peaks = peaks or []
        session.publications = publications or []
        session.ai_progress = 1.0
        session.ai_message = "Completed"
        session.ai_running = False
    except Exception as exc:  # pragma: no cover - defensive
        session.ai_running = False
        session.ai_message = f"Error: {exc}"
        session.ai_progress = 0.0


@router.post("/keys")
async def save_keys(request: Request, body: AIKeysRequest):
    """Save Claude + Brave API keys in the session."""
    session = request.state.session
    session.claude_api_key = body.claude_api_key or ""
    session.brave_api_key = body.brave_api_key or ""
    session.api_keys_set = bool(session.claude_api_key)
    return {"success": True, "message": "API keys saved"}


@router.get("/keys-status", response_model=AIKeysStatusResponse)
async def get_keys_status(request: Request):
    """Return whether keys are set — never the keys themselves."""
    session = request.state.session
    return AIKeysStatusResponse(
        claude_set=bool(session.claude_api_key),
        brave_set=bool(session.brave_api_key),
        ai_available=ANTHROPIC_AVAILABLE and LITERATURE_AVAILABLE,
    )


@router.post("/search")
async def start_search(request: Request, body: AISearchRequest):
    """Start a literature search in a background thread."""
    session = request.state.session

    if not (ANTHROPIC_AVAILABLE and LITERATURE_AVAILABLE):
        raise HTTPException(
            status_code=503,
            detail="AI libraries not installed (anthropic, scholarly, PyPDF2, beautifulsoup4)",
        )

    if session.ai_running:
        raise HTTPException(status_code=409, detail="A literature search is already running")

    claude_key = (body.claude_api_key or session.claude_api_key).strip()
    if not claude_key:
        raise HTTPException(status_code=400, detail="Claude API key is required")

    brave_key = (body.brave_api_key or session.brave_api_key or "").strip()

    job_id = str(uuid.uuid4())
    session.ai_job_id = job_id

    thread = threading.Thread(
        target=_run_search,
        args=(session, body.material_name, claude_key, brave_key, job_id),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "message": "Literature search started"}


@router.get("/status/{job_id}", response_model=AIStatusResponse)
async def get_search_status(request: Request, job_id: str):
    session = request.state.session
    if session.ai_job_id != job_id:
        raise HTTPException(status_code=404, detail="Job not found")
    if session.ai_running:
        return AIStatusResponse(status="running", progress=session.ai_progress, message=session.ai_message)
    if session.literature_analysis is not None or session.literature_peaks:
        return AIStatusResponse(status="completed", progress=1.0, message=session.ai_message)
    return AIStatusResponse(status="error", progress=0.0, message=session.ai_message or "No results")


@router.get("/results", response_model=AIResultResponse)
async def get_results(request: Request):
    session = request.state.session
    return AIResultResponse(
        analysis=session.literature_analysis,
        peaks=session.literature_peaks or [],
        publications=session.publications or [],
        success=session.literature_analysis is not None,
        message=session.ai_message or None,
    )


@router.delete("/results")
async def clear_results(request: Request):
    session = request.state.session
    session.literature_analysis = None
    session.literature_peaks = []
    session.publications = []
    session.ai_job_id = None
    session.ai_progress = 0.0
    session.ai_message = ""
    return {"success": True, "message": "Results cleared"}
