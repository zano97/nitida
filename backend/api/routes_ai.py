"""
AI / Ollama chat API routes.

Provides endpoints for the agentic Raman research assistant powered by
a local Ollama model (gemma4:e4b). Replaces the previous Claude-based
literature search with an interactive chat interface.
"""

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse

from models.schemas import AIChatRequest, AIStatusResponse


def _find_ollama_binary() -> Optional[str]:
    """Return path to the Ollama CLI binary, or None if not installed.

    When the .app bundle is launched from Finder (vs. a terminal) its PATH is
    minimal — typically just /usr/bin and /bin. That means shutil.which() will
    MISS Homebrew installs at /opt/homebrew/bin (Apple Silicon) and
    /usr/local/bin (Intel). We search those explicitly as a fallback so the
    customer's machine "just works" regardless of launch context.
    """
    cli = shutil.which("ollama")
    if cli:
        return cli

    # Hardcoded candidate paths per platform.
    candidates: list[Path] = []
    if sys.platform == "darwin":
        candidates.extend([
            Path("/opt/homebrew/bin/ollama"),      # Homebrew on Apple Silicon
            Path("/usr/local/bin/ollama"),         # Homebrew on Intel / manual install
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
            Path("/Applications/Ollama.app/Contents/MacOS/ollama"),
        ])
    elif sys.platform.startswith("win"):
        for root in (os.environ.get("LOCALAPPDATA"), os.environ.get("PROGRAMFILES")):
            if not root:
                continue
            candidates.append(Path(root) / "Programs" / "Ollama" / "ollama.exe")
            candidates.append(Path(root) / "Ollama" / "ollama.exe")
    else:  # Linux
        candidates.extend([
            Path("/usr/local/bin/ollama"),
            Path("/usr/bin/ollama"),
            Path.home() / ".local" / "bin" / "ollama",
        ])

    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def _ollama_download_url() -> str:
    if sys.platform == "darwin":
        return "https://ollama.com/download/Ollama-darwin.zip"
    if sys.platform.startswith("win"):
        return "https://ollama.com/download/OllamaSetup.exe"
    return "https://ollama.com/download/linux"

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional imports
# ---------------------------------------------------------------------------
try:
    from ai.agent import (
        RamanAgent,
        check_ollama_running,
        check_model_available,
        pull_model_stream,
        load_model_into_memory,
        unload_model,
        MODEL_NAME,
        OLLAMA_PKG_AVAILABLE,
    )
    AGENT_AVAILABLE = True
except ImportError as e:
    logger.warning("AI agent not available: %s", e)
    AGENT_AVAILABLE = False
    OLLAMA_PKG_AVAILABLE = False
    MODEL_NAME = "gemma4:e4b"

    def check_ollama_running():
        return False

    def check_model_available():
        return False


router = APIRouter()


# ---------------------------------------------------------------------------
# GET /api/ai/status
# ---------------------------------------------------------------------------
@router.get("/status", response_model=AIStatusResponse)
async def get_ai_status(request: Request):
    """Return the current AI system status.

    Distinguishes four independent axes so the UI can drive a setup wizard:
      1. `ollama_installed` — python SDK bundled with our app.
      2. `ollama_binary_installed` — Ollama.app / ollama.exe found on the OS.
      3. `ollama_available` — server process answering on :11434.
      4. `model_pulled` / `model_loaded` — model on disk / warm in RAM.
    """
    session = request.state.session

    ollama_installed = OLLAMA_PKG_AVAILABLE
    ollama_running = check_ollama_running() if ollama_installed else False
    model_pulled = check_model_available() if ollama_running else False
    binary_installed = _find_ollama_binary() is not None

    return AIStatusResponse(
        ollama_available=ollama_running,
        ollama_installed=ollama_installed,
        ollama_binary_installed=binary_installed,
        model_loaded=session.model_loaded and ollama_running,
        model_name=MODEL_NAME,
        model_pulled=model_pulled,
        chat_history_length=len(session.chat_history),
        platform=sys.platform,
        download_url=_ollama_download_url(),
    )


@router.post("/start-server")
async def start_ollama_server():
    """Launch the local Ollama daemon and wait up to 10s for it to come up.

    Returns whether it's now responding. The wizard polls /api/ai/status
    afterwards to pick up the new state.
    """
    if check_ollama_running():
        return {"started": True, "already_running": True}

    binary = _find_ollama_binary()
    if binary is None:
        raise HTTPException(
            status_code=404,
            detail="Ollama is not installed on this system. Download it from ollama.com first.",
        )

    try:
        app_bundle = Path("/Applications/Ollama.app")
        if sys.platform == "darwin" and app_bundle.exists():
            # Official Ollama.app installs: open the bundle so launchd starts
            # it as a proper app with a menubar icon. `-g` keeps it in the
            # background so Spectra stays frontmost.
            subprocess.Popen(
                ["open", "-ga", "Ollama"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            # macOS Homebrew install, Linux, or Windows: invoke the CLI in
            # serve mode. Detach so it survives beyond this HTTP request.
            kwargs = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "stdin": subprocess.DEVNULL,
            }
            if sys.platform.startswith("win"):
                kwargs["creationflags"] = 0x00000008  # DETACHED_PROCESS
            else:
                kwargs["start_new_session"] = True
            subprocess.Popen([binary, "serve"], **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Failed to launch Ollama: {exc}")

    # Poll up to 10s — Ollama usually comes up in 1-2s.
    for _ in range(20):
        if check_ollama_running():
            return {"started": True, "already_running": False}
        time.sleep(0.5)
    return {"started": False, "already_running": False}


# ---------------------------------------------------------------------------
# POST /api/ai/load-model  (SSE stream with pull progress)
# ---------------------------------------------------------------------------
@router.post("/load-model")
async def load_model(request: Request):
    """Load the AI model. Pulls it first if not available. Returns SSE stream."""
    if not AGENT_AVAILABLE:
        raise HTTPException(status_code=503, detail="AI agent not available. Install ollama package.")

    if not check_ollama_running():
        raise HTTPException(status_code=503, detail="Ollama server is not running. Start it with 'ollama serve'.")

    session = request.state.session

    async def event_stream():
        try:
            # Check if model needs to be pulled
            if not check_model_available():
                yield _sse("status", {"message": "Downloading model...", "phase": "pull"})

                async for progress in pull_model_stream():
                    if "error" in progress:
                        yield _sse("error", {"message": progress["error"]})
                        return
                    yield _sse("pull_progress", progress)

            # Load model into memory
            yield _sse("status", {"message": "Loading model into memory...", "phase": "load"})
            success = await load_model_into_memory()

            if success:
                session.model_loaded = True
                yield _sse("status", {"message": "Model ready", "phase": "ready"})
            else:
                yield _sse("error", {"message": "Failed to load model into memory"})

            yield _sse("done", {})
        except Exception as e:
            logger.error("load_model error: %s", e)
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# POST /api/ai/unload-model
# ---------------------------------------------------------------------------
@router.post("/unload-model")
async def unload_model_endpoint(request: Request):
    """Unload the model from Ollama memory."""
    session = request.state.session

    if AGENT_AVAILABLE:
        await unload_model()

    session.model_loaded = False
    return {"success": True, "message": "Model unloaded"}


# ---------------------------------------------------------------------------
# POST /api/ai/chat  (SSE stream)
# ---------------------------------------------------------------------------
@router.post("/chat")
async def chat(request: Request, body: AIChatRequest):
    """Send a message to the AI agent. Returns SSE stream of events."""
    if not AGENT_AVAILABLE:
        raise HTTPException(status_code=503, detail="AI agent not available.")

    session = request.state.session

    if not session.model_loaded:
        raise HTTPException(status_code=400, detail="Model not loaded. Load the model first.")

    if not check_ollama_running():
        session.model_loaded = False
        raise HTTPException(status_code=503, detail="Ollama server is not running.")

    # Store material name in session for system prompt
    if body.material_name:
        session._material_name = body.material_name

    agent = RamanAgent(session)

    async def event_stream():
        try:
            async for event in agent.chat(
                user_message=body.message,
                attach_spectrum=body.attach_spectrum,
                attach_heatmap=body.attach_heatmap,
                heatmap_parameter=body.heatmap_parameter,
                attach_peaks=body.attach_peaks,
            ):
                yield _sse(event.get("type", "text"), event)
        except Exception as e:
            logger.error("chat stream error: %s", e, exc_info=True)
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# GET /api/ai/sources
# ---------------------------------------------------------------------------
@router.get("/sources")
async def get_sources(request: Request):
    """Return all collected paper sources from the chat session.

    We expose only legal metadata (title, authors, year, DOI, URL, abstract
    availability). Full-text PDFs are intentionally not fetched nor served.
    """
    session = request.state.session
    sources = []
    for i, src in enumerate(session.chat_sources):
        sources.append({
            "index": i,
            "title": src.get("title", ""),
            "authors": src.get("authors", ""),
            "year": src.get("year", ""),
            "doi": src.get("doi"),
            "url": src.get("url"),
            "has_abstract": bool(src.get("abstract")),
        })
    return {"sources": sources}


# ---------------------------------------------------------------------------
# GET /api/ai/history
# ---------------------------------------------------------------------------
@router.get("/history")
async def get_history(request: Request):
    """Return the chat history (without images to save bandwidth)."""
    session = request.state.session
    messages = []
    for msg in session.chat_history:
        m = {
            "role": msg.get("role", ""),
            "content": msg.get("content", ""),
        }
        if msg.get("images"):
            m["has_images"] = True
        messages.append(m)
    return {"messages": messages}


# ---------------------------------------------------------------------------
# DELETE /api/ai/chat
# ---------------------------------------------------------------------------
@router.delete("/chat")
async def clear_chat(request: Request):
    """Clear chat history and collected sources."""
    session = request.state.session
    session.chat_history = []
    session.chat_sources = []
    session.literature_analysis = None
    session.literature_peaks = []
    session.publications = []
    return {"success": True, "message": "Chat cleared"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sse(event_type: str, data: dict) -> str:
    """Format a Server-Sent Event."""
    return f"event: {event_type}\ndata: {json.dumps(data, default=str)}\n\n"
