"""
AI / Ollama chat API routes.

Provides endpoints for the agentic Raman research assistant powered by
a local Ollama model (gemma4:e4b). Replaces the previous Claude-based
literature search with an interactive chat interface.
"""

import asyncio
import json
import logging
from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse, Response

from models.schemas import AIChatRequest, AIStatusResponse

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
    """Return the current AI system status."""
    session = request.state.session

    ollama_installed = OLLAMA_PKG_AVAILABLE
    ollama_running = check_ollama_running() if ollama_installed else False
    model_pulled = check_model_available() if ollama_running else False

    return AIStatusResponse(
        ollama_available=ollama_running,
        ollama_installed=ollama_installed,
        model_loaded=session.model_loaded and ollama_running,
        model_name=MODEL_NAME,
        model_pulled=model_pulled,
        chat_history_length=len(session.chat_history),
    )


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
    """Return all collected paper sources from the chat session."""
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
            "has_text": bool(src.get("text")),
            "has_pdf": bool(src.get("pdf_bytes")),
        })
    return {"sources": sources}


# ---------------------------------------------------------------------------
# GET /api/ai/paper-pdf/{source_index}
# ---------------------------------------------------------------------------
@router.get("/paper-pdf/{source_index}")
async def get_paper_pdf(request: Request, source_index: int):
    """Return PDF bytes for a source, downloading if needed."""
    session = request.state.session

    if source_index < 0 or source_index >= len(session.chat_sources):
        raise HTTPException(status_code=404, detail="Source not found")

    src = session.chat_sources[source_index]

    # If we already have the PDF bytes cached, return them
    if src.get("pdf_bytes"):
        return Response(
            content=src["pdf_bytes"],
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="paper_{source_index}.pdf"'},
        )

    # Try to download the PDF
    doi = src.get("doi")
    url = src.get("url")

    if not doi and not url:
        raise HTTPException(status_code=404, detail="No DOI or URL available for this paper")

    try:
        if AGENT_AVAILABLE:
            from ai.literature import download_from_scihub, download_and_extract_pdf
        else:
            raise HTTPException(status_code=503, detail="Literature module not available")

        pdf_bytes = None
        sci_hub_mirrors = [
            "https://sci-hub.se",
            "https://sci-hub.st",
            "https://sci-hub.ru",
            "https://sci-hub.red",
            "https://sci-hub.box",
        ]

        if doi:
            from ai.literature import download_from_scihub
            pdf_bytes = download_from_scihub(doi, sci_hub_mirrors)

        if not pdf_bytes and url:
            import requests
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            }
            r = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
            if r.status_code == 200 and "application/pdf" in r.headers.get("Content-Type", ""):
                pdf_bytes = r.content

        if pdf_bytes:
            src["pdf_bytes"] = pdf_bytes
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'inline; filename="paper_{source_index}.pdf"'},
            )
        else:
            raise HTTPException(status_code=404, detail="Could not download PDF for this paper")

    except HTTPException:
        raise
    except Exception as e:
        logger.error("paper-pdf download error: %s", e)
        raise HTTPException(status_code=500, detail=f"Error downloading paper: {str(e)}")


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
