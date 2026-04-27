"""
Spectra - FastAPI Backend Server

Modes:
- Development (default, run via ./run.sh): CORS permissive, Vite serves the frontend on :5173.
- Bundled production (SPECTRA_BUNDLED=1, set by backend/launcher.py when the Nuitka
  binary starts): serves frontend/dist as static files, restricts CORS to localhost only.
"""

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from services.session import session_manager
from licensing import manager as license_manager


BUNDLED = os.environ.get("SPECTRA_BUNDLED") == "1"
from api.routes_data import router as data_router
from api.routes_background import router as background_router
from api.routes_fitting import router as fitting_router
from api.routes_map import router as map_router
from api.routes_visualization import router as visualization_router
from api.routes_settings import router as settings_router
from api.routes_ai import router as ai_router
from api.routes_mva import router as mva_router
from api.routes_license import router as license_router

# Check optional dependencies
try:
    from lmfit import Model
    LMFIT_AVAILABLE = True
except ImportError:
    LMFIT_AVAILABLE = False

try:
    from ai.agent import OLLAMA_PKG_AVAILABLE, check_ollama_running
    AI_AVAILABLE = OLLAMA_PKG_AVAILABLE
except ImportError:
    AI_AVAILABLE = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    print(f"Spectra backend starting... (bundled={BUNDLED})")
    yield
    print("Spectra backend shutting down...")


app = FastAPI(
    title="Spectra API",
    description="Advanced Raman Spectroscopy Analysis API",
    version="2.0.0",
    lifespan=lifespan,
    # Hide /docs in bundled build — they're for developers, not end users.
    docs_url=None if BUNDLED else "/docs",
    redoc_url=None if BUNDLED else "/redoc",
    openapi_url=None if BUNDLED else "/openapi.json",
)

# CORS - allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5175",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5175",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Session-ID"],
)


# License gate — runs BEFORE the session middleware so an unlicensed app
# can't even spin up sessions. Whitelists health checks and the license
# endpoints themselves (otherwise the user can't activate).
_LICENSE_BYPASS_PATHS = {"/api/health"}
_LICENSE_BYPASS_PREFIXES = ("/api/license/",)


@app.middleware("http")
async def license_middleware(request: Request, call_next):
    path = request.url.path
    if (
        request.method == "OPTIONS"
        or not path.startswith("/api/")
        or path in _LICENSE_BYPASS_PATHS
        or any(path.startswith(p) for p in _LICENSE_BYPASS_PREFIXES)
    ):
        return await call_next(request)

    status = license_manager.get_status()
    if status.state != "VALID":
        return JSONResponse(
            status_code=403,
            content={
                "error": "LICENSE_INVALID",
                "state": status.state,
                "detail": status.message,
            },
        )
    return await call_next(request)


# Session middleware
@app.middleware("http")
async def session_middleware(request: Request, call_next):
    """Ensure every request has a valid session."""
    session_id = request.headers.get("X-Session-ID")

    if session_id:
        session = session_manager.get_session(session_id)
        if session is None:
            # Session expired, create new one
            session_id = session_manager.create_session()
            session = session_manager.get_session(session_id)
    else:
        session_id = session_manager.create_session()
        session = session_manager.get_session(session_id)

    request.state.session_id = session_id
    request.state.session = session

    response = await call_next(request)
    response.headers["X-Session-ID"] = session_id
    return response


# Include routers
app.include_router(data_router, prefix="/api/data", tags=["Data"])
app.include_router(background_router, prefix="/api/background", tags=["Background"])
app.include_router(fitting_router, prefix="/api/fitting", tags=["Fitting"])
app.include_router(map_router, prefix="/api/map", tags=["Map Analysis"])
app.include_router(visualization_router, prefix="/api/viz", tags=["Visualization"])
app.include_router(settings_router, prefix="/api/settings", tags=["Settings"])
app.include_router(ai_router, prefix="/api/ai", tags=["AI"])
app.include_router(mva_router, prefix="/api/mva", tags=["Multivariate"])
app.include_router(license_router, prefix="/api/license", tags=["License"])


@app.get("/api/status")
async def get_status(request: Request):
    """Get system status and session info."""
    return {
        "lmfit_available": LMFIT_AVAILABLE,
        "ai_available": AI_AVAILABLE,
        "cpu_cores": os.cpu_count(),
        "session_id": request.state.session_id,
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "app": "Spectra", "version": "2.0.0", "bundled": BUNDLED}


@app.post("/api/system/open-url")
async def open_url_in_system_browser(body: dict):
    """Open a URL in the user's default system browser.

    pywebview's internal WebView intentionally doesn't follow `target="_blank"`
    links to the OS browser — anchors and `window.open` are captured inside
    the app window. For external destinations (e.g. the Ollama download page)
    the frontend calls this endpoint which uses Python's `webbrowser.open()`,
    which always delegates to the system's default browser.
    """
    import webbrowser as _webbrowser
    url = (body or {}).get("url", "")
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        return JSONResponse({"ok": False, "error": "invalid url"}, status_code=400)
    try:
        _webbrowser.open(url, new=2)
        return {"ok": True}
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/shutdown")
async def shutdown():
    """Gracefully stop the backend. Called by the 'Quit' button in Settings."""
    # Schedule the shutdown after the response flushes, so the UI sees HTTP 200.
    async def _later():
        await asyncio.sleep(0.3)
        # SIGINT is supported on both Unix and Windows and cleanly triggers uvicorn's
        # own shutdown handler (unlike os._exit which would leave file handles dirty).
        os.kill(os.getpid(), signal.SIGINT)

    asyncio.create_task(_later())
    return {"shutting_down": True}


# ---------------------------------------------------------------------------
# Frontend static files (bundled production only)
# ---------------------------------------------------------------------------
# In dev we rely on Vite on :5173; in a Nuitka bundle the launcher sets
# SPECTRA_BUNDLED=1 and we mount the pre-built frontend as static files.

def _find_frontend_dist() -> Path | None:
    """Locate frontend/dist — works in PyInstaller bundles (Windows + macOS),
    Nuitka bundles (legacy), and dev mode running launcher.py from source.

    PyInstaller exposes the bundle root as `sys._MEIPASS`:
      - Windows onedir: same as `sys.executable.parent` (e.g. dist\\Spectra\\)
      - macOS .app:    Contents/Frameworks/ (datas live here by default)
    Check `_MEIPASS` FIRST so PyInstaller builds pick it up unambiguously.
    """
    candidates: list[Path] = []

    # PyInstaller bundle root (onedir + onefile).
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "frontend" / "dist")

    # Fallbacks for layouts where frontend/dist was copied next to the exe
    # (some Nuitka bundles, user reshuffling, etc.)
    candidates.append(Path(sys.executable).resolve().parent / "frontend" / "dist")
    candidates.append(Path(sys.executable).resolve().parent.parent / "Resources" / "frontend" / "dist")

    # Dev mode: backend/main.py → repo root/frontend/dist
    candidates.append(Path(__file__).resolve().parent.parent / "frontend" / "dist")

    return next((p for p in candidates if (p / "index.html").exists()), None)


if BUNDLED:
    dist = _find_frontend_dist()
    if dist is None:
        print(
            "WARNING: frontend/dist not found — the bundled build seems broken. "
            "API routes will still work, but the UI won't load.",
            file=sys.stderr,
        )
    else:
        # Serve /assets/* (JS/CSS chunks) and any other static asset directly.
        app.mount(
            "/assets",
            StaticFiles(directory=str(dist / "assets")),
            name="assets",
        )

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            """Serve index.html for any non-API route — React Router handles the rest."""
            if full_path.startswith("api/"):
                # FastAPI normally catches these before us, but be defensive.
                return JSONResponse({"error": "not found"}, status_code=404)
            candidate = dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
