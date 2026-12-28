"""
Nitida - FastAPI Backend Server

Modes:
- Development (default, run via ./run.sh): Vite serves the frontend on :5173.
- Bundled production (SPECTRA_BUNDLED=1, set by backend/sidecar.py): the engine of the desktop app.

It opens any file by its path and asks for no password, so in both it can be reached from this computer
only, and it refuses the pages of web sites.
"""

import asyncio
import importlib
import logging
import os
import signal
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware

from services.session import get_session_manager
from utils.ascii_json import AsciiJSON


BUNDLED = os.environ.get("SPECTRA_BUNDLED") == "1"
from api.routes_data import router as data_router
from api.routes_background import router as background_router
from api.routes_fitting import router as fitting_router
from api.routes_map import router as map_router
from api.routes_visualization import router as visualization_router
from api.routes_settings import router as settings_router
from api.routes_assistant import router as assistant_router
from api.routes_mva import router as mva_router
from api.routes_workspaces import router as workspaces_router

from core.fitting import LMFIT_AVAILABLE, FitError
from core.multivariate import LIBRARIES

logger = logging.getLogger(__name__)


def _warm_up() -> None:
    """Import what the first fit needs, so that it is as quick as the others."""
    for module in ("scipy.optimize", "lmfit"):
        try:
            with LIBRARIES:
                importlib.import_module(module)
        except ImportError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    print(f"Nitida backend starting... (bundled={BUNDLED})")
    threading.Thread(target=_warm_up, daemon=True, name="warm-up").start()
    yield
    await asyncio.to_thread(get_session_manager().flush)
    print("Nitida backend shutting down...")        # last: it fails when nobody reads the output any more


VERSION = "2.2.1"

app = FastAPI(
    title="Nitida API",
    description="Advanced Raman Spectroscopy Analysis API",
    version=VERSION,
    lifespan=lifespan,
    default_response_class=AsciiJSON,
    # Hide /docs in bundled build — they're for developers, not end users.
    docs_url=None if BUNDLED else "/docs",
    redoc_url=None if BUNDLED else "/redoc",
    openapi_url=None if BUNDLED else "/openapi.json",
)

ORIGINS = [
    "http://localhost:5173",
    "http://localhost:5175",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:5175",
    "http://127.0.0.1:3000",
    # Tauri desktop webview origins (packaged app): macOS/Linux serve the UI
    # from tauri://localhost, Windows from http(s)://tauri.localhost. Without
    # these the sidecar rejects the app's requests as CORS failures, which
    # surface in the UI as a generic "network error".
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]

class UnexpectedErrors:
    """Makes an answer of an error that nobody foresaw. As it is, it leaves without CORS headers: the page takes it for
    an engine that is not running, and tells the user to close Nitida."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        begun = False

        async def watched(message):
            nonlocal begun
            begun = True
            await send(message)

        try:
            await self.app(scope, receive, watched)
        except Exception as exc:  # noqa: BLE001 - whatever it is, the user must know
            if begun or scope["type"] != "http":
                raise
            logger.exception("%s %s", scope["method"], scope["path"])
            text = "There is not enough free memory for this. Close other programs and try again." \
                if isinstance(exc, MemoryError) else \
                f"Something unexpected went wrong ({type(exc).__name__}: {exc}). If it happens again, please write to " \
                f"support.nitida@gmail.com."
            await AsciiJSON({"detail": text}, status_code=500)(scope, receive, send)


app.add_middleware(UnexpectedErrors)            # the first one added is the innermost: CORS comes round it

# CORS - allow React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Session-ID", "X-Session-Lost", "Content-Disposition"],
)


@app.exception_handler(FitError)
async def fit_error(_request: Request, exc: FitError):
    """Something the user can fix (no data, impossible limits, a crop without points)."""
    return AsciiJSON({"detail": str(exc)}, status_code=400)


# Licensing is handled client-side by the desktop app via Polar (Merchant of
# Record) — see frontend/src/api/license.ts. The local backend (sidecar) trusts
# its host app, so there is no server-side license gate here.


class SessionMiddleware:
    """Gives every request a valid session, and saves the session after it.

    A plain ASGI class: the session stays in use until the last byte of the answer is sent
    (``@app.middleware`` returns when it starts).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] == "OPTIONS":     # a browser asking about CORS
            return await self.app(scope, receive, send)
        manager, headers = get_session_manager(), Headers(scope=scope)
        origin = headers.get("Origin")
        if origin and origin not in (*ORIGINS, f"http://{headers.get('Host')}"):
            # CORS only keeps the answer from the page of a web site: a file that it sends would
            # become a workspace all the same.
            return await JSONResponse({"detail": "Only Nitida can use this."}, 403)(scope, receive, send)
        wanted = headers.get("X-Session-ID")
        session = manager.in_memory(wanted) if wanted else None
        if session is None:
            if wanted and manager.store:
                # Reading a workspace from the disk must not stop the other requests.
                _id, session = await asyncio.to_thread(manager.get_or_create_session, wanted)
            else:
                _id, session = manager.get_or_create_session()
        session_id = session.id
        scope.setdefault("state", {}).update(session_id=session_id, session=session)

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Session-ID"] = session_id
                if wanted and wanted != session_id:
                    # The backend was restarted: the interface must tell the user that the file
                    # has to be loaded again, instead of showing an empty page with no reason.
                    headers["X-Session-Lost"] = "1"
            await send(message)

        with session.in_use():
            try:
                await self.app(scope, receive, send_with_id)
            finally:
                if scope["method"] not in ("GET", "HEAD"):
                    session.request_save()


app.add_middleware(SessionMiddleware)

# Any page in a browser can send requests to 127.0.0.1 under a name of its own (DNS
# rebinding), and the list of workspaces tells it the ids. Added last: it comes first.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


# Include routers
app.include_router(data_router, prefix="/api/data", tags=["Data"])
app.include_router(background_router, prefix="/api/background", tags=["Background"])
app.include_router(fitting_router, prefix="/api/fitting", tags=["Fitting"])
app.include_router(map_router, prefix="/api/map", tags=["Map Analysis"])
app.include_router(visualization_router, prefix="/api/viz", tags=["Visualization"])
app.include_router(settings_router, prefix="/api/settings", tags=["Settings"])
app.include_router(assistant_router, prefix="/api/assistant", tags=["Assistant"])
app.include_router(mva_router, prefix="/api/mva", tags=["Multivariate"])
app.include_router(workspaces_router, prefix="/api/workspaces", tags=["Workspaces"])


@app.get("/api/status")
async def get_status(request: Request):
    """Get system status and session info."""
    from io_utils import binary_loader
    return {
        "lmfit_available": LMFIT_AVAILABLE,
        "cpu_cores": os.cpu_count(),
        "session_id": request.state.session_id,
        # Which vendor file readers this build can actually import — lets the
        # UI (and support) see at a glance what the bundle shipped with.
        "file_formats": binary_loader.capabilities(),
    }


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "app": "Nitida", "version": VERSION, "bundled": BUNDLED}


# The running uvicorn Server, registered by backend/sidecar.py. None in dev
# (`./run.sh` runs uvicorn from the command line) and in the tests.
_server = None


def set_server(server) -> None:
    """Hand /api/shutdown the uvicorn Server so it can stop it gracefully."""
    global _server
    _server = server


@app.post("/api/shutdown")
async def shutdown():
    """Gracefully stop the backend. Called by the 'Quit' button in Settings."""
    def _leave():
        if _server is not None:
            # The clean path on every platform: uvicorn runs its own shutdown,
            # the lifespan hook completes and the socket closes.
            _server.should_exit = True
            return
        # No server registered (dev / tests). NOT a graceful path on Windows:
        # os.kill() with anything but CTRL_C_EVENT/CTRL_BREAK_EVENT is documented
        # to call TerminateProcess, so signalling ourselves would do no better.
        if sys.platform == "win32":
            os._exit(0)
        else:
            os.kill(os.getpid(), signal.SIGINT)

    # Schedule the shutdown after the response flushes, so the UI sees HTTP 200.
    async def _later():
        await asyncio.sleep(0.3)
        try:
            # Saved while the port still answers: once it is closed, the updater and the shell on
            # Windows end by force what is left of the engine.
            await asyncio.to_thread(get_session_manager().flush)
        finally:
            _leave()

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
      - Windows onedir: same as `sys.executable.parent` (e.g. dist\\Nitida\\)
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
        # Right for the desktop program, whose window brings the interface with it.
        print("No frontend/dist in this bundle: only the API is served.", file=sys.stderr)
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
