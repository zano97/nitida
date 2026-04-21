"""
RamanLab Pro - FastAPI Backend Server
"""

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.session import session_manager
from licensing import manager as license_manager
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
    print("RamanLab Pro backend starting...")
    yield
    print("RamanLab Pro backend shutting down...")


app = FastAPI(
    title="RamanLab Pro API",
    description="Advanced Raman Spectroscopy Analysis API",
    version="2.0.0",
    lifespan=lifespan,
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
    return {"status": "ok", "app": "RamanLab Pro", "version": "2.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
