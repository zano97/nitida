"""Nitida backend — Tauri sidecar entry point.

Runs the FastAPI app on a fixed loopback host/port for the desktop shell.
Unlike ``launcher.py`` (the old standalone build) this does NOT open a window
or scan for a free port — the Tauri webview is the UI, and the Rust side spawns
this process with a known host/port (see frontend/src-tauri/src/lib.rs).

PyInstaller freezes this module into the ``nitida-backend`` executable.
"""
from __future__ import annotations

import os
import sys
import tempfile

# Serve in bundled mode (CORS locked to localhost, static frontend not mounted
# here — the frontend ships inside the Tauri app).
os.environ.setdefault("SPECTRA_BUNDLED", "1")
# Writable numba JIT cache so MVA/UMAP can persist compiled kernels between runs.
os.environ.setdefault(
    "NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "nitida-numba-cache")
)

HOST = os.environ.get("NITIDA_HOST", "127.0.0.1")
PORT = int(os.environ.get("NITIDA_PORT", "8000"))


def main() -> int:
    import uvicorn
    from main import app  # late import: after env is set

    print(f"[sidecar] Nitida backend listening on http://{HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
