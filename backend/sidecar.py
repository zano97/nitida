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

# ── multiprocessing spawn safety — MUST run before any heavy import ──────────
# Map analysis uses multiprocessing.Pool with the "spawn" start method. In a
# PyInstaller one-file build each worker relaunches THIS binary, re-running this
# module from the top. Without freeze_support() the child falls through to
# main() and tries to bind :8000 ("address already in use"), so the worker never
# runs and map analysis sticks at 0%. freeze_support() detects the spawn child,
# runs its target function, and exits; in the parent process it is a no-op.
# (Ported from the legacy launcher.py, which carried the same guard.)
import multiprocessing  # noqa: E402

multiprocessing.freeze_support()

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
    import main as backend  # late import: after env is set
    import parent_watchdog

    # Die with the app even when it never gets to kill us — a crash, "End task",
    # or the updater exiting the process without running Tauri's event loop.
    # No-op unless NITIDA_PARENT_PID is set, so ./run.sh is unaffected.
    parent_watchdog.start()

    print(f"[sidecar] Nitida backend listening on http://{HOST}:{PORT}", flush=True)
    # Config + Server instead of uvicorn.run(): identical behaviour, but it hands
    # /api/shutdown a handle to stop the server gracefully. Without it the Quit
    # button signals itself, which on Windows is TerminateProcess — a hard kill
    # that orphans every multiprocessing Pool worker (see main.shutdown).
    config = uvicorn.Config(backend.app, host=HOST, port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    backend.set_server(server)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
