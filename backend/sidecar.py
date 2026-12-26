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

# ── multiprocessing — MUST run before any heavy import ───────────────────────
# Nothing in Nitida starts processes, but a library might. In a frozen program a process of
# multiprocessing relaunches THIS binary, from the top: without freeze_support() it would fall
# through to main() and try to bind :8000 as well. In the program itself it does nothing.
import multiprocessing  # noqa: E402

multiprocessing.freeze_support()

# Serve in bundled mode (CORS locked to localhost, static frontend not mounted
# here — the frontend ships inside the Tauri app).
os.environ.setdefault("SPECTRA_BUNDLED", "1")
# Where numba keeps what it compiles for UMAP, so that only the first run waits for it. It runs what it
# finds there, and on Linux everybody can write in the temporary folder.
_CACHES = os.path.expanduser("~/.cache") if sys.platform == "linux" else tempfile.gettempdir()
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_CACHES, "nitida-numba-cache"))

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
    # before the workspaces are saved (see main.shutdown).
    # An answer that takes long must not hold up the last save of the workspaces, which
    # comes after it: the shell waits a few seconds (QUIT_GRACE in lib.rs), no longer.
    config = uvicorn.Config(backend.app, host=HOST, port=PORT, log_level="warning",
                            timeout_graceful_shutdown=1)
    server = uvicorn.Server(config)
    backend.set_server(server)
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
