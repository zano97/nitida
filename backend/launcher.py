"""Spectra application launcher — PyInstaller entry point.

When a customer double-clicks the .app (macOS) or the .exe (Windows), this
module is what actually runs. It:

  1. Marks the process as BUNDLED so main.py enables production behavior
     (serve frontend/dist, hide /docs, etc.).
  2. Configures numba's threading layer + cache directory BEFORE importing
     anything that uses @njit (pynndescent, umap, etc.).
  3. Picks a free local port (preferring 8765).
  4. Starts uvicorn in a background thread.
  5. Opens a native OS window (pywebview — WebKit on macOS, WebView2 on
     Windows) pointing at the local server. When the window closes, uvicorn
     shuts down cleanly.
  6. Falls back to the system browser if pywebview isn't available, so the
     app still works on exotic setups (e.g. SSH-forwarded dev).

Dev note: you can run this from source too:  `python backend/launcher.py`.
It will serve the Vite-built frontend if `frontend/dist` exists; otherwise
the UI won't load (run `npm run build` in frontend/ first).
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


# ---------------------------------------------------------------------------
# Windows GUI-mode stdout/stderr guard — MUST BE BEFORE uvicorn imports
# ---------------------------------------------------------------------------
#
# PyInstaller builds with `console=False` (required so we don't ship a black
# cmd window on Windows) set `sys.stdout = None` and `sys.stderr = None`.
# Uvicorn's default logging config calls `sys.stdout.isatty()` which raises
# `AttributeError: 'NoneType' object has no attribute 'isatty'` at startup,
# crashing the app before the window can open.
#
# Redirect to os.devnull so any stray prints are silently discarded and any
# code that calls isatty()/write() on stdout/stderr just works. We do this
# UNCONDITIONALLY because on macOS/Linux streams are already valid — the
# `sys.stdout is None` check skips the redirect there.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")


# ---------------------------------------------------------------------------
# multiprocessing spawn safety — MUST BE FIRST
# ---------------------------------------------------------------------------
#
# Map analysis uses `multiprocessing.Pool` with the `spawn` start method
# (see backend/core/map_analysis.py). On macOS + Windows that means each
# worker relaunches the bundled executable, which re-runs THIS file from
# the top. Without `freeze_support()` the child processes hit our
# `if __name__ == "__main__": main()` block and each tries to start a new
# uvicorn server + pywebview splash window — resulting in 16 duplicate
# "Spectra" Dock icons and port-binding races.
#
# Detection: a spawn child is launched with `--multiprocessing-fork` as the
# first argument (see `multiprocessing.spawn.get_command_line`). We use
# that as our "are we a child?" flag so we can:
#
#   (1) Set the macOS activation policy to Accessory BEFORE any Dock
#       icon is registered, so the workers stay invisible. This must run
#       before AppKit sees the process as a regular app.
#   (2) Call `multiprocessing.freeze_support()` which takes over the
#       process, runs the worker's target function, and calls sys.exit()
#       — so control never returns from this call in a child.
#
# It MUST run before any heavy import (numba, fastapi, webview) so that
# children exit fast without paying the cost of re-importing the whole
# scientific stack.
_IS_MP_CHILD = (
    "--multiprocessing-fork" in sys.argv
    or any("multiprocessing" in a or "resource_tracker" in a for a in sys.argv[1:3] if isinstance(a, str))
)

if _IS_MP_CHILD and sys.platform == "darwin":
    try:
        # AppKit is provided by pywebview's pyobjc dependency, so it's
        # always available in the bundled .app. Falls back silently in
        # the unlikely case it's missing — children would just briefly
        # flash a Dock icon, no functional impact.
        from AppKit import NSApplication, NSApplicationActivationPolicyAccessory  # type: ignore
        NSApplication.sharedApplication().setActivationPolicy_(
            NSApplicationActivationPolicyAccessory
        )
    except Exception:  # noqa: BLE001
        pass

import multiprocessing  # noqa: E402

multiprocessing.freeze_support()


# Mark the process BEFORE importing main, so main.py sees BUNDLED=1 and wires
# up the static-files mount and the SPA fallback.
os.environ.setdefault("SPECTRA_BUNDLED", "1")

# Make backend/ importable when launcher.py is invoked as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))


# Bumped manually on each release. Used as a subfolder in the numba cache path
# so a new binary can't accidentally load stale .nbc files compiled against an
# older version of UMAP/pynndescent (would crash or silently give wrong
# results). Keep in sync with frontend/package.json's "version" field.
APP_VERSION = "0.1.0"


def _is_main_process() -> bool:
    """True in the uvicorn/FastAPI parent, False in spawned mp workers.

    Used to suppress duplicate setup-banner logs in every multiprocessing
    worker (the Pool of 16 that map-analysis spawns would otherwise print
    the same setup lines 17×). All setup CODE still runs in workers —
    numba env vars must be configured there too — only the print() calls
    are gated.
    """
    try:
        import multiprocessing as _mp
        return _mp.current_process().name == "MainProcess"
    except Exception:  # noqa: BLE001
        return True


# ---- Numba threading ------------------------------------------------------
# We pin `NUMBA_THREADING_LAYER=workqueue` on macOS because:
#
#   - `omp` layer loads LLVM libomp.dylib which deadlocks against Apple
#     Accelerate's internal OpenMP runtime (numpy links against Accelerate).
#     Two OpenMP runtimes in one process → threads spawn but never run,
#     CPU stays at ~0%, UMAP hangs for minutes. Classic Apple Silicon gotcha.
#   - `tbb` has no Apple Silicon wheel.
#   - `workqueue` is numba's own pthread-based pool — no external OMP,
#     no Accelerate clash. Dev benchmark: 8-10× speedup on 16 cores for a
#     compute-heavy prange loop. Good enough and actually works.
#
# NUMBA_NUM_THREADS is clamped to the physical CPU count so the pool
# matches hardware. KMP_DUPLICATE_LIB_OK is defensive: if any shipped
# library (e.g. sklearn's bundled libomp.dylib) ends up loaded at some
# point, this env var prevents the classic "OMP: Error #15: Initializing
# libomp.dylib, but found libomp.dylib already initialized" abort.
_cpu_count = os.cpu_count() or 4
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(2, _cpu_count)))
if sys.platform == "darwin":
    os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# ----------------------------------------------------------------------------
# Numba cache setup
# ----------------------------------------------------------------------------
#
# UMAP (via pynndescent) uses ~50 `@njit(cache=True)` functions. We want to
# cache them across runs so the second+ UMAP is fast even across app restarts.
#
#   1. `NUMBA_CACHE_DIR` → persistent per-user dir (platformdirs). The bundle
#      ships read-only so we can't cache next to the .pyc files.
#
#   2. Pre-warm the cache at BUILD time (scripts/prewarm-numba-cache.py) and
#      ship the `.nbc`/`.nbi` inside the bundle at
#      Contents/Resources/numba-cache-prebuilt/ (macOS) or alongside the .exe
#      under numba-cache-prebuilt/ (Windows). On first launch we copy them
#      into the per-user NUMBA_CACHE_DIR so the customer's FIRST UMAP run is
#      already fast — no 30-60s "cold compile" wait.
_APP_CACHE_DIR: str | None = None


def _setup_numba_cache() -> None:
    global _APP_CACHE_DIR
    if _APP_CACHE_DIR is not None:
        return  # idempotent: multiprocessing re-imports musn't re-run setup
    try:
        import platformdirs
        cache_dir = os.path.join(
            platformdirs.user_cache_dir("Spectra", "Zanotti"),
            "numba-cache",
            APP_VERSION,
        )
    except Exception:  # noqa: BLE001
        import tempfile as _tempfile
        cache_dir = os.path.join(_tempfile.gettempdir(),
                                 "spectra-numba-cache", APP_VERSION)

    os.makedirs(cache_dir, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = cache_dir
    _APP_CACHE_DIR = cache_dir

    # Seed from bundle on first run. The build scripts drop our prebuilt
    # cache at one of:
    #   macOS  : <.app>/Contents/Resources/numba-cache-prebuilt/
    #   Windows: <Spectra>/numba-cache-prebuilt/
    # If the user cache is empty, copy the prebuilt files so the first UMAP
    # run doesn't pay the 30-60s JIT compile cost.
    if os.environ.get("SPECTRA_BUNDLED") and not os.listdir(cache_dir):
        exe_dir = Path(sys.executable).resolve().parent
        for candidate in (
            exe_dir.parent / "Resources" / "numba-cache-prebuilt",
            exe_dir / "numba-cache-prebuilt",
        ):
            if candidate.is_dir():
                try:
                    import shutil
                    shutil.copytree(candidate, cache_dir, dirs_exist_ok=True)
                    if _is_main_process():
                        print(f"[numba-cache] seeded from {candidate} → {cache_dir}",
                              file=sys.stderr)
                except Exception as exc:  # noqa: BLE001
                    if _is_main_process():
                        print(f"[numba-cache] seed failed: {exc}", file=sys.stderr)
                break

    # Log threading layer + thread count for diagnostics. With PyInstaller
    # numba's @njit decorators see real Python bytecode (unlike Nuitka),
    # so parallel=True actually works and we don't need the benchmark dance
    # that the Nuitka build carried around.
    try:
        import numba as _numba
        try:
            _numba.set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "4")))
        except Exception:  # noqa: BLE001
            pass
        if _is_main_process():
            print(
                f"[numba] cache_dir={cache_dir} "
                f"threading_layer={os.environ.get('NUMBA_THREADING_LAYER', 'default')} "
                f"num_threads={_numba.get_num_threads()}",
                file=sys.stderr,
            )
    except Exception as exc:  # noqa: BLE001
        if _is_main_process():
            print(f"[numba] setup warning: {exc}", file=sys.stderr)


_setup_numba_cache()


PREFERRED_PORT = 8765
WINDOW_TITLE = "Spectra"
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900
WINDOW_MIN_WIDTH = 960
WINDOW_MIN_HEIGHT = 640


def _find_free_port(preferred: int = PREFERRED_PORT) -> int:
    """Return PREFERRED if available, else let the OS pick one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    """Block until uvicorn is actually listening, so the UI doesn't race the
    server and show a 'connection refused' flash."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            try:
                s.connect((host, port))
                return True
            except OSError:
                time.sleep(0.1)
    return False


def main() -> int:
    port = _find_free_port()
    host = "127.0.0.1"
    url = f"http://{host}:{port}"

    # Import uvicorn + the app AFTER setting SPECTRA_BUNDLED.
    import uvicorn
    from main import app  # noqa: WPS433 — intentional late import

    # uvicorn.Server gives us programmatic shutdown via should_exit.
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)

    def run_server() -> None:
        try:
            server.run()
        except Exception as exc:  # noqa: BLE001
            print(f"Spectra server crashed: {exc}", file=sys.stderr)

    server_thread = threading.Thread(target=run_server, daemon=True)
    server_thread.start()

    if not _wait_for_port(host, port):
        print(
            f"Spectra failed to start the backend on {url} within 15s.",
            file=sys.stderr,
        )
        return 1

    print(f"Spectra started on {url}")

    # Prefer a native OS window via pywebview; fall back to system browser
    # only if the user's environment can't host a webview (unusual on
    # bundled macOS/Windows builds).
    try:
        import webview  # pywebview

        # Deliberately omit `maximized` and `fullscreen`: passing either of
        # them explicitly (even =False) disables macOS's native collection
        # behavior, which is what makes the green traffic-light button enter
        # fullscreen. We only pin `resizable=True` so resizing always works.
        webview.create_window(
            WINDOW_TITLE,
            url,
            width=WINDOW_WIDTH,
            height=WINDOW_HEIGHT,
            min_size=(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT),
            resizable=True,
        )
        # debug=False for shipping builds — customers don't get the WebKit
        # Inspector. Flip to True locally when diagnosing refit/AI/license
        # issues.
        webview.start()
    except ImportError:
        print(
            "pywebview not installed — opening in system browser instead.",
            file=sys.stderr,
        )
        webbrowser.open(url)
        try:
            server_thread.join()
        except KeyboardInterrupt:
            pass

    # Graceful shutdown: signal uvicorn to finish and wait briefly.
    server.should_exit = True
    server_thread.join(timeout=5.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
