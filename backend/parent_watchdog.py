"""Exit by ourselves when the app that launched us is gone.

The Tauri shell kills the backend on its way out (frontend/src-tauri/src/lib.rs),
and on Windows a job object guarantees it even when the shell never gets to run
code (a panic, "End task", or the updater's std::process::exit(0)). POSIX has no
job object, so there the backend watches its own parent instead — and on every
platform this is the last line of defence against an orphaned nitida-backend
holding :8000 and making a freshly updated UI talk to the old code.

Armed ONLY when NITIDA_PARENT_PID is in the environment. The Rust side sets it;
``python -m uvicorn`` and ./run.sh do not, so a developer's server is never
touched. Cheap by design: a blocking wait on Windows, a 2 s getppid() poll on
POSIX — no psutil, no busy loop.
"""
from __future__ import annotations

import multiprocessing
import os
import signal
import sys
import threading
import time

THREAD_NAME = "nitida-parent-watchdog"

# POSIX only. Long on purpose: the parent dying is not an event we need to react
# to in milliseconds, and this thread lives for the whole process lifetime.
POLL_SECONDS = 2.0

# How long the last save may take. The port must be free again for the next start.
FLUSH_SECONDS = 5.0

# Exit code the backend uses when the watchdog fires, so an orphan death is
# distinguishable from a crash in the logs.
EXIT_CODE = 3


def _parent_pid() -> int | None:
    raw = os.environ.get("NITIDA_PARENT_PID")
    if not raw:
        return None
    try:
        pid = int(raw)
    except ValueError:
        return None
    # <= 1 would mean "init", i.e. we are already orphaned or the value is junk.
    return pid if pid > 1 else None


def start() -> bool:
    """Arm the watchdog. Returns True only if a watcher thread was started."""
    ppid = _parent_pid()
    if ppid is None:
        return False
    # A process that a library starts with multiprocessing imports the backend from the
    # top again. Only the main process watches: it is the group leader, so when it goes
    # the others go with it.
    if multiprocessing.current_process().name != "MainProcess":
        return False
    try:
        threading.Thread(
            target=_watch, args=(ppid,), name=THREAD_NAME, daemon=True
        ).start()
    except Exception:  # noqa: BLE001 — a watchdog must never break startup
        return False
    return True


def _watch(ppid: int) -> None:
    try:
        gone = _wait_windows(ppid) if sys.platform == "win32" else _wait_posix(ppid)
    except Exception:  # noqa: BLE001
        return  # can't watch → stay alive; the shell's own teardown still applies
    if gone:
        _fire()


def _wait_windows(ppid: int) -> bool:
    """Block until the parent handle signals. Opened ONCE, so a later PID reuse
    can never make us wait on the wrong process."""
    import ctypes

    SYNCHRONIZE = 0x0010_0000
    INFINITE = 0xFFFF_FFFF
    WAIT_OBJECT_0 = 0x0000_0000

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    handle = kernel32.OpenProcess(SYNCHRONIZE, 0, ppid)
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, INFINITE) == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


def _wait_posix(ppid: int) -> bool:
    """Poll until we are reparented. getppid() only ever changes to init/launchd,
    which is unambiguous — unlike kill(ppid, 0), which a recycled PID would pass.
    """
    while os.getppid() == ppid:
        time.sleep(POLL_SECONDS)
    return True


def _fire() -> None:
    try:
        # The last change of an open workspace may not be on the disk yet.
        from services.session import get_session_manager

        get_session_manager().flush(timeout=FLUSH_SECONDS)
    except Exception:  # noqa: BLE001
        pass
    try:                        # stderr may have gone with the app
        print("[watchdog] the Nitida app is gone — stopping the backend", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        # Take our own children with us. Only safe when we really are the group
        # leader (Rust spawns us with process_group(0)); otherwise the group
        # holds processes that are not ours to kill.
        if hasattr(os, "killpg") and os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    os._exit(EXIT_CODE)
