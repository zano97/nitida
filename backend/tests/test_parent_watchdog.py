"""The backend must not outlive the app that launched it.

An orphaned nitida-backend keeps :8000 (so a freshly updated UI talks to the old
code) and, on Windows, keeps the installer's target DLLs memory-mapped.
"""
import os
import subprocess
import sys
import textwrap
import threading
import time
import types

import pytest

import parent_watchdog

BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Grandchild: arms the watchdog against the process it was told about, signals "armed"
# through a marker file, then blocks like a backend waiting for requests.
GRANDCHILD_SRC = textwrap.dedent(
    """
    import os, sys, time
    sys.path.insert(0, {root!r})
    import parent_watchdog
    parent_watchdog.POLL_SECONDS = 0.25
    assert parent_watchdog.start() is True
    open(os.environ["NITIDA_TEST_MARKER"], "w").close()
    time.sleep(300)
    """
)

# Throwaway parent: stands in for Nitida.exe and, as lib.rs does, tells the grandchild its
# own PID. The grandchild could not ask for it: in a virtual environment on Windows
# python.exe is a small launcher that starts the real one, and os.getppid() is that
# launcher. Prints the grandchild PID, then blocks until the test kills it outright.
PARENT_SRC = textwrap.dedent(
    """
    import os, subprocess, sys, time
    extra = {{"start_new_session": True}} if sys.platform != "win32" else {{}}
    env = {{**os.environ, "NITIDA_PARENT_PID": str(os.getpid())}}
    child = subprocess.Popen([sys.executable, "-c", {src!r}], env=env, **extra)
    print(child.pid, flush=True)
    time.sleep(300)
    """
)


def _alive(pid: int) -> bool:
    if sys.platform == "win32":  # pragma: no cover - exercised on the CI runner
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True,
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _watchdog_threads():
    return [t for t in threading.enumerate() if t.name == parent_watchdog.THREAD_NAME]


def test_sidecar_exits_when_parent_dies(tmp_path):
    marker = tmp_path / "armed"
    grandchild_src = GRANDCHILD_SRC.format(root=BACKEND_ROOT)
    env = {**os.environ, "NITIDA_TEST_MARKER": str(marker)}
    # start_new_session isolates the whole throwaway tree from pytest's own
    # process group — the watchdog's POSIX exit path is a killpg().
    extra = {"start_new_session": True} if sys.platform != "win32" else {}
    parent = subprocess.Popen(
        [sys.executable, "-c", PARENT_SRC.format(src=grandchild_src)],
        stdout=subprocess.PIPE, text=True, env=env, **extra,
    )
    try:
        grandchild = int(parent.stdout.readline().strip())
        deadline = time.time() + 30
        while not marker.exists():
            assert time.time() < deadline, "grandchild never armed the watchdog"
            time.sleep(0.1)

        parent.kill()
        parent.wait(timeout=10)

        deadline = time.time() + 15
        while _alive(grandchild):
            assert time.time() < deadline, (
                f"backend stand-in {grandchild} survived its parent"
            )
            time.sleep(0.2)
    finally:
        if parent.poll() is None:
            parent.kill()


def test_watchdog_disarmed_without_parent_pid_env(monkeypatch):
    """The guard that keeps ./run.sh and `python -m uvicorn` untouched."""
    monkeypatch.delenv("NITIDA_PARENT_PID", raising=False)
    before = _watchdog_threads()
    assert parent_watchdog.start() is False
    assert _watchdog_threads() == before


def test_watchdog_disarmed_in_multiprocessing_worker(monkeypatch):
    """A 4x4 map spawns 16 workers; none of them may start its own watchdog."""
    monkeypatch.setenv("NITIDA_PARENT_PID", str(os.getpid()))
    monkeypatch.setattr(
        parent_watchdog.multiprocessing,
        "current_process",
        lambda: types.SimpleNamespace(name="SpawnPoolWorker-1"),
    )
    before = _watchdog_threads()
    assert parent_watchdog.start() is False
    assert _watchdog_threads() == before


@pytest.mark.parametrize("value", ["", "not-a-pid", "0", "1"])
def test_watchdog_disarmed_on_junk_parent_pid(monkeypatch, value):
    monkeypatch.setenv("NITIDA_PARENT_PID", value)
    assert parent_watchdog.start() is False


@pytest.mark.parametrize("disk", ["works", "is gone"])
def test_the_last_change_is_saved_before_the_backend_ends_itself(monkeypatch, disk):
    from services import session

    calls = []

    def flush(timeout):
        calls.append(("flush", timeout))
        if disk == "is gone":
            raise OSError("No such device")

    monkeypatch.setattr(session, "get_session_manager", lambda: types.SimpleNamespace(flush=flush))
    monkeypatch.setattr(os, "getpgrp", lambda: -1, raising=False)       # no group of our own to end
    monkeypatch.setattr(os, "_exit", lambda code: calls.append(("exit", code)))
    parent_watchdog._fire()
    assert calls == [("flush", parent_watchdog.FLUSH_SECONDS), ("exit", parent_watchdog.EXIT_CODE)]
