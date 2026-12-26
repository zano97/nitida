"""/api/shutdown must stop the server, not TerminateProcess the process.

On Windows os.kill(pid, SIGINT) is documented to call TerminateProcess for any
signal other than CTRL_C_EVENT/CTRL_BREAK_EVENT, so the old implementation
hard-killed the backend and left every multiprocessing Pool worker orphaned.
"""
import asyncio
import os
import signal
import sys
import time

import pytest

import main


class _FakeServer:
    """Stand-in for uvicorn.Server — only `should_exit` matters."""

    def __init__(self):
        self.should_exit = False


@pytest.fixture(autouse=True)
def _clear_server():
    yield
    main.set_server(None)


def _record_exits(monkeypatch):
    kills, exits = [], []
    monkeypatch.setattr(os, "kill", lambda *a, **kw: kills.append(a))
    monkeypatch.setattr(os, "_exit", lambda *a: exits.append(a))
    return kills, exits


def _run_shutdown():
    async def _go():
        resp = await main.shutdown()
        # The endpoint schedules the real work behind a 0.3 s flush delay.
        await asyncio.gather(*asyncio.all_tasks() - {asyncio.current_task()}, return_exceptions=True)
        return resp

    return asyncio.run(_go())


def test_shutdown_asks_uvicorn_to_exit_and_never_calls_os_kill(monkeypatch):
    fake = _FakeServer()
    main.set_server(fake)
    kills, exits = _record_exits(monkeypatch)

    assert _run_shutdown() == {"shutting_down": True}

    assert fake.should_exit is True
    assert kills == [], "must not signal itself while uvicorn can stop cleanly"
    assert exits == []


def test_shutdown_without_server_does_not_terminate_process_on_windows(monkeypatch):
    main.set_server(None)
    monkeypatch.setattr(sys, "platform", "win32")
    kills, exits = _record_exits(monkeypatch)

    _run_shutdown()

    assert kills == [], "os.kill on Windows is TerminateProcess — orphans the Pool"
    assert exits == [(0,)]


def test_shutdown_without_server_still_sigints_on_posix(monkeypatch):
    """Dev behaviour (./run.sh, no Server registered) must not change."""
    main.set_server(None)
    monkeypatch.setattr(sys, "platform", "linux")
    kills, exits = _record_exits(monkeypatch)

    _run_shutdown()

    assert kills == [(os.getpid(), signal.SIGINT)]
    assert exits == []


@pytest.mark.parametrize("problem", [None, OSError("no room on the disk")])
def test_everything_is_saved_before_the_port_closes(monkeypatch, problem):
    """A closed port tells the updater, and the shell on Windows, that they may end the engine by force."""
    fake = _FakeServer()
    main.set_server(fake)
    closing = []

    class Manager:
        def flush(self):
            time.sleep(0.05)
            closing.append(fake.should_exit)
            if problem:
                raise problem

    monkeypatch.setattr(main, "get_session_manager", Manager)
    _run_shutdown()
    assert closing == [False]
    assert fake.should_exit is True, "a save that fails must not keep the engine running"
