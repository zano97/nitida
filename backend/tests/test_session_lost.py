"""
Sessions: the data live in the memory of the backend, so the interface has to be told
when they are gone, and the desktop program must never throw them away for their age.
"""
import builtins
import time
from types import SimpleNamespace

import pytest

from services import session as sessions
from services.session import SessionManager, session_manager

SPECTRUM = "\r\n".join(["Frame 1 (Position: 0;0;0)"] + [f"{500 + i};{100 + i % 7}" for i in range(60)]).encode()
MONTH = 30 * 24 * 3600.0


def load(client):
    reply = client.post("/api/data/upload", files={"file": ("spectrum.csv", SPECTRUM)})
    assert reply.status_code == 200, reply.text


# ---------------------------------------------------------------------------
# What the interface is told
# ---------------------------------------------------------------------------

def test_first_visit_gets_a_session_without_an_alarm(client):
    reply = client.inner.get("/api/data/info")
    assert reply.headers["X-Session-ID"]
    assert "X-Session-Lost" not in reply.headers


def test_known_session_goes_on_without_an_alarm(client):
    load(client)
    known = client.session_id
    reply = client.get("/api/data/info")
    assert reply.headers["X-Session-ID"] == known
    assert "X-Session-Lost" not in reply.headers
    assert reply.json()["loaded"] is True


def test_unknown_session_gets_a_new_one_and_the_alarm(client):
    reply = client.get("/api/data/info", headers={"X-Session-ID": "from-before-the-restart"})
    assert reply.headers["X-Session-ID"] not in ("", "from-before-the-restart")
    assert reply.headers["X-Session-Lost"] == "1"
    assert reply.json()["loaded"] is False


def test_alarm_is_given_only_once(client):
    client.session_id = "from-before-the-restart"
    assert client.get("/api/data/info").headers["X-Session-Lost"] == "1"
    assert "X-Session-Lost" not in client.get("/api/data/info").headers


def test_failed_request_gives_the_alarm_too(client):
    """After a restart the first request is often one that needs the data."""
    client.session_id = "from-before-the-restart"
    reply = client.post("/api/fitting/detect", json={})
    assert reply.status_code == 400
    assert reply.headers["X-Session-Lost"] == "1"


@pytest.mark.parametrize("origin", ["tauri://localhost", "http://tauri.localhost", "http://localhost:5173"])
def test_interface_is_allowed_to_read_the_alarm(client, origin):
    reply = client.get("/api/data/info", headers={"X-Session-ID": "unknown", "Origin": origin})
    readable = {name.strip() for name in reply.headers["Access-Control-Expose-Headers"].split(",")}
    assert {"X-Session-ID", "X-Session-Lost"} <= readable


def test_expired_session_gives_the_alarm(client, monkeypatch):
    monkeypatch.setattr(session_manager, "_timeout", 3600)
    load(client)
    session_manager.get_session(client.session_id).last_accessed -= 3601
    reply = client.get("/api/data/info")
    assert reply.headers["X-Session-Lost"] == "1"
    assert reply.json()["loaded"] is False


# ---------------------------------------------------------------------------
# What is kept
# ---------------------------------------------------------------------------

def session_with_data(manager, age):
    """A session with a dataset whose last request was ``age`` seconds ago."""
    session_id = manager.create_session()
    session = manager.get_session(session_id)
    session.data = SimpleNamespace(name="a dataset")
    session.last_accessed = time.time() - age
    return session_id


def test_desktop_program_never_drops_a_dataset_for_its_age():
    manager = SessionManager(timeout_seconds=None)
    old = session_with_data(manager, MONTH)
    manager.cleanup()
    assert manager.get_session(old).data.name == "a dataset"


def test_backend_inside_the_desktop_program_has_no_timeout(monkeypatch):
    monkeypatch.setenv("SPECTRA_BUNDLED", "1")
    monkeypatch.delattr(builtins, sessions._SINGLETON_KEY)        # as in a new process
    manager = sessions.get_session_manager()
    old = session_with_data(manager, MONTH)
    manager.cleanup()
    assert manager.get_session(old) is not None


def test_shared_server_drops_a_dataset_nobody_uses():
    manager = SessionManager(timeout_seconds=3600)
    old, recent = session_with_data(manager, 3601), session_with_data(manager, 3500)
    manager.cleanup()
    assert manager.get_session(old) is None
    assert manager.get_session(recent) is not None


def test_shared_server_does_not_give_out_an_expired_dataset():
    """Also between two rounds of the cleaning."""
    manager = SessionManager(timeout_seconds=3600)
    old = session_with_data(manager, 3601)
    assert manager.get_session(old) is None


def test_every_request_makes_a_session_young_again():
    manager = SessionManager(timeout_seconds=3600)
    session_id = session_with_data(manager, 3500)
    manager.get_session(session_id)
    assert time.time() - manager.get_session(session_id).last_accessed < 60
