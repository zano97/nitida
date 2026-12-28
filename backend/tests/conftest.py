"""Shared pytest fixtures for the Nitida backend tests."""
import os
import sys
import pathlib

import httpx
import pytest
from fastapi.testclient import TestClient

# Make sure the backend package is importable when tests are run from repo root
BACKEND_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from ai import literature, peak_lookup  # noqa: E402
from main import app  # noqa: E402


@pytest.fixture(scope="module")
def fixtures_dir() -> pathlib.Path:
    return BACKEND_ROOT / "tests" / "fixtures"


class SessionClient:
    """A TestClient that preserves X-Session-ID between requests."""

    def __init__(self, inner):
        self.inner = inner
        self.session_id = None

    def _req(self, method: str, url: str, **kwargs):
        headers = kwargs.pop("headers", {}) or {}
        if self.session_id:
            headers["X-Session-ID"] = self.session_id
        resp = self.inner.request(method, url, headers=headers, **kwargs)
        if "x-session-id" in resp.headers:
            self.session_id = resp.headers["x-session-id"]
        assert resp.status_code != 500, resp.text       # an error that nobody foresaw
        return resp

    def get(self, url, **kw):
        return self._req("GET", url, **kw)

    def post(self, url, **kw):
        return self._req("POST", url, **kw)

    def delete(self, url, **kw):
        return self._req("DELETE", url, **kw)


@pytest.fixture()
def client() -> SessionClient:
    return SessionClient(TestClient(app, base_url="http://localhost"))


@pytest.fixture()
def running() -> SessionClient:
    """The program goes on between two requests, for what it does in the background."""
    with TestClient(app, base_url="http://localhost") as inner:
        yield SessionClient(inner)


class Web:
    """The internet of a test. ``replies``: {part of an address: JSON, bytes, a status, an error, or a function of the request}."""

    def __init__(self):
        self.replies = {}
        self.asked = []
        self.pauses = dict(literature.PAUSE)            # the real ones

    async def answer(self, request: httpx.Request) -> httpx.Response:
        self.asked.append(request)
        reply = next((reply for part, reply in self.replies.items() if part in str(request.url)), httpx.ConnectError("no network"))
        if callable(reply):
            reply = reply(request)
        if hasattr(reply, "__await__"):
            reply = await reply
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, int):
            return httpx.Response(reply)
        return httpx.Response(200, content=reply) if isinstance(reply, bytes) else httpx.Response(200, json=reply)

    def asked_for(self, part: str):
        return [request for request in self.asked if part in str(request.url)]


@pytest.fixture(autouse=True)
def web(monkeypatch) -> Web:
    """No test reaches the internet, waits for its turn, or knows what another one has read."""
    web, client = Web(), httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **options: client(**{"transport": httpx.MockTransport(web.answer), **options}))
    monkeypatch.setattr(literature, "PAUSE", dict.fromkeys(literature.PAUSE, 0.0))
    literature._free_at.clear()
    literature._queues.clear()
    peak_lookup._look_ups.clear()
    return web
