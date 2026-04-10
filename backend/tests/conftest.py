"""Shared pytest fixtures for the RamanLab Pro backend tests."""
import os
import sys
import pathlib

import pytest
from fastapi.testclient import TestClient

# Make sure the backend package is importable when tests are run from repo root
BACKEND_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from main import app  # noqa: E402


@pytest.fixture(scope="module")
def fixtures_dir() -> pathlib.Path:
    return BACKEND_ROOT / "tests" / "fixtures"


@pytest.fixture()
def client() -> TestClient:
    """A TestClient that preserves X-Session-ID between requests."""
    c = TestClient(app)

    class _SessionClient:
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
            return resp

        def get(self, url, **kw):
            return self._req("GET", url, **kw)

        def post(self, url, **kw):
            return self._req("POST", url, **kw)

        def delete(self, url, **kw):
            return self._req("DELETE", url, **kw)

    return _SessionClient(c)
