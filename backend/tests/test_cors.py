"""The window may read the name that the server chose for an export: CORS must expose ``Content-Disposition``."""

import pytest


def test_cors_exposes_session_id_and_content_disposition(client):
    resp = client.inner.get("/api/data/info", headers={"Origin": "tauri://localhost"})
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "tauri://localhost"
    exposed = {h.strip().lower() for h in resp.headers["access-control-expose-headers"].split(",")}
    assert exposed == {"x-session-id", "x-session-lost", "content-disposition"}


@pytest.mark.parametrize("error, text", [(KeyError("peak9"), "unexpected went wrong (KeyError: 'peak9')"),
                                         (MemoryError(), "not enough free memory")])
def test_the_window_can_read_an_error_that_nobody_foresaw(client, monkeypatch, caplog, error, text):
    """Without CORS headers the window sees no answer at all and tells the user that the engine is not running."""
    def fails(*_args, **_kwargs):
        raise error

    monkeypatch.setattr("io_utils.binary_loader.capabilities", fails)
    resp = client.inner.get("/api/status", headers={"Origin": "tauri://localhost"})
    assert resp.status_code == 500 and text in resp.json()["detail"]
    assert resp.headers["access-control-allow-origin"] == "tauri://localhost" and resp.headers["x-session-id"]
    assert "Traceback" in caplog.text
