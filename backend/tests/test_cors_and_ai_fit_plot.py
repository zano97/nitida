"""Two small follow-ups of the tester-bug review round.

* CORS must expose ``Content-Disposition`` (next to ``X-Session-ID``): without it
  the webview cannot read the file name the server chose for an export.
* The AI assistant's fit image is a small 800×500 PNG; the residual strip that the
  Fit page now shows by default would cramp it, so that ONE call site opts out.
"""
import plotly.graph_objects as go

from services.session import session_manager


def test_cors_exposes_session_id_and_content_disposition(client):
    resp = client.inner.get("/api/data/info", headers={"Origin": "tauri://localhost"})
    assert resp.status_code == 200
    assert resp.headers["access-control-allow-origin"] == "tauri://localhost"
    exposed = {h.strip().lower() for h in resp.headers["access-control-expose-headers"].split(",")}
    assert exposed == {"x-session-id", "content-disposition"}


def _upload_and_fit(client, fixtures_dir):
    with (fixtures_dir / "small_map_standard.txt").open("rb") as f:
        resp = client.post(
            "/api/data/upload",
            files={"file": ("small.txt", f, "text/plain")},
            data={"data_format": "Standard"},
        )
    assert resp.status_code == 200
    resp = client.post("/api/fitting/fit", json={
        "num_peaks": 2, "method": "lmfit", "max_iterations": 5,
    })
    assert resp.status_code == 200 and resp.json()["success"] is True


def test_ai_fit_image_has_no_residual_strip(client, fixtures_dir, monkeypatch):
    import api.routes_visualization as viz
    from ai.agent import _generate_fit_plot_png

    _upload_and_fit(client, fixtures_dir)
    session = session_manager.get_session(client.session_id)

    seen = {}
    real_builder = viz._build_fit_figure

    def spy(*args, **kwargs):
        seen["show_residuals"] = kwargs.get("show_residuals", args[5] if len(args) > 5 else None)
        seen["fig"] = real_builder(*args, **kwargs)
        return seen["fig"]

    def fake_to_image(self, *args, **kwargs):  # no kaleido round-trip in a unit test
        seen["image_kwargs"] = kwargs
        return b"\x89PNG"

    monkeypatch.setattr(viz, "_build_fit_figure", spy)
    monkeypatch.setattr(go.Figure, "to_image", fake_to_image)

    assert _generate_fit_plot_png(session) == b"\x89PNG"

    assert seen["show_residuals"] is False
    fig = seen["fig"]
    assert "Residuals" not in [t.name for t in fig.data]
    layout = fig.to_plotly_json()["layout"]
    assert "xaxis2" not in layout and "yaxis2" not in layout  # single-row figure
    assert (layout["width"], layout["height"]) == (800, 500)
    assert layout["xaxis"]["title"]["text"]  # the x title stays on the only axis
    assert seen["image_kwargs"] == {"format": "png", "scale": 2}
