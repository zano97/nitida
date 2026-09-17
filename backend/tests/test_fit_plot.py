"""Fit figure: the residual panel (tester bug B2) and its show_residuals switch.

Before this, ``_build_fit_figure`` accepted ``show_residuals`` and ignored it, so
the Fit page showed R²/χ² but never a residuals plot.
"""
import math

import pytest


BG_PARAMS = {
    "method": "polynomial", "degree": 3, "lambda_val": 1000, "ratio": 0.001,
    "iterations": 10, "window_size": 50, "num_points": 100,
    "smoothing": True, "non_negative": True,
}


def _upload_and_fit(client, fixtures_dir, with_background: bool):
    fixture = fixtures_dir / "small_map_standard.txt"
    with fixture.open("rb") as f:
        resp = client.post(
            "/api/data/upload",
            files={"file": ("small.txt", f, "text/plain")},
            data={"data_format": "Standard"},
        )
    assert resp.status_code == 200

    if with_background:
        resp = client.post("/api/background/apply", json={
            "params": BG_PARAMS, "excluded_regions": [],
        })
        assert resp.status_code == 200

    resp = client.post("/api/fitting/fit", json={
        "num_peaks": 2, "method": "lmfit", "max_iterations": 5,
    })
    assert resp.status_code == 200
    fit = resp.json()
    assert fit["success"] is True
    return fit


def _names(plot):
    return [t.get("name") for t in plot["data"]]


@pytest.mark.parametrize("with_background", [True, False])
def test_fit_plot_has_residual_panel(client, fixtures_dir, with_background):
    fit = _upload_and_fit(client, fixtures_dir, with_background)

    resp = client.post("/api/viz/fit-plot", json={})  # show_residuals defaults to True
    assert resp.status_code == 200
    plot = resp.json()
    layout = plot["layout"]

    res = [t for t in plot["data"] if t.get("name") == "Residuals"]
    assert len(res) == 1
    res = res[0]
    # Bottom row of a shared-x subplot
    assert res["xaxis"] == "x2" and res["yaxis"] == "y2"
    assert res["showlegend"] is False
    assert len(res["y"]) == len(fit["raman_shift"]) == len(res["x"])
    assert all(v is not None and math.isfinite(v) for v in res["y"])

    # Exactly the residual the fit endpoint reports. The fixture is a 3x3 map with
    # no user-picked sample, so the fit runs on the map CENTRE; the figure used to
    # fall back to the FIRST pixel and would have shown a bogus residual here.
    assert res["y"] == pytest.approx(fit["residuals"], rel=1e-9, abs=1e-6)
    assert res["x"] == pytest.approx(fit["raman_shift"])
    data_trace = next(t for t in plot["data"] if t.get("name") == "Experimental Data")
    total = next(t for t in plot["data"] if t.get("name") == "Total Fit")
    if not with_background:
        assert data_trace["y"] == pytest.approx(fit["intensity"], rel=1e-9, abs=1e-6)
        assert total["y"] == pytest.approx(fit["fitted"], rel=1e-9, abs=1e-6)
    # The two panels agree with each other: dots − Total Fit IS the residual strip,
    # with or without the background put back under both.
    gap = [d - f for d, f in zip(data_trace["y"], total["y"])]
    assert gap == pytest.approx(res["y"], rel=1e-9, abs=1e-6)

    # Everything else stays on the top row
    for t in plot["data"]:
        if t.get("name") != "Residuals":
            assert t.get("yaxis", "y") == "y"

    assert layout["xaxis"]["matches"] == "x2"
    assert layout["yaxis2"]["domain"][1] <= 0.26
    assert layout["yaxis"]["domain"][0] >= 0.26

    # The x title moves to the bottom axis; the hidden top axis carries none
    assert "Raman" in layout["xaxis2"]["title"]["text"]
    assert not (layout["xaxis"].get("title") or {}).get("text")
    assert layout["yaxis2"]["title"]["text"] == "Residual"

    # Zero reference: axis zero line, a dashed y=0 shape, symmetric range
    assert layout["yaxis2"]["zeroline"] is True
    assert any(s.get("yref") == "y2" and s.get("y0") == 0 and s.get("y1") == 0
               for s in layout.get("shapes", []))
    lo, hi = layout["yaxis2"]["range"]
    assert lo == pytest.approx(-hi) and hi > 0
    assert hi >= max(abs(v) for v in res["y"])

    # Row 2 is styled explicitly (the frontend theme only touches xaxis/yaxis)
    assert layout["xaxis2"]["tickfont"]["color"] == "#000000"
    assert layout["yaxis2"]["tickfont"]["color"] == "#000000"
    assert layout["height"] == 720

    assert ("Polynomial Background" in _names(plot)) is with_background


def test_fit_plot_without_residuals_is_single_row(client, fixtures_dir):
    _upload_and_fit(client, fixtures_dir, with_background=True)

    resp = client.post("/api/viz/fit-plot", json={"show_residuals": False})
    assert resp.status_code == 200
    plot = resp.json()
    layout = plot["layout"]

    assert "Residuals" not in _names(plot)
    assert "xaxis2" not in layout and "yaxis2" not in layout
    assert not layout.get("shapes")
    assert all("yaxis" not in t and "xaxis" not in t for t in plot["data"])
    assert "Raman" in layout["xaxis"]["title"]["text"]
    assert layout["height"] == 600
    for name in ("Experimental Data", "Total Fit", "Peak 1", "Peak 2"):
        assert name in _names(plot)


def test_fit_plot_labels_and_fonts_reach_the_bottom_axis(client, fixtures_dir):
    _upload_and_fit(client, fixtures_dir, with_background=False)

    resp = client.post("/api/viz/fit-plot", json={
        "x_label": "Shift", "y_label": "Counts",
        "fonts": {"title": 30, "axes": 21, "ticks": 13, "legend": 12, "colorbar": 12},
    })
    assert resp.status_code == 200
    layout = resp.json()["layout"]
    assert layout["xaxis2"]["title"]["text"] == "Shift"
    assert layout["yaxis"]["title"]["text"] == "Counts"
    assert layout["xaxis2"]["title"]["font"]["size"] == 21
    assert layout["yaxis2"]["title"]["font"]["size"] == 21
    assert layout["xaxis2"]["tickfont"]["size"] == 13
    assert layout["yaxis2"]["tickfont"]["size"] == 13


def test_export_figure_html_follows_show_residuals(client, fixtures_dir):
    """HTML export needs no image engine, so it exercises the rebuilt figure."""
    _upload_and_fit(client, fixtures_dir, with_background=True)

    def export(plot_type, request_body):
        return client.post("/api/viz/export-figure", json={
            "plot_type": plot_type, "format": "html", "request_body": request_body,
        })

    resp = export("fit", {"show_residuals": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert b"Residuals" in resp.content
    # The export is now built from the same inputs as the on-screen figure
    assert b"Polynomial Background" in resp.content

    resp = export("fit", {"show_residuals": False})
    assert resp.status_code == 200
    assert b"Residuals" not in resp.content

    resp = export("publication_fit", {"show_residuals": True})
    assert resp.status_code == 200
    assert b"Residuals" not in resp.content
