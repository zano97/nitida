"""End-to-end workflow test: upload → background → fit → map → heatmap → export."""
import io
import time

import pandas as pd


def test_full_workflow(client, fixtures_dir):
    # 1. Upload
    fixture = fixtures_dir / "small_map_standard.txt"
    assert fixture.exists(), f"Fixture missing: {fixture}"
    with fixture.open("rb") as f:
        resp = client.post(
            "/api/data/upload",
            files={"file": ("small.txt", f, "text/plain")},
            data={"data_format": "Standard"},
        )
    assert resp.status_code == 200
    assert resp.json()["num_spectra"] == 9

    # 2. Data info
    info = client.get("/api/data/info").json()
    assert info["loaded"] is True
    assert info["num_spectra"] == 9
    assert info["shift_range"] is not None

    # 3. Initial spectrum
    spec = client.get("/api/data/initial-spectrum").json()
    assert len(spec["raman_shift"]) == len(spec["intensity"])
    assert len(spec["raman_shift"]) > 100

    # 4. Apply background
    resp = client.post("/api/background/apply", json={
        "params": {
            "method": "polynomial", "degree": 3, "lambda_val": 1000, "ratio": 0.001,
            "iterations": 10, "window_size": 50, "num_points": 100,
            "smoothing": True, "non_negative": True,
        },
        "excluded_regions": [],
    })
    assert resp.status_code == 200
    assert resp.json()["success"] is True

    # 5. Detect peaks
    resp = client.post("/api/fitting/detect", json={
        "prominence": 0.05, "width": 3, "adaptive": True, "snr_threshold": 3.0,
    })
    assert resp.status_code == 200
    assert len(resp.json()["peaks"]) >= 2

    # 6. Fit 2 peaks
    resp = client.post("/api/fitting/fit", json={
        "num_peaks": 2, "method": "lmfit", "max_iterations": 5,
    })
    assert resp.status_code == 200
    fit = resp.json()
    assert fit["success"] is True
    assert fit["r_squared"] > 0.9
    positions = sorted(p["position"] for p in fit["peaks"])
    # Expect D-band (~1350) and G-band (~1580)
    assert 1340 < positions[0] < 1360
    assert 1570 < positions[1] < 1590

    # 7. Fit plot
    resp = client.post("/api/viz/fit-plot", json={})
    assert resp.status_code == 200
    plot = resp.json()
    assert "data" in plot
    assert "layout" in plot

    # 8. Start map analysis
    resp = client.post("/api/map/analyze", json={
        "num_peaks": 2, "method": "lmfit", "use_reference_point": True,
    })
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    # 9. Poll until complete
    for _ in range(60):
        status = client.get("/api/map/status").json()
        if status["status"] in ("completed", "error"):
            break
        time.sleep(0.5)
    assert status["status"] == "completed"

    # 10. Map results
    results = client.get("/api/map/results").json()
    for key in ("peak1_pos", "peak1_amp", "peak1_fwhm", "peak2_pos", "peak2_amp"):
        assert key in results["available_parameters"]

    # 11. Heatmap plot
    resp = client.post("/api/viz/heatmap-plot", json={
        "parameter": "peak1_pos", "colorscale": "Viridis",
        "interpolation": "None", "show_values": True, "free_zoom": False,
    })
    assert resp.status_code == 200
    assert len(resp.json()["data"]) == 1

    # 12. Surface plot
    resp = client.post("/api/viz/surface-plot", json={
        "parameter": "peak1_amp", "colorscale": "Viridis",
        "camera_preset": "Publication (45°)",
        "show_contours": False, "opacity": 1.0,
        "downsample": True, "max_points": 10000,
    })
    assert resp.status_code == 200

    # 13. Custom parameter
    resp = client.post("/api/map/custom-parameter", json={
        "expression": "peak1_amp / peak2_amp", "name": "I_D_over_I_G",
    })
    assert resp.status_code == 200
    assert resp.json()["parameter"] == "I_D_over_I_G"
    # A user-typed name with a character Excel forbids in sheet titles.
    resp = client.post("/api/map/custom-parameter", json={
        "expression": "peak1_amp / peak2_amp", "name": "I_D/I_G",
    })
    assert resp.status_code == 200

    # 14. Export CSV — one parameter (y×x grid) …
    resp = client.post("/api/viz/export-data", json={
        "format": "csv", "scope": "current", "parameter": "peak1_pos",
    })
    assert resp.status_code == 200
    assert len(resp.content) > 0

    # … and ONE file with every parameter: x, y, then a column per parameter,
    # one row per pixel.
    resp = client.post("/api/viz/export-data", json={"format": "csv", "scope": "all"})
    assert resp.status_code == 200
    wide = pd.read_csv(io.BytesIO(resp.content))
    assert list(wide.columns[:2]) == ["x", "y"]
    assert len(wide) == 9
    for name in ("peak1_pos", "peak1_amp", "peak1_fwhm", "peak2_pos", "peak2_fwhm",
                 "r_squared", "I_D_over_I_G", "I_D/I_G"):
        assert name in wide.columns, name
    assert "popt_json" not in wide.columns
    available = client.get("/api/map/results").json()["available_parameters"]
    assert list(wide.columns[2:]) == available

    # 15. Export XLSX — "All parameters" first, then a grid sheet per parameter
    resp = client.post("/api/viz/export-data", json={
        "format": "excel", "scope": "all",
    })
    assert resp.status_code == 200
    assert len(resp.content) > 1000
    sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
    assert list(sheets)[0] == "All parameters"
    assert list(sheets["All parameters"].columns) == list(wide.columns)
    assert len(sheets["All parameters"]) == 9
    assert "I_D_I_G" in sheets and "popt_json" not in sheets
    assert list(sheets)[1] == "Fit conditions"
    assert len(sheets) == 2 + len(available)

    # 16. Settings, and a preset
    assert client.post("/api/settings/current").status_code == 200
    preset = client.get("/api/settings/presets").json()["presets"]["Graphene (D+G bands)"]
    resp = client.post("/api/settings/apply", json={"settings": preset})
    assert resp.status_code == 200
    assert resp.json()["success"] is True

    # 17. Compare methods (curve_fit vs lmfit)
    resp = client.post("/api/fitting/compare", json={
        "num_peaks": 2, "method": "lmfit", "max_iterations": 5,
    })
    assert resp.status_code == 200
    cmp = resp.json()
    assert "curve_fit" in cmp
    assert "lmfit" in cmp
    assert cmp["curve_fit"]["r_squared"] > 0.9
    assert cmp["lmfit"]["r_squared"] > 0.9

    # 18. Surface plot with full label/font customization (parity with legacy)
    resp = client.post("/api/viz/surface-plot", json={
        "parameter": "peak1_pos", "colorscale": "Plasma",
        "camera_preset": "Isometric",
        "show_contours": True, "opacity": 0.9,
        "downsample": True, "max_points": 10000,
        "title": "$I_D/I_G$", "x_label": "X (μm)",
        "y_label": "Y (μm)", "z_label": "Position (cm^-1)",
        "fonts": {"title": 24, "axes": 18, "ticks": 14, "legend": 14, "colorbar": 16},
        "cmin": 1340, "cmax": 1360,
    })
    assert resp.status_code == 200
    fig = resp.json()
    # LaTeX should be converted to HTML
    assert "<sub>" in str(fig["layout"]["title"]["text"])

    # 19. Refit single point with custom initial_params (user-adjusted)
    resp = client.post("/api/map/refit-point", json={
        "x": 1.0, "y": 1.0, "num_peaks": 2, "method": "lmfit",
        "initial_params": [900, 1350, 15, 0, 1300, 1580, 15, 0, 0],
    })
    assert resp.status_code == 200
    refit = resp.json()
    assert refit["success"] is True
    assert refit["r_squared"] > 0.9
