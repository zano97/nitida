"""Smoke tests for every router — verify endpoints exist and return 2xx."""


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["app"] == "RamanLab Pro"


def test_status(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert "lmfit_available" in body
    assert "ai_available" in body
    assert "cpu_cores" in body
    assert "session_id" in body


def test_background_methods(client):
    r = client.get("/api/background/methods")
    assert r.status_code == 200
    methods = r.json().get("methods", [])
    ids = [m["id"] for m in methods]
    for expected in ("polynomial", "arPLS", "rolling_ball", "rubberband", "SNIP"):
        assert expected in ids, f"missing background method: {expected}"


def test_colorscales(client):
    r = client.get("/api/viz/colorscales")
    assert r.status_code == 200
    body = r.json()
    assert "Viridis" in body["heatmap"]
    assert "Viridis" in body["surface"]


def test_camera_presets(client):
    r = client.get("/api/viz/camera-presets")
    assert r.status_code == 200
    presets = r.json()["presets"]
    assert "Publication (45°)" in presets
    assert "Top" in presets


def test_settings_presets(client):
    r = client.get("/api/settings/presets")
    assert r.status_code == 200
    presets = r.json()["presets"]
    assert any("Graphene" in k for k in presets.keys())
    assert any("Silicon" in k for k in presets.keys())
    assert any("Diamond" in k for k in presets.keys())


def test_ai_keys_status(client):
    r = client.get("/api/ai/keys-status")
    assert r.status_code == 200
    body = r.json()
    assert body["claude_set"] is False
    assert body["brave_set"] is False


def test_data_info_empty(client):
    r = client.get("/api/data/info")
    assert r.status_code == 200
    assert r.json()["loaded"] is False


def test_fitting_crop_clear(client):
    r = client.delete("/api/fitting/crop")
    assert r.status_code == 200
    assert r.json()["success"] is True
