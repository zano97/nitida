"""Smoke tests for every router — verify endpoints exist and return 2xx."""

import json
import re
from pathlib import Path


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["app"] == "Nitida"


def test_every_part_has_the_same_version(client):
    """The updater goes by the one in tauri.conf.json."""
    folder = Path(__file__).parents[2] / "frontend"
    text = {name: (folder / name).read_text("utf-8") for name in
            ("package.json", "package-lock.json", "src-tauri/tauri.conf.json", "src-tauri/Cargo.toml", "src-tauri/Cargo.lock")}
    versions = {name: json.loads(content)["version"] for name, content in text.items() if name.endswith(".json")}
    versions["Cargo.toml"] = re.search(r'^version = "(.+)"', text["src-tauri/Cargo.toml"], re.M)[1]
    versions["Cargo.lock"] = re.search(r'^name = "nitida"\nversion = "(.+)"', text["src-tauri/Cargo.lock"], re.M)[1]
    versions["main.py"] = client.get("/api/health").json()["version"]
    versions["CITATION.cff"] = re.search(r"^version: (.+)", (folder.parent / "CITATION.cff").read_text("utf-8"), re.M)[1]
    assert len(set(versions.values())) == 1, versions


def test_status(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert "lmfit_available" in body
    assert "cpu_cores" in body
    assert "session_id" in body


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
    assert presets["Top"]["y"] < 0      # from exactly above, Plotly would turn the map as it likes


def test_settings_presets(client):
    r = client.get("/api/settings/presets")
    assert r.status_code == 200
    presets = r.json()["presets"]
    assert any("Graphene" in k for k in presets.keys())
    assert any("Silicon" in k for k in presets.keys())
    assert any("Diamond" in k for k in presets.keys())


def test_data_info_empty(client):
    r = client.get("/api/data/info")
    assert r.status_code == 200
    assert r.json()["loaded"] is False


def test_fitting_crop_clear(client):
    r = client.delete("/api/fitting/crop")
    assert r.status_code == 200
    assert r.json()["success"] is True
