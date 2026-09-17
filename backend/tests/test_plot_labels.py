"""Default labels built from a parameter name must stay literal.

The label formatter turns LaTeX-like text into Plotly HTML ("I_D/I_G" -> I<sub>D</sub>/...).
Applied to an identifier it mangled every default map title: "peak1_pos" was drawn as
"peak1<sub>p</sub>os" ("peak1ₚos") in the heatmap, the 3D surface and the profile cut,
on screen and in every exported PNG/SVG. Text the user types is still formatted.
"""
import pytest

from services.session import session_manager
from tests.test_export_data import _synthetic_map_results


@pytest.fixture()
def map_client(client):
    assert client.get("/api/data/info").status_code == 200
    session_manager.get_session(client.session_id).map_results = _synthetic_map_results()
    return client


def _title(fig):
    t = fig["layout"]["title"]
    return t["text"] if isinstance(t, dict) else t


def test_heatmap_default_title_and_colorbar_are_the_literal_parameter_name(map_client):
    r = map_client.post("/api/viz/heatmap-plot", json={"parameter": "peak1_pos"})
    assert r.status_code == 200, r.text
    fig = r.json()
    assert _title(fig) == "peak1_pos"
    assert fig["data"][0]["colorbar"]["title"]["text"] == "peak1_pos"
    assert "<sub>" not in r.text


def test_heatmap_user_label_is_still_latex_formatted(map_client):
    r = map_client.post("/api/viz/heatmap-plot", json={
        "parameter": "ratio_p1_p2", "title": "$I_D/I_G$", "colorbar_label": "I_{2D}"})
    assert r.status_code == 200, r.text
    fig = r.json()
    assert _title(fig) == "I<sub>D</sub>/I<sub>G</sub>"
    assert fig["data"][0]["colorbar"]["title"]["text"] == "I<sub>2D</sub>"


def test_default_label_markup_is_escaped(map_client):
    r = map_client.post("/api/viz/heatmap-plot", json={"parameter": "I_D/I_G"})
    assert r.status_code == 200, r.text
    assert _title(r.json()) == "I_D/I_G"


def test_surface_default_title_and_z_axis_are_literal(map_client):
    r = map_client.post("/api/viz/surface-plot", json={"parameter": "peak2_fwhm"})
    assert r.status_code == 200, r.text
    fig = r.json()
    assert _title(fig) == "peak2_fwhm"
    assert fig["layout"]["scene"]["zaxis"]["title"]["text"] == "peak2_fwhm"
