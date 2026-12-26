"""A label built from the name of a parameter must stay literal.

The label formatter turns LaTeX-like text into Plotly HTML ("I_D/I_G" -> I<sub>D</sub>/...).
Applied to an identifier it would mangle it: "peak1_pos" would be drawn as "peak1ₚos".
Text the user types is formatted; a title is there only if the user typed one.
"""
import pytest

from services.session import session_manager
from tests.test_export_data import _synthetic_map_results


@pytest.fixture()
def figure(client):
    assert client.get("/api/data/info").status_code == 200
    session_manager.get_session(client.session_id).map_results = _synthetic_map_results()

    def ask(plot, **body):
        reply = client.post(f"/api/viz/{plot}-plot", json=body)
        assert reply.status_code == 200, reply.text
        return reply.json()
    return ask


@pytest.mark.parametrize("parameter", ["peak1_pos", "I_D/I_G"])
def test_colour_bar_and_axis_have_the_literal_name_and_no_title_repeats_it(figure, parameter):
    heatmap = figure("heatmap", parameter=parameter)
    assert heatmap["data"][0]["colorbar"]["title"]["text"] == parameter
    surface = figure("surface", parameter=parameter)
    assert surface["layout"]["scene"]["zaxis"]["title"]["text"] == parameter
    cut = figure("profile-cut", parameter=parameter, mode="mean_x")
    assert cut["layout"]["yaxis"]["title"]["text"] == parameter
    for fig in (heatmap, surface, cut):
        assert not fig["layout"].get("title", {}).get("text")


def test_what_the_user_types_is_formatted(figure):
    typed = {"parameter": "ratio_p1_p2", "title": "$I_D/I_G$"}
    heatmap = figure("heatmap", **typed, colorbar_label="I_{2D}")
    assert heatmap["data"][0]["colorbar"]["title"]["text"] == "I<sub>2D</sub>"
    for fig in (heatmap, figure("surface", **typed)):
        assert fig["layout"]["title"]["text"] == "I<sub>D</sub>/I<sub>G</sub>"
