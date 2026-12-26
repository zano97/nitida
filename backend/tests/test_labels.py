"""Labels typed by the user, as the plots write them."""

import pytest

from utils.latex import format_latex_for_plotly


@pytest.mark.parametrize("typed, shown", [
    ("Raman shift (cm^-1)", "Raman shift (cm<sup>-1</sup>)"),
    ("$I_D/I_G$", "I<sub>D</sub>/I<sub>G</sub>"),
    ("I_{2D}/I_G", "I<sub>2D</sub>/I<sub>G</sub>"),
    ("A_1g and E_2g", "A<sub>1</sub>g and E<sub>2</sub>g"),
    ("E^1_2g", "E<sup>1</sup><sub>2</sub>g"),
    ("MoS_2 film, 10^12 cm^{-2}", "MoS<sub>2</sub> film, 10<sup>12</sup> cm<sup>-2</sup>"),
    ("Al_2O_3", "Al<sub>2</sub>O<sub>3</sub>"),
    ("\\alpha_1", "α<sub>1</sub>"),
])
def test_scientific_notation(typed, shown):
    assert format_latex_for_plotly(typed) == shown


@pytest.mark.parametrize("name", ["MoS2_NBD_film_map2_5", "sample_a_b", "MoS2_532nm", "scan_2_10", "D_band", "I_max"])
def test_a_file_name_stays_as_it_is(name):
    assert format_latex_for_plotly(name) == name
