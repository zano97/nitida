"""The "custom parameter" box of a map: arithmetic on the fitted parameters, and nothing else.

What cannot be computed in a pixel is a gap in the map. What is not arithmetic is refused
before it runs, with a sentence the user can act on.
"""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from core.expressions import ExpressionError, evaluate, identifier, names_used

GAP = np.nan


def fitted():
    """A map of 2 rows and 3 columns. The last pixel has no fit of the first peak."""
    return {
        "peak1_amp": np.array([[100.0, 200.0, 300.0], [400.0, 0.0, GAP]]),
        "peak2_amp": np.array([[50.0, 0.0, 100.0], [-25.0, 0.0, 10.0]]),
        "peak1_fwhm": np.array([[5.0, 5.0, 13.0], [3.0, 5.0, 4.0]]),
    }


def assert_gives(expression, expected):
    result = evaluate(expression, fitted())
    np.testing.assert_allclose(result, np.broadcast_to(expected, (2, 3)), rtol=1e-12)


# ───────────────────────── arithmetic ─────────────────────────

@pytest.mark.parametrize("expression, expected", [
    ("peak1_amp / peak1_fwhm", [[20.0, 40.0, 300.0 / 13.0], [400.0 / 3.0, 0.0, GAP]]),
    ("peak1_amp - 2 * peak2_amp", [[0.0, 200.0, 100.0], [450.0, 0.0, GAP]]),
    ("(peak1_amp + 100) / 100", [[2.0, 3.0, 4.0], [5.0, 1.0, GAP]]),
    ("-peak2_amp", [[-50.0, 0.0, -100.0], [25.0, 0.0, -10.0]]),
    ("sqrt(peak1_fwhm ^ 2 - 3 ^ 2)", [[4.0, 4.0, np.sqrt(160.0)], [0.0, 4.0, np.sqrt(7.0)]]),
    ("peak1_fwhm ** 2", [[25.0, 25.0, 169.0], [9.0, 25.0, 16.0]]),
    ("7", 7.0),
])
def test_arithmetic_is_done_pixel_by_pixel(expression, expected):
    assert_gives(expression, expected)


def test_signs_copied_from_a_text_are_understood():
    assert_gives("π × peak1_fwhm ÷ 2 − 1", np.pi * fitted()["peak1_fwhm"] / 2.0 - 1.0)


@pytest.mark.parametrize("space", ["\n", "\r\n  ", "\u00a0", "\t"])
def test_a_formula_may_go_on_in_the_next_line(space):
    assert_gives(f"peak1_amp{space}/{space}peak1_fwhm{space}", fitted()["peak1_amp"] / fitted()["peak1_fwhm"])


@pytest.mark.parametrize("expression", ["peak1_amp # height\n / peak1_fwhm", "peak1_amp # peak9_amp"])
def test_a_comment_is_refused_and_does_not_hide_what_follows(expression):
    with pytest.raises(ExpressionError) as refusal:
        evaluate(expression, fitted())
    assert str(refusal.value) == "The expression cannot have a comment (#)."


def test_functions_can_be_written_as_in_numpy():
    assert_gives("np.log10(np.abs(peak1_fwhm))", np.log10(fitted()["peak1_fwhm"]))


@pytest.mark.parametrize("expression, expected", [
    ("max(peak1_amp)", 400.0), ("min(peak2_amp)", -25.0), ("sum(peak1_amp)", 1000.0),
    ("mean(peak1_amp)", 200.0), ("median(peak1_amp)", 200.0), ("std(peak1_amp)", np.sqrt(20000.0)),
])
def test_one_parameter_is_reduced_to_one_number_that_skips_the_gaps(expression, expected):
    assert_gives(expression, expected)


def test_a_map_can_be_divided_by_its_own_maximum():
    assert_gives("peak1_amp / max(peak1_amp)", [[0.25, 0.5, 0.75], [1.0, 0.0, GAP]])


def test_the_largest_of_several_parameters_is_taken_in_each_pixel():
    assert_gives("max(peak1_amp, peak2_amp)", [[100.0, 200.0, 300.0], [400.0, 0.0, 10.0]])
    assert_gives("min(peak1_amp, peak2_amp, peak1_fwhm)", [[5.0, 0.0, 13.0], [-25.0, 0.0, 4.0]])


def test_pixels_can_be_chosen_by_a_condition():
    assert_gives("where(peak2_amp > 0, peak1_amp, nan)", [[100.0, GAP, 300.0], [GAP, GAP, GAP]])
    assert_gives("(peak1_amp >= 200) * 1", [[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])


@pytest.mark.parametrize("expression, expected", [
    ("(peak1_amp > 100) & (peak2_amp > 0)", [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
    ("(peak1_amp > 300) | (peak2_amp > 0)", [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]),
    ("~(peak1_amp > 100)", [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
    ("100 < peak1_amp <= 300", [[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
    ("(peak1_amp > 100) + (peak2_amp > 0)", [[1.0, 1.0, 2.0], [1.0, 0.0, 1.0]]),
    ("-(peak1_amp > 100)", [[0.0, -1.0, -1.0], [-1.0, 0.0, 0.0]]),
    ("sum(peak1_amp > 100)", 3.0),
])
def test_conditions_can_be_combined_and_counted(expression, expected):
    assert_gives(expression, expected)


def test_a_parameter_can_be_rounded():
    assert_gives("round(peak1_fwhm / 7, 1)", [[0.7, 0.7, 1.9], [0.4, 0.7, 0.6]])
    assert_gives("round(peak1_fwhm / 2)", [[2.0, 2.0, 6.0], [2.0, 2.0, 2.0]])       # halves to the even number


# ───────────────────────── gaps ─────────────────────────

def test_division_by_zero_gives_a_gap_and_not_infinity():
    assert_gives("peak1_amp / peak2_amp", [[2.0, GAP, 3.0], [-16.0, GAP, GAP]])
    assert_gives("peak1_amp / 0", GAP)


def test_a_height_of_0_with_another_sign_is_0():
    """A table would show "-0"."""
    result = evaluate("-peak1_amp", {"peak1_amp": np.array([[0.0, 2.0]])})
    assert result.tolist() == [[0.0, -2.0]] and not np.signbit(result[0, 0])


@pytest.mark.parametrize("expression", ["log(peak2_amp)", "sqrt(-peak1_fwhm)", "peak1_fwhm ^ 1000", "1e308 * peak1_fwhm"])
def test_what_has_no_finite_value_is_a_gap(expression):
    result = evaluate(expression, fitted())
    assert np.isnan(result).any() and not np.isinf(result).any()


def test_the_answer_has_the_shape_of_the_map():
    single_row = {"peak1_amp": np.arange(5.0)[None]}
    assert evaluate("peak1_amp * 2", single_row).shape == (1, 5)
    assert evaluate("3", single_row).shape == (1, 5)


# ───────────────────────── names ─────────────────────────

def test_a_name_with_signs_is_written_with_underscores():
    assert identifier("peak1_amp") == "peak1_amp"
    assert identifier("I(D) / I(G)") == "I_D____I_G_"
    ratio = {"I(D) / I(G)": np.array([[1.0, 2.0]])}
    np.testing.assert_array_equal(evaluate("2 * I_D____I_G_", ratio), [[2.0, 4.0]])


@pytest.mark.parametrize("name", [
    "2D/G", "I(2D) / I(G)", "\u00b5 ratio", "E²g / A½", "a·b", "π ratio", "∞/2", "if", "lambda", "G−D", "τ_1", "ｗｉｄｅ", "面积", "%",
])
def test_every_name_can_be_used_in_a_formula(name):
    written = identifier(name)
    assert names_used(f"2 * {written}") == {written}
    np.testing.assert_array_equal(evaluate(f"2 * {written}", {name: np.array([[1.0, 2.0]])}), [[2.0, 4.0]])


def test_the_parameters_an_expression_needs_are_listed_without_functions_and_constants():
    assert names_used("sqrt(peak1_fwhm ^ 2) + pi * max(my_ratio, peak1_fwhm) - nan") == {"peak1_fwhm", "my_ratio"}


def test_an_unknown_name_is_reported_with_the_names_that_exist():
    with pytest.raises(ExpressionError) as refusal:
        evaluate("peak1_amp / peak7_amp", fitted())
    assert str(refusal.value) == "Unknown name 'peak7_amp'. Available: peak1_amp, peak1_fwhm, peak2_amp."


# ───────────────────────── refusals ─────────────────────────

@pytest.mark.parametrize("expression", [
    "peak1_amp.shape", "peak1_amp.__class__", "().__class__.__bases__",          # inside an object
    "__import__('os').getcwd()", "open('notes.txt')", "eval('1')",               # text
    "peak1_amp[0]", "[1, 2]", "peak1_amp * 2,5", "{1: 2}", "'text'", "True",
    "lambda: 1", "[p for p in peak1_amp]", "1 if peak1_amp else 2", "peak1_amp and 1", "(lambda: 1)()",
])
def test_everything_that_is_not_arithmetic_is_refused(expression):
    with pytest.raises(ExpressionError) as refusal:
        evaluate(expression, fitted())
    assert str(refusal.value) == "Only numbers, parameter names, arithmetic and functions are allowed."


@pytest.mark.parametrize("name", ["print", "exec", "globals", "input", "getattr", "__builtins__", "__import__", "np"])
def test_the_functions_of_python_do_not_exist(name):
    with pytest.raises(ExpressionError, match=f"^Unknown name '{name}'"):
        evaluate(f"{name}(peak1_amp)", fitted())


@pytest.mark.parametrize("expression", ["peak1_amp /", "peak1_amp peak2_amp", "(peak1_amp", "x = 3", "import os"])
def test_an_expression_that_cannot_be_read_is_shown_back(expression):
    with pytest.raises(ExpressionError) as refusal:
        evaluate(expression, fitted())
    assert str(refusal.value) == f"The expression is not valid: {expression!r}."


@pytest.mark.parametrize("expression", ["", "   "])
def test_an_empty_expression_is_reported_as_empty(expression):
    with pytest.raises(ExpressionError, match="^The expression is empty.$"):
        evaluate(expression, fitted())


@pytest.mark.parametrize("expression, needs", [
    ("where(peak1_amp > 0)", "where() needs 3 values, not 1."),
    ("mean(peak1_amp, peak2_amp)", "mean() needs 1 value, not 2."),
    ("round(peak1_amp, 1, 2)", "round() needs 1 or 2 values, not 3."),
    ("max()", "max() needs at least 1 value, not 0."),
])
def test_a_function_says_how_many_values_it_needs(expression, needs):
    with pytest.raises(ExpressionError) as refusal:
        evaluate(expression, fitted())
    assert str(refusal.value) == needs


def evaluate_in_another_process(expression, seconds):
    """An expression that hangs cannot be interrupted from within its own process."""
    code = ("import sys, numpy\n"
            "from core.expressions import ExpressionError, evaluate\n"
            "try:\n    evaluate(sys.argv[1], {'peak1_amp': numpy.ones((1, 1))})\n"
            "except ExpressionError as refusal:\n    print(refusal)\n")
    backend = pathlib.Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, "-c", code, expression], cwd=backend, timeout=seconds,
                          capture_output=True, text=True, check=True).stdout


def test_a_huge_power_is_refused_at_once():
    assert evaluate_in_another_process("peak1_amp * 9 ^ 9 ^ 9", seconds=20).strip()


@pytest.mark.parametrize("expression", [
    "10 ^ 400", "10.0 ^ 400", "1" + "0" * 400, "0 ^ -1", "peak1_amp(peak2_amp)", "mean(peak1_amp, peak2_amp)",
    "sqrt", "not peak1_amp", "round(peak1_amp, peak2_amp)", "peak1_amp > 5 & peak2_amp < 3", "1 + " * 400 + "1",
])
def test_a_refusal_is_written_for_the_user(expression):
    with pytest.raises(ExpressionError) as refusal:
        evaluate(expression, fitted())
    for word in ("int too large", "(34", "numpy", "scalar", "argument", "array"):
        assert word not in str(refusal.value)


# ───────────────────────── correct numbers, no lost results ─────────────────────────

@pytest.mark.parametrize("expression", [
    "peak1_amp / peak2_amp", "where(peak1_amp > 0, 1, 0)", "clip(peak1_amp, 0, 1)", "max(peak1_amp, peak2_amp)",
    # numpy itself would write its answer into the last one
    "maximum(peak1_amp, peak2_amp, peak1_fwhm)", "sqrt(peak1_amp, peak2_amp)", "round(peak1_amp, 0, peak2_amp)",
    "abs(peak1_amp, out=peak2_amp)",
])
def test_the_fitted_parameters_are_never_changed(expression):
    values = fitted()
    try:
        evaluate(expression, values)
    except ExpressionError:
        pass                                     # refusing it is fine too
    for name, before in fitted().items():
        np.testing.assert_array_equal(values[name], before)


@pytest.mark.parametrize("expression", ["peak1_amp", "max(peak1_amp, peak1_amp)", "peak1_amp + 0"])
def test_the_answer_is_not_a_view_of_a_fitted_parameter(expression):
    values = fitted()
    evaluate(expression, values)[:] = -1.0
    np.testing.assert_array_equal(values["peak1_amp"], fitted()["peak1_amp"])


@pytest.mark.parametrize("expression, expected", [("power(10, 19)", 1e19), ("square(10000000000)", 1e20)])
def test_large_numbers_are_right(expression, expected):
    assert_gives(expression, expected)


@pytest.mark.parametrize("sign", ["@", "is", "in"])
def test_only_signs_that_work_pixel_by_pixel_are_accepted(sign):
    square = {name: values[:, :2] for name, values in fitted().items()}
    with pytest.raises(ExpressionError):
        evaluate(f"peak1_amp {sign} peak2_amp", square)
