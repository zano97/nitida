"""
Arithmetic on map parameters: what the "custom parameter" box accepts.

    peak1_amp / peak2_amp
    sqrt(peak1_fwhm ^ 2 - 3 ^ 2)
    where((r_squared > 0.9) & (peak1_amp > 50), peak1_pos, nan)
    peak1_amp / max(peak1_amp)

Names are the parameters of the map; ``max``, ``mean``... of one parameter is a
single number for the whole map and skips the pixels without a result.

Python only reads the text. The arithmetic is done here, from the tables below, on
floating-point grids: nothing else can run, and no step costs more than one operation
per pixel (Python itself would compute all the digits of ``9 ^ 9 ^ 9``).
"""

from __future__ import annotations

import ast
import functools
import keyword
import math
import operator
import re
import sys
import unicodedata
from typing import Callable, Dict, Set

import numpy as np


class ExpressionError(ValueError):
    """The expression cannot be evaluated; the message is written for the user."""


# ---------------------------------------------------------------------------
# What can be written
# ---------------------------------------------------------------------------

def _over_map(reduce: Callable) -> Callable:
    """One number for the whole map, without the pixels that have no result."""
    def call(values):
        values = values[~np.isnan(values)]
        return reduce(values) if len(values) else np.nan
    return call


def _extreme(whole: Callable, pairwise: Callable) -> Callable:
    """max(a) over the map, max(a, b) pixel by pixel."""
    def call(*values):
        return whole(values[0]) if len(values) == 1 else functools.reduce(pairwise, values)
    return call


def _round(values, decimals=np.float64(0.0)):
    if np.ndim(decimals) or not np.isfinite(decimals):
        raise ExpressionError("round() needs the decimals as one number, for example round(peak1_pos, 1).")
    return np.round(values, int(np.clip(decimals, -300, 300)))


_ONE_VALUE = (
    "sqrt", "cbrt", "square", "abs", "absolute", "exp", "exp2", "expm1",
    "log", "log2", "log10", "log1p", "sign", "floor", "ceil", "rint", "trunc",
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "deg2rad", "rad2deg", "isnan", "isfinite",
)
_REDUCERS = ("mean", "median", "std", "var", "sum", "prod", "max", "min")

FUNCTIONS = {       # name: (function, fewest values, most values)
    **{name: (getattr(np, name), 1, 1) for name in _ONE_VALUE},
    **{prefix + name: (_over_map(getattr(np, name)), 1, 1) for name in _REDUCERS for prefix in ("", "nan")},
    "ln": (np.log, 1, 1),
    "round": (_round, 1, 2),
    "power": (np.power, 2, 2),
    "arctan2": (np.arctan2, 2, 2),
    "clip": (np.clip, 3, 3),
    "where": (lambda condition, yes, no: np.where(condition != 0, yes, no), 3, 3),
    "max": (_extreme(_over_map(np.max), np.fmax), 1, math.inf),
    "min": (_extreme(_over_map(np.min), np.fmin), 1, math.inf),
    "maximum": (_extreme(np.positive, np.maximum), 2, math.inf),
    "minimum": (_extreme(np.positive, np.minimum), 2, math.inf),
}
CONSTANTS = {"pi": np.pi, "e": np.e, "inf": np.inf, "nan": np.nan}
_ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_COMPARISONS = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
                ast.Eq: operator.eq, ast.NotEq: operator.ne}
_LOGIC = {ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or, ast.Invert: np.logical_not}
_READABLE = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load,
             ast.Constant, *_ARITHMETIC, *_COMPARISONS, *_LOGIC)

_UNICODE = str.maketrans({"π": "pi", "Π": "pi", "×": "*", "·": "*", "−": "-", "–": "-",
                          "—": "-", "÷": "/", "∞": "inf"})


def identifier(name: str) -> str:
    """How a parameter is written in an expression: ``I(D) / I(G)`` -> ``I_D____I_G_``,
    ``2D/G`` -> ``_2D_G``. Always a name that Python can read, spelled as Python spells it."""
    spelled = unicodedata.normalize("NFKC", name.translate(_UNICODE))
    spelled = "".join(c if f"_{c}".isidentifier() else "_" for c in spelled)
    return spelled if spelled.isidentifier() and not keyword.iskeyword(spelled) else f"_{spelled}"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def _parse(expression: str) -> ast.expr:
    text = " ".join(expression.translate(_UNICODE).replace("^", "**").split())     # it may go on in the next line
    text = re.sub(r"\bnp\.", "", text)
    if not text:
        raise ExpressionError("The expression is empty.")
    if len(text) > 1000:
        raise ExpressionError("The expression is too long.")
    if "#" in text:                 # Python would not read what follows it
        raise ExpressionError("The expression cannot have a comment (#).")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ExpressionError(f"The expression is not valid: {expression!r}.") from None
    for node in ast.walk(tree):
        fine = isinstance(node, _READABLE)
        if isinstance(node, ast.Constant):
            fine = type(node.value) in (int, float)
        if isinstance(node, ast.Call):
            fine = isinstance(node.func, ast.Name) and not node.keywords
        if not fine:
            raise ExpressionError("Only numbers, parameter names, arithmetic and functions are allowed.")
        if isinstance(node, ast.Constant) and node.value > sys.float_info.max:
            raise ExpressionError("A number in the expression is too large.")
    return tree.body


def _parameters(tree: ast.expr) -> Set[str]:
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and id(node) not in called} - set(CONSTANTS)


def names_used(expression: str) -> Set[str]:
    """Names in the expression that are not functions or constants."""
    return _parameters(_parse(expression))


# ---------------------------------------------------------------------------
# Computing
# ---------------------------------------------------------------------------

def _wrong_name(name: str, known: Dict[str, np.ndarray]) -> ExpressionError:
    if name in FUNCTIONS:
        return ExpressionError(f"{name} is a function: write {name}(…).")
    if name in known or name in CONSTANTS:
        return ExpressionError(f"{name} is not a function: use * to multiply.")
    return ExpressionError(f"Unknown name '{name}'. Available: {', '.join(sorted(known))}.")


def _call(node: ast.Call, known: Dict[str, np.ndarray]):
    name = node.func.id
    if name not in FUNCTIONS:
        raise _wrong_name(name, known)
    function, fewest, most = FUNCTIONS[name]
    given = len(node.args)
    if not fewest <= given <= most:
        needed = f"at least {fewest}" if most == math.inf else " or ".join(map(str, sorted({fewest, most})))
        raise ExpressionError(f"{name}() needs {needed} value{'' if needed[-1] == '1' else 's'}, not {given}.")
    return function(*(_number(value, known) for value in node.args))


def _condition(node: ast.expr, known: Dict[str, np.ndarray]) -> np.ndarray:
    value = np.asarray(_compute(node, known))
    if value.dtype != bool:
        raise ExpressionError("Put every condition in parentheses, for example (peak1_amp > 50) & (r_squared > 0.9).")
    return value


def _number(node: ast.expr, known: Dict[str, np.ndarray]) -> np.ndarray:
    """A condition counts as 1 where it is true and 0 where it is not."""
    return np.asarray(_compute(node, known), dtype=float)


def _compute(node: ast.expr, known: Dict[str, np.ndarray]):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if node.id not in known:
            raise _wrong_name(node.id, known)
        return known[node.id]
    if isinstance(node, ast.Call):
        return _call(node, known)
    if isinstance(node, ast.Compare):       # also 1 < a < 2
        sides = [_number(side, known) for side in (node.left, *node.comparators)]
        return functools.reduce(np.logical_and, (
            _COMPARISONS[type(sign)](left, right) for sign, left, right in zip(node.ops, sides, sides[1:])))
    operands = (node.left, node.right) if isinstance(node, ast.BinOp) else (node.operand,)
    if type(node.op) in _LOGIC:
        return _LOGIC[type(node.op)](*(_condition(operand, known) for operand in operands))
    result = _ARITHMETIC[type(node.op)](*(_number(operand, known) for operand in operands))
    # 10 ^ 400 would leave the whole map empty without a word.
    if isinstance(node.op, ast.Pow) and not _parameters(node) and not np.isfinite(result):
        raise ExpressionError(f"{ast.unparse(node).replace('**', '^')} is not a finite number.")
    return result


def evaluate(expression: str, values: Dict[str, np.ndarray]) -> np.ndarray:
    """The expression on grids of the same shape; anything not finite becomes NaN."""
    tree = _parse(expression)
    try:
        with np.errstate(all="ignore"):
            result = _number(tree, {identifier(name): value for name, value in values.items()})
    except RecursionError:
        raise ExpressionError("The expression is too long.") from None
    result = np.broadcast_to(result, next(iter(values.values())).shape)
    return np.where(np.isfinite(result), result + 0.0, np.nan)      # + 0.0: no "-0.0" in a table
