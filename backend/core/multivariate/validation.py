"""Validators shared across MVA endpoints.

These raise `ValueError` on failure — the API layer converts them to 400s.
Every validator keeps its message short, actionable, and localization-safe
(plain English, no variable interpolation in translations).
"""

from __future__ import annotations

import ast
from typing import Iterable, List, Sequence

import numpy as np


# Whitelisted AST node types for user expressions (derived features and
# correlation targets). Anything outside this set is rejected.
_ALLOWED_NODES = {
    ast.Expression,
    ast.Module,
    ast.Expr,
    ast.Load,
    ast.Name,
    ast.Num,  # kept for Python <3.8 compat; Constant is preferred on new code
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.FloorDiv,
    ast.Call,
    ast.Tuple,
    ast.List,
}
# Names the expression is allowed to reference beyond its free variables.
_ALLOWED_NAMES = {
    "pi",
    "e",
    "sqrt",
    "log",
    "log10",
    "log2",
    "exp",
    "abs",
    "min",
    "max",
    "pow",
    "sin",
    "cos",
    "tan",
}


def expression_is_safe(expr: str, allowed_vars: Iterable[str]) -> bool:
    """Return True iff `expr` only references whitelisted nodes and names.

    We parse with `mode="eval"`, walk the tree, and reject anything that isn't
    in `_ALLOWED_NODES`. We also cross-check every `Name` identifier against
    the union of `allowed_vars` and `_ALLOWED_NAMES`.
    """
    allowed_vars = set(allowed_vars) | _ALLOWED_NAMES
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED_NODES:
            return False
        if isinstance(node, ast.Name) and node.id not in allowed_vars:
            return False
        if isinstance(node, ast.Call):
            # Only calls to whitelisted names are allowed (no attribute calls).
            if not isinstance(node.func, ast.Name):
                return False
            if node.func.id not in _ALLOWED_NAMES:
                return False
    return True


def validate_n_components(n_samples: int, n_features: int, k: int, cap: int = 50) -> int:
    """Clamp `k` to a sane range.

    - `k < 1` is still a hard error (nothing sensible to do).
    - `n_samples < 2` or `n_features < 1` means we can't extract any component
      at all — hard error.
    - Otherwise, if the user asked for more components than usable, we silently
      clamp to the max (min(n-1, p, cap)). This avoids a confusing 500 after
      the user legitimately built, e.g., a 2-column band feature matrix and
      forgot to set n_components=2.
    """
    if k < 1:
        raise ValueError("n_components must be >= 1.")
    hard = min(n_samples - 1, n_features, cap)
    if hard < 1:
        raise ValueError(
            f"Cannot extract components: only {n_samples} samples and "
            f"{n_features} features available."
        )
    if k > hard:
        return hard
    return k


def validate_class_labels(
    labels: Sequence[str],
    min_per_class: int = 2,
) -> List[str]:
    """Check that every class has at least `min_per_class` samples."""
    from collections import Counter

    counts = Counter(labels)
    if len(counts) < 2:
        raise ValueError("PLS-DA requires at least 2 distinct classes.")
    too_small = [c for c, n in counts.items() if n < min_per_class]
    if too_small:
        raise ValueError(
            f"Classes with fewer than {min_per_class} samples: {', '.join(too_small)}."
        )
    return list(counts.keys())


def validate_feature_matrix_for_nonneg(X: np.ndarray, method: str) -> None:
    """NMF / VCA / MCR-ALS refuse negative input — enforce it explicitly."""
    if np.any(np.asarray(X) < 0):
        raise ValueError(
            f"{method.upper()} requires non-negative input; your feature matrix "
            "contains negative values. Set 'scaling' to 'none' or enable the "
            "'non-negativity shift' preprocessing option."
        )


def validate_cv_folds(class_sizes: Sequence[int], folds: int) -> None:
    if folds < 2:
        raise ValueError("CV folds must be >= 2.")
    if min(class_sizes) < folds:
        raise ValueError(
            f"Smallest class has {min(class_sizes)} samples but {folds} CV "
            f"folds were requested. Reduce folds or provide more labels."
        )
