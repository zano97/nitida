"""Do two quantities go up and down together from pixel to pixel?"""

from __future__ import annotations

import itertools
import math
from typing import Callable, List, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.special import stdtr

from core.multivariate import MvaError

# 100 features make 4950 pairs: more is neither read nor drawn.
MOST_WITHOUT_TARGET = 100
FEWEST_VALUES = 3           # any two points are a line
ALL_ORDERS_OF = 9           # values: 362 880 orders

Report = Callable[[str], None]


def _unit(values: np.ndarray) -> np.ndarray:
    """Centred columns of length 1; NaN for a column that is the same everywhere."""
    centred = values - values.mean(axis=0)
    length = np.sqrt(np.sum(centred ** 2, axis=0))
    same = length <= 1e-12 * np.sqrt(np.sum(values ** 2, axis=0))
    return centred / np.where(same, np.nan, length)


def _linear(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pearson's r of every column of ``a`` with every column of ``b``, and the two-sided p value."""
    r = np.clip(_unit(a).T @ _unit(b), -1.0, 1.0)
    freedom = len(a) - 2
    with np.errstate(divide="ignore"):
        t = np.abs(r) * np.sqrt(freedom / ((1.0 - r) * (1.0 + r)))
    return r, 2.0 * stdtr(freedom, -t)


def _kendall(a: np.ndarray, b: np.ndarray, report: Report) -> Tuple[np.ndarray, np.ndarray]:
    r, p = np.empty((2, a.shape[1], b.shape[1]))
    for i, j in np.ndindex(r.shape):
        if j == 0:
            report(f"Feature {i + 1} of {len(r)}")          # this is also where it is stopped
        if a is b and j < i:                # a pair of a large map takes milliseconds: not twice
            r[i, j], p[i, j] = r[j, i], p[j, i]
        else:
            r[i, j], p[i, j] = stats.kendalltau(a[:, i], b[:, j])
    return r, p


def _spearman(a: np.ndarray, b: np.ndarray, report: Report) -> Tuple[np.ndarray, np.ndarray]:
    """Pearson's r of the ranks. The p value of a few of them is counted over all the orders they can have, as
    Kendall's is: the formula of ``_linear`` calls five values in the same order certain, which are chance once in 60 times.
    """
    a, b = stats.rankdata(a, axis=0), stats.rankdata(b, axis=0)
    r, p = _linear(a, b)
    if len(a) <= ALL_ORDERS_OF:
        orders = np.array(list(itertools.permutations(range(len(a)))))
        # Columns differ in their order, which does not matter here, and in their ties.
        (ties_a, in_a), (ties_b, in_b) = (np.unique(np.sort(x, axis=0), axis=1, return_inverse=True) for x in (a, b))
        for i, j in np.ndindex(ties_a.shape[1], ties_b.shape[1]):
            report("Counting the orders of the values")
            chance = np.sort(np.abs(_unit(ties_b[:, j])[orders] @ _unit(ties_a[:, i])))
            here = np.ix_(in_a.ravel() == i, in_b.ravel() == j)
            p[here] = 1.0 - np.searchsorted(chance, np.abs(r[here]) - 1e-9) / len(chance)
        p[np.isnan(r)] = np.nan
    return r, np.maximum(p, 2 / math.factorial(len(a)))         # nothing is less likely than one order and its reverse


def _together(a: np.ndarray, b: np.ndarray, method: str, report: Report) -> Tuple[np.ndarray, np.ndarray]:
    if method == "kendall":
        return _kendall(a, b, report)
    return _spearman(a, b, report) if method == "spearman" else _linear(a, b)


def _corrected(p: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg over the ``tested`` pairs: the share of false finds among all up to this one."""
    q = np.full(p.shape, np.nan)
    tested = tested & np.isfinite(p)
    if tested.any():
        q[tested] = stats.false_discovery_control(p[tested])
    return q


def correlate_targets(features: np.ndarray, targets: np.ndarray, names: Sequence[str], method: str,
                      report: Report = lambda message: None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """``(r, p, q, pixels per target)``, a row per feature and a column per target.

    A target may be NaN where the map has no value: these pixels do not count for it. One with too few values is not
    compared: its r, p and q are NaN. That a feature agrees with itself is not a finding: no p and q there either.
    """
    r, p = np.full((2, features.shape[1], targets.shape[1]), np.nan)
    known = np.isfinite(targets)
    used = known.sum(axis=0).tolist()
    if max(used) < FEWEST_VALUES:
        raise MvaError(f"None of the chosen quantities has a value in at least {FEWEST_VALUES} of these pixels.")
    for j, name in enumerate(names):
        if used[j] >= FEWEST_VALUES:
            here = known[:, j]
            r[:, j:j + 1], p[:, j:j + 1] = _together(features[here], targets[here, j:j + 1], method,
                                                     lambda message: report(f"{name}: {message}"))
            p[(features[here] == targets[here, j:j + 1]).all(axis=0), j] = np.nan
    return r, p, _corrected(p, np.ones(p.shape, dtype=bool)), used


def correlate_features(features: np.ndarray, method: str, report: Report = lambda message: None,
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(r, p, q)`` of the features among themselves. Every pair is one test, not two."""
    if features.shape[1] > MOST_WITHOUT_TARGET:
        raise MvaError(f"There are {features.shape[1]} features, too many to compare with each other "
                       f"({MOST_WITHOUT_TARGET} at most). Choose what to compare them with, or use bands as features.")
    if len(features) < FEWEST_VALUES:
        raise MvaError(f"At least {FEWEST_VALUES} spectra are needed.")
    r, p = _together(features, features, method, report)
    np.fill_diagonal(p, np.nan)
    q = _corrected(p, np.triu(np.ones(p.shape, dtype=bool), 1))
    return r, p, np.where(np.isfinite(q), q, q.T)
