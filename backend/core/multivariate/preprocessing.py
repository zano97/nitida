"""What is done to the table before a method sees it: first to every row, then to every column."""

from __future__ import annotations

import numpy as np

from core.multivariate import MvaError


def _norm(values: np.ndarray, axis: int) -> np.ndarray:
    return np.sqrt(np.sum(values ** 2, axis=axis, keepdims=True))


def _divide(values: np.ndarray, size: np.ndarray, original: np.ndarray) -> np.ndarray:
    """A row without any size (zeros, or constant for SNV) becomes zeros, not amplified rounding errors."""
    real = size > 1e-12 * np.abs(original).max(axis=1, keepdims=True)
    return values / np.where(real, size, np.inf)


class Preprocess:
    """``row_norm`` works on every spectrum, ``scaling`` afterwards on every feature.

    What comes from the data (the mean spectrum, the mean and the deviation of a feature)
    is taken from the rows given to ``fit`` and nothing else: a classifier must be tested on
    spectra that had no part in anything it learned.
    """

    def __init__(self, row_norm: str = "none", scaling: str = "none"):
        self.row_norm, self.scaling = row_norm, scaling

    def fit(self, X: np.ndarray) -> "Preprocess":
        if self.row_norm == "msc":
            self._reference = X.mean(axis=0)
        rows = self._rows(X)
        deviation = rows.std(axis=0, ddof=1)
        largest = np.abs(rows).max(axis=0)
        if not deviation.max() > 1e-12 * largest.max():
            raise MvaError("After this preprocessing all spectra are the same: there is nothing left to compare.")
        self._mean = rows.mean(axis=0)
        # A feature that is the same everywhere says nothing: it must not become noise.
        spread = np.where(deviation > 1e-12 * largest, deviation, np.inf)
        self._divisor = np.sqrt(spread) if self.scaling == "pareto" else spread
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        rows = self._rows(X)
        return rows if self.scaling == "none" else (rows - self._mean) / self._divisor

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def _rows(self, X: np.ndarray) -> np.ndarray:
        if self.row_norm == "none":
            return X
        if self.row_norm == "total_area":
            return _divide(X, np.abs(X).sum(axis=1, keepdims=True), X)
        if self.row_norm == "max":
            return _divide(X, np.abs(X).max(axis=1, keepdims=True), X)
        if self.row_norm == "vector":
            return _divide(X, _norm(X, axis=1), X)
        centred = X - X.mean(axis=1, keepdims=True)
        if self.row_norm == "snv":
            return _divide(centred, _norm(centred, axis=1) / np.sqrt(max(X.shape[1] - 1, 1)), X)
        return self._scatter_corrected(centred)

    def _scatter_corrected(self, centred: np.ndarray) -> np.ndarray:
        """MSC: every spectrum is a + b · (mean spectrum) + the rest; a and b are taken away."""
        level = self._reference.mean()
        shape = self._reference - level
        slope = centred @ shape[:, None] / max(shape @ shape, np.finfo(float).tiny)
        # The correlation with the mean spectrum: without any, the division only amplifies noise.
        alike = slope * np.sqrt(shape @ shape) > 0.1 * _norm(centred, axis=1)
        if not alike.all():
            raise MvaError(
                f"MSC compares every spectrum with the mean spectrum, and {np.sum(~alike)} of them "
                f"have nothing in common with it. Use SNV instead.")
        return centred / slope + level
