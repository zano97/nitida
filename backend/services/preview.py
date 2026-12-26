"""
A small picture of an analysis for its tile on the start page: the spectrum as it is processed
by now, and the map from above.

It is part of the header of a workspace, so that a list of 200 reads no data. The numbers are
text, two hexadecimal digits each: 01 is the lowest and ff the highest, 00 is a gap.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from core.preprocess import Preprocessing, process

logger = logging.getLogger(__name__)

POINTS = 96     # of the spectrum
CELLS = 32      # of the map, along its longer side


def preview_of(session) -> Optional[Dict[str, Any]]:
    """Made again only when it would look different. Call it with ``session.lock`` held."""
    prep = Preprocessing.from_session(session)
    key = (session.data, prep, session.custom_sample_coords, session.map_results_version)
    known = session.preview
    if known is None or known[0] is None or known[0][0] is not key[0] or known[0][1:] != key[1:]:
        try:
            picture = {"spectrum": _spectrum(session, prep), "map": _map(session)}
        except Exception:  # noqa: BLE001 - without a picture the analysis is saved all the same
            logger.warning("no picture of the workspace %s", session.id, exc_info=True)
            picture = None
        session.preview = (key, picture)
    return session.preview[1]


def _spectrum(session, prep: Preprocessing) -> str:
    """The spectrum on the pages. Of neighbouring points the highest: a narrow peak stays."""
    shift, intensity = session.spectra.spectrum(session.working_pixel())
    try:
        intensity = process(shift, intensity, prep).intensity
    except Exception:  # noqa: BLE001 - this background cannot be subtracted: the pages say so
        pass
    starts = np.unique(np.linspace(0, len(intensity), POINTS, endpoint=False).astype(int))
    values = np.maximum.reduceat(intensity, starts)
    return _levels(values, values.min(), values.max())


def _map(session) -> Optional[Dict[str, Any]]:
    """The height of the strongest peak, before the map analysis the mean intensity."""
    if session.data_mode != "map":
        return None
    index = session.spectra
    heights = [table.to_numpy() for name, table in (session.map_results or {}).items() if name.endswith("_amp")]
    if heights:
        table = max(heights, key=lambda cells: np.nanmedian(cells) if np.isfinite(cells).any() else -np.inf)
    else:
        table = np.full((len(index.ys), len(index.xs)), np.nan)
        table[index.iy, index.ix] = index.mean_intensity()

    step = -(-max(table.shape) // CELLS)
    rows, columns = (-(-size // step) for size in table.shape)
    row, column = np.indices(table.shape) // step
    cell = (rows - 1 - row) * columns + column              # y points upwards
    known = np.isfinite(table)
    count = np.bincount(cell[known], minlength=rows * columns)
    total = np.bincount(cell[known], weights=table[known], minlength=rows * columns)
    mean = np.divide(total, count, out=np.full(rows * columns, np.nan), where=count > 0)
    # One pixel hit by a cosmic ray must not make all the others look the same.
    low, high = np.percentile(mean[count > 0], (2, 98))
    return {"columns": columns, "cells": _levels(mean, low, high)}


def _levels(values: np.ndarray, low: float, high: float) -> str:
    with np.errstate(invalid="ignore"):                     # infinite intensities: all gaps
        place = np.clip((values - low) / ((high - low) or 1.0), 0.0, 1.0)
    return np.where(np.isfinite(place), 1 + 254 * place, 0).round().astype(np.uint8).tobytes().hex()
