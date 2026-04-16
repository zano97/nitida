"""Per-session in-memory store of MVA model artifacts.

Artifacts are lightweight: scores, loadings, labels, metrics. We deliberately
never store the raw feature matrix X alongside a model — the feature matrix
has its own cache keyed by signature, so cascading invalidation is cheap.

Every artifact records two signatures:
  - `feature_matrix_sig` — bumped when preprocessing / feature-mode changes.
  - `model_sig`          — bumped when the above OR method params change.
The `invalidate_by_*` helpers let the session purge stale entries with one
call whenever upstream state mutates.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional


class ModelRegistry:
    """LRU-capped registry of MVA model artifacts for a single session."""

    def __init__(self, max_entries: int = 32):
        self._store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries

    # ------------------------------------------------------------------
    # Core ops
    # ------------------------------------------------------------------

    def put(
        self,
        *,
        method: str,
        feature_matrix_sig: str,
        model_sig: str,
        artifact: Dict[str, Any],
        feature_matrix_is_live: bool = True,
    ) -> Optional[str]:
        """Insert an artifact; returns the new model_id, or None if FM is stale.

        If the backing feature matrix has already been purged by the time the
        job tries to write, we refuse the put so the user sees a "stale run"
        error instead of a ghost artifact.
        """
        if not feature_matrix_is_live:
            return None
        model_id = str(uuid.uuid4())
        entry = {
            "model_id": model_id,
            "method": method,
            "feature_matrix_sig": feature_matrix_sig,
            "model_sig": model_sig,
            "artifact": artifact,
            "created_at": time.time(),
        }
        with self._lock:
            self._store[model_id] = entry
            self._evict_if_needed()
        return model_id

    def get(self, model_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._store.get(model_id)
            if entry is not None:
                # LRU touch
                self._store.move_to_end(model_id)
            return entry

    def delete(self, model_id: str) -> bool:
        with self._lock:
            return self._store.pop(model_id, None) is not None

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = []
            for entry in self._store.values():
                out.append(
                    {
                        "model_id": entry["model_id"],
                        "method": entry["method"],
                        "feature_matrix_sig": entry["feature_matrix_sig"],
                        "model_sig": entry["model_sig"],
                        "created_at": entry["created_at"],
                    }
                )
            return out

    # ------------------------------------------------------------------
    # Invalidation
    # ------------------------------------------------------------------

    def invalidate_by_feature_matrix(self, live_sigs: set) -> int:
        """Drop every artifact whose feature_matrix_sig is not in `live_sigs`."""
        dropped = 0
        with self._lock:
            stale = [
                mid
                for mid, e in self._store.items()
                if e["feature_matrix_sig"] not in live_sigs
            ]
            for mid in stale:
                self._store.pop(mid, None)
                dropped += 1
        return dropped

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    # ------------------------------------------------------------------
    # LRU helper
    # ------------------------------------------------------------------

    def _evict_if_needed(self) -> None:
        while len(self._store) > self._max_entries:
            # popitem(last=False) removes the oldest
            self._store.popitem(last=False)
