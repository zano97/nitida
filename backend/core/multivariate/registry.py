"""The results of the methods that were run on an analysis. They are saved with it (services/workspaces.py)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional

Model = Dict[str, Any]


class ModelRegistry:
    """The results, the oldest first. A result is never changed.

    With more than ``max_entries`` of them the oldest leave, but never the last one of a method: the page may show it.
    """

    def __init__(self, max_entries: int = 16):
        self._models: Dict[str, Model] = {}
        self._lock = threading.Lock()
        self._max_entries = max_entries

    def put(self, model_id: str, *, method: str, feature_matrix_id: str, request: Dict[str, Any], of_map: bool,
            artifact: Dict[str, Any]) -> None:
        """``request``: how the features were asked for, to build them again. ``of_map``: the numbers of the map
        are part of it, not only the spectra."""
        self.add({"model_id": model_id, "method": method, "feature_matrix_id": feature_matrix_id, "request": request,
                  "of_map": of_map, "artifact": artifact})

    def add(self, model: Model) -> None:
        with self._lock:
            self._models[model["model_id"]] = model
            last = {each["method"]: model_id for model_id, each in self._models.items()}
            older = [model_id for model_id in self._models if model_id not in last.values()]
            for model_id in older[:max(len(self._models) - self._max_entries, 0)]:
                del self._models[model_id]

    def get(self, model_id: str) -> Optional[Model]:
        with self._lock:
            return self._models.get(model_id)

    def all(self) -> List[Model]:
        with self._lock:
            return list(self._models.values())

    def list(self) -> List[Model]:
        """Every entry without its (large) artifact."""
        return [{key: value for key, value in model.items() if key != "artifact"} for model in self.all()]

    def drop(self, unwanted: Callable[[Model], bool]) -> None:
        with self._lock:
            self._models = {model_id: model for model_id, model in self._models.items() if not unwanted(model)}
