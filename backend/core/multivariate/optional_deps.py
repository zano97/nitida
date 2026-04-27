"""Optional dependency detection for multivariate analysis.

The multivariate tab depends on `scikit-learn` (required) plus a handful of
optional libraries that unlock specific methods. The app must boot and serve
every other feature even if none of the optionals are installed — this module
is the single place where those imports are guarded.

Frontend polls `/api/mva/capabilities` on tab entry and hides panels whose
backend is unavailable.
"""

from __future__ import annotations

import importlib
from typing import Optional


class OptionalDependencyMissing(RuntimeError):
    """Raised by a method entry point when its backing library is absent.

    `message` carries a human readable hint — the API layer surfaces it as a
    501-style error to the frontend.
    """

    def __init__(self, package: str, install_hint: str):
        super().__init__(
            f"Optional dependency '{package}' is not installed. Install with: {install_hint}"
        )
        self.package = package
        self.install_hint = install_hint


_import_errors: dict[str, str] = {}


def _try_import(name: str):
    try:
        mod = importlib.import_module(name)
        _import_errors.pop(name, None)
        return mod
    except Exception as exc:
        # Remember the reason so /api/mva/capabilities can surface it.
        _import_errors[name] = f"{type(exc).__name__}: {exc}"
        return None


def _version(name: str) -> Optional[str]:
    mod = _try_import(name)
    if mod is None:
        return None
    return getattr(mod, "__version__", "unknown")


def capabilities() -> dict:
    """Snapshot of optional-dependency availability.

    Returns a plain dict so it can be JSON-serialized by the API layer.
    When a library is missing, `errors[<name>]` holds the exception message
    so we can diagnose what went wrong inside a Nuitka bundle (missing
    package data, broken C-extension, etc.).
    """
    caps = {
        "sklearn": _version("sklearn"),
        "umap": _try_import("umap") is not None,
        "pymcr": _try_import("pymcr") is not None,
        "hdbscan": _try_import("hdbscan") is not None,
        "msgpack": _try_import("msgpack") is not None,
        "asteval": _try_import("asteval") is not None,
    }
    caps["errors"] = dict(_import_errors)
    return caps


def is_available(name: str) -> bool:
    caps = capabilities()
    val = caps.get(name)
    if isinstance(val, bool):
        return val
    return val is not None


def require(name: str) -> None:
    """Raise OptionalDependencyMissing if `name` isn't available."""
    hints = {
        "sklearn": "pip install 'scikit-learn>=1.4.0'",
        "umap": "pip install 'umap-learn>=0.5.5'",
        "pymcr": "pip install 'pymcr>=0.4.0'",
        "hdbscan": "pip install 'hdbscan>=0.8.33'",
        "msgpack": "pip install 'msgpack>=1.0.7'",
        "asteval": "pip install 'asteval>=1.0.0'",
    }
    if not is_available(name):
        raise OptionalDependencyMissing(name, hints.get(name, f"pip install {name}"))
