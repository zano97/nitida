"""Platform-appropriate storage for the installed license file.

Paths:
    macOS:   ~/Library/Application Support/Spectra/license.lic
    Windows: %APPDATA%/Zanotti/Spectra/license.lic
    Linux:   ~/.local/share/Spectra/license.lic
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from platformdirs import user_data_dir


APP_NAME = "Spectra"
APP_AUTHOR = "Zanotti"
LICENSE_FILENAME = "license.lic"


def license_dir() -> Path:
    path = Path(user_data_dir(APP_NAME, APP_AUTHOR))
    path.mkdir(parents=True, exist_ok=True)
    return path


def license_path() -> Path:
    return license_dir() / LICENSE_FILENAME


def load_license() -> Optional[str]:
    path = license_path()
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def save_license(text: str) -> Path:
    path = license_path()
    path.write_text(text, encoding="utf-8")
    try:
        path.chmod(0o600)
    except OSError:
        # Windows ignores chmod — fine, ACL is already user-scoped.
        pass
    return path


def delete_license() -> bool:
    path = license_path()
    if path.exists():
        path.unlink()
        return True
    return False
