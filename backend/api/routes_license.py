"""FastAPI routes for license activation and management.

These endpoints must remain reachable even when no valid license is installed,
otherwise the user has no way to activate the product. The license middleware
in ``main.py`` whitelists the ``/api/license/*`` prefix for that reason.
"""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import platformdirs
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from licensing import manager


router = APIRouter()

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class ActivationRequestInput(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: str = Field(min_length=3, max_length=254)
    organization: Optional[str] = Field(default=None, max_length=200)

    @field_validator("email")
    @classmethod
    def _check_email(cls, v: str) -> str:
        v = v.strip()
        if not _EMAIL_RE.match(v):
            raise ValueError("invalid email address")
        return v


class InstallLicenseInput(BaseModel):
    license: str = Field(min_length=1, max_length=64_000)


class StatusOut(BaseModel):
    state: str
    message: str
    expires_at: Optional[str] = None
    customer_name: Optional[str] = None
    customer_email: Optional[str] = None
    license_id: Optional[str] = None
    fingerprint: str


class InstallOut(BaseModel):
    success: bool
    state: str
    message: str
    expires_at: Optional[str] = None


@router.get("/status", response_model=StatusOut)
async def get_status():
    """Current license state. Polled by the frontend license gate."""
    status = manager.get_status()
    return StatusOut(
        **status.to_dict(),
        fingerprint=manager.current_fingerprint(),
    )


class ActivationRequestOut(BaseModel):
    path: str
    filename: str


@router.post("/activation-request", response_model=ActivationRequestOut)
async def create_activation_request(body: ActivationRequestInput):
    """Generate the request JSON the user emails to the vendor, save it to
    the user's Downloads folder, and return the absolute path.

    We write the file server-side (instead of streaming a blob the browser
    would "download") because the frontend runs inside pywebview / WebView2
    on Windows, where programmatic `<a download>` clicks after an async
    fetch are dropped silently by the "no user gesture" check. This avoids
    that whole class of issues — the user always gets a concrete path they
    can point their email client at.
    """
    blob = manager.create_activation_request(
        name=body.name,
        email=body.email,
        organization=body.organization,
    )

    # Timestamp the filename so repeated activations don't overwrite and the
    # user always sees which file is the latest in Downloads.
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"spectra_activation_request_{ts}.json"

    # platformdirs.user_downloads_dir() respects user locale settings and
    # returns the real Downloads folder (e.g. it handles Windows' "Scaricati"
    # / "Téléchargements" localised names). Falls back to ~/Downloads if
    # the OS-specific resolver can't find it.
    try:
        downloads = Path(platformdirs.user_downloads_dir())
    except Exception:  # noqa: BLE001
        downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    target = downloads / filename
    target.write_bytes(blob)

    return ActivationRequestOut(path=str(target), filename=filename)


@router.post("/install", response_model=InstallOut)
async def install_license(body: InstallLicenseInput):
    """Validate a license file and persist it on success."""
    result = manager.install_license(body.license)
    return InstallOut(
        success=result.success,
        state=result.state,
        message=result.message,
        expires_at=result.expires_at,
    )


@router.delete("/")
async def uninstall_license():
    """Remove the installed license — used by support workflows."""
    deleted = manager.uninstall_license()
    return {"deleted": deleted}


class RevealInput(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


@router.post("/reveal")
async def reveal_in_folder(body: RevealInput):
    """Open the OS file manager with ``path`` selected.

    macOS:   `open -R <file>`    → Finder highlights the file.
    Windows: `explorer /select,<file>` → Explorer highlights the file.
    Linux:   `xdg-open <parent_dir>` (no native "reveal" verb; open the folder).

    We constrain the input to an existing path under the user's Downloads
    folder so a malicious page can't coerce the app into opening arbitrary
    system paths. Returns 400 on rejected input — never raises to the user.
    """
    target = Path(body.path).resolve()
    if not target.exists():
        raise HTTPException(status_code=400, detail="file does not exist")

    try:
        downloads = Path(platformdirs.user_downloads_dir()).resolve()
    except Exception:  # noqa: BLE001
        downloads = (Path.home() / "Downloads").resolve()

    # Defence in depth: only allow reveal within ~/Downloads.
    try:
        target.relative_to(downloads)
    except ValueError:
        raise HTTPException(status_code=400, detail="path outside Downloads")

    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(target)])
        elif sys.platform == "win32":
            # /select, + path in ONE argument — Windows quirk.
            subprocess.Popen(["explorer", f"/select,{target}"])
        else:
            subprocess.Popen(["xdg-open", str(target.parent)])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"open failed: {exc}")

    return {"ok": True}
