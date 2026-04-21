"""FastAPI routes for license activation and management.

These endpoints must remain reachable even when no valid license is installed,
otherwise the user has no way to activate the product. The license middleware
in ``main.py`` whitelists the ``/api/license/*`` prefix for that reason.
"""

from __future__ import annotations

import re
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import Response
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


@router.post("/activation-request")
async def create_activation_request(body: ActivationRequestInput):
    """Generate the request JSON the user emails to the vendor."""
    blob = manager.create_activation_request(
        name=body.name,
        email=body.email,
        organization=body.organization,
    )
    return Response(
        content=blob,
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="spectra_activation_request.json"',
        },
    )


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
