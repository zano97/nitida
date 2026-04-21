"""High-level license API used by the FastAPI routes and middleware.

Keep this module the *only* entry point from the rest of the app, so the
concrete file format and storage layout stay encapsulated here.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional

from licensing import fingerprint, storage
from licensing.verifier import (
    LicenseParseError,
    check_validity,
    parse_license_file,
    verify_signature,
)


STATUS_CACHE_TTL = 60.0  # seconds


@dataclass(frozen=True)
class LicenseStatus:
    state: str
    message: str
    expires_at: Optional[str] = None
    customer_name: Optional[str] = None
    customer_email: Optional[str] = None
    license_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class InstallResult:
    success: bool
    state: str
    message: str
    expires_at: Optional[str] = None


_cached_status: Optional[LicenseStatus] = None
_cached_at: float = 0.0


def _invalidate_cache() -> None:
    global _cached_status, _cached_at
    _cached_status = None
    _cached_at = 0.0


def _compute_status() -> LicenseStatus:
    text = storage.load_license()
    if text is None:
        return LicenseStatus(state="UNLICENSED", message="no license installed")

    try:
        parsed = parse_license_file(text)
    except LicenseParseError as exc:
        return LicenseStatus(state="INVALID_SIGNATURE", message=f"malformed license file: {exc}")

    try:
        signature_ok = verify_signature(parsed)
    except Exception as exc:  # noqa: BLE001 — any crypto failure means we can't trust the file
        return LicenseStatus(
            state="INVALID_SIGNATURE",
            message=f"signature verification failed: {exc}",
        )

    if not signature_ok:
        return LicenseStatus(
            state="INVALID_SIGNATURE",
            message="signature does not match — file may have been tampered with",
        )

    fp = fingerprint.compute_fingerprint()
    result = check_validity(parsed.payload, fp)
    customer = parsed.payload.get("customer") or {}
    return LicenseStatus(
        state=result.state,
        message=result.message,
        expires_at=result.expires_at,
        customer_name=customer.get("name"),
        customer_email=customer.get("email"),
        license_id=parsed.payload.get("license_id"),
    )


def get_status(force_refresh: bool = False) -> LicenseStatus:
    """Return the current license status, cached for STATUS_CACHE_TTL seconds."""
    global _cached_status, _cached_at
    now = time.monotonic()
    if (
        not force_refresh
        and _cached_status is not None
        and (now - _cached_at) < STATUS_CACHE_TTL
    ):
        return _cached_status
    _cached_status = _compute_status()
    _cached_at = now
    return _cached_status


def create_activation_request(
    name: str, email: str, organization: Optional[str] = None
) -> bytes:
    """Build the activation-request JSON blob that the customer emails to the
    vendor. Contains HW fingerprint + minimal identity, no secrets."""
    payload = {
        "protocol_version": 1,
        "product": "spectra",
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "requested_by": {
            "name": name.strip(),
            "email": email.strip(),
            "organization": (organization or "").strip() or None,
        },
        **fingerprint.machine_info(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def install_license(license_text: str) -> InstallResult:
    """Validate and persist a license. Refuses to save invalid files so the
    user sees the real error right away instead of getting locked out."""
    try:
        parsed = parse_license_file(license_text)
    except LicenseParseError as exc:
        return InstallResult(success=False, state="INVALID_SIGNATURE", message=str(exc))

    try:
        signature_ok = verify_signature(parsed)
    except Exception as exc:  # noqa: BLE001
        return InstallResult(
            success=False,
            state="INVALID_SIGNATURE",
            message=f"signature verification failed: {exc}",
        )
    if not signature_ok:
        return InstallResult(
            success=False,
            state="INVALID_SIGNATURE",
            message="signature does not match — file may be corrupt or from a different vendor",
        )

    fp = fingerprint.compute_fingerprint()
    result = check_validity(parsed.payload, fp)
    if result.state != "VALID":
        return InstallResult(
            success=False,
            state=result.state,
            message=result.message,
            expires_at=result.expires_at,
        )

    storage.save_license(license_text)
    _invalidate_cache()
    return InstallResult(
        success=True,
        state="VALID",
        message="license installed successfully",
        expires_at=result.expires_at,
    )


def uninstall_license() -> bool:
    """Support path: wipes the installed license. Useful when the user needs
    to move to a new machine or recover from a bad file."""
    deleted = storage.delete_license()
    _invalidate_cache()
    return deleted


def current_fingerprint() -> str:
    return fingerprint.compute_fingerprint()
