"""Parse and verify Spectra license files.

License envelope (PEM-style):

    -----BEGIN RAMANLAB LICENSE-----
    <base64(utf-8 JSON payload)>
    .
    <base64(Ed25519 signature over the payload bytes)>
    -----END RAMANLAB LICENSE-----

The signature is computed over the *raw UTF-8 bytes* of the JSON payload,
NOT over the base64-encoded string. Clients must verify exactly the bytes
they base64-decode.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import date
from typing import Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from licensing import public_key as _public_key_module


PEM_HEADER = "-----BEGIN SPECTRA LICENSE-----"
PEM_FOOTER = "-----END SPECTRA LICENSE-----"
EXPECTED_PRODUCT = "spectra"


@dataclass(frozen=True)
class ParsedLicense:
    payload: dict
    payload_bytes: bytes
    signature: bytes


class LicenseParseError(ValueError):
    """Raised when the license file is malformed (not a signature failure)."""


def parse_license_file(text: str) -> ParsedLicense:
    """Split the PEM envelope into payload + signature. Does NOT verify."""
    if PEM_HEADER not in text or PEM_FOOTER not in text:
        raise LicenseParseError("missing BEGIN/END markers")
    body = text.split(PEM_HEADER, 1)[1].split(PEM_FOOTER, 1)[0]
    # Strip all whitespace/newlines inside the envelope
    cleaned = "".join(body.split())
    if cleaned.count(".") != 1:
        raise LicenseParseError("envelope must contain exactly one '.' separator")
    payload_b64, sig_b64 = cleaned.split(".", 1)
    try:
        payload_bytes = base64.b64decode(payload_b64, validate=True)
        signature = base64.b64decode(sig_b64, validate=True)
    except Exception as exc:
        raise LicenseParseError(f"base64 decode failed: {exc}") from exc
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LicenseParseError(f"payload is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise LicenseParseError("payload must be a JSON object")
    return ParsedLicense(payload=payload, payload_bytes=payload_bytes, signature=signature)


def verify_signature(parsed: ParsedLicense) -> bool:
    """Verify the Ed25519 signature with the embedded public key.

    Returns True on success, False if the signature does not verify. Any
    structural/crypto error (e.g. malformed key) propagates — those should
    never happen in a released build.
    """
    public_key = serialization.load_pem_public_key(_public_key_module.LICENSE_PUBLIC_KEY_PEM)
    if not isinstance(public_key, Ed25519PublicKey):
        raise RuntimeError("embedded public key is not an Ed25519 key")
    try:
        public_key.verify(parsed.signature, parsed.payload_bytes)
        return True
    except InvalidSignature:
        return False


@dataclass(frozen=True)
class ValidityResult:
    state: str  # one of: VALID, EXPIRED, NOT_YET_VALID, WRONG_MACHINE, WRONG_PRODUCT, MALFORMED
    message: str
    expires_at: Optional[str] = None


def check_validity(payload: dict, current_fingerprint: str) -> ValidityResult:
    """Check semantic validity of a *signature-verified* payload."""
    try:
        product = payload["product"]
        machine_fp = payload["machine_fingerprint"]
        valid_from = date.fromisoformat(payload["valid_from"])
        valid_until = date.fromisoformat(payload["valid_until"])
    except (KeyError, TypeError, ValueError) as exc:
        return ValidityResult(state="MALFORMED", message=f"missing/invalid field: {exc}")

    if product != EXPECTED_PRODUCT:
        return ValidityResult(
            state="WRONG_PRODUCT",
            message=f"license is for '{product}', expected '{EXPECTED_PRODUCT}'",
        )

    if machine_fp != current_fingerprint:
        return ValidityResult(
            state="WRONG_MACHINE",
            message="license is bound to a different machine",
        )

    today = date.today()
    if today < valid_from:
        return ValidityResult(
            state="NOT_YET_VALID",
            message=f"license becomes active on {valid_from.isoformat()}",
            expires_at=valid_until.isoformat(),
        )
    if today > valid_until:
        return ValidityResult(
            state="EXPIRED",
            message=f"license expired on {valid_until.isoformat()}",
            expires_at=valid_until.isoformat(),
        )

    return ValidityResult(
        state="VALID",
        message="license is valid",
        expires_at=valid_until.isoformat(),
    )
