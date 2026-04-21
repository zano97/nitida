"""Pure license-signing logic — no UI. Kept separate so it's trivially testable.

Output format mirrors the parser in ``backend/licensing/verifier.py``:

    -----BEGIN RAMANLAB LICENSE-----
    <base64(JSON payload UTF-8)>
    .
    <base64(Ed25519 signature over the same UTF-8 bytes)>
    -----END RAMANLAB LICENSE-----
"""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


PEM_HEADER = "-----BEGIN SPECTRA LICENSE-----"
PEM_FOOTER = "-----END SPECTRA LICENSE-----"
PRODUCT = "spectra"
PAYLOAD_VERSION = 1


@dataclass(frozen=True)
class LicenseInput:
    customer_name: str
    customer_email: str
    customer_organization: Optional[str]
    machine_fingerprint: str
    valid_from: date
    valid_until: date
    max_machines: int = 1
    features: Optional[list[str]] = None


def load_private_key(path: Path) -> Ed25519PrivateKey:
    data = Path(path).read_bytes()
    key = serialization.load_pem_private_key(data, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise TypeError(f"{path} is not an Ed25519 private key")
    return key


def build_payload(req: LicenseInput) -> dict:
    """Build the JSON payload from a user-supplied input bundle."""
    if req.valid_until < req.valid_from:
        raise ValueError("valid_until must be >= valid_from")
    return {
        "version": PAYLOAD_VERSION,
        "license_id": str(uuid.uuid4()),
        "issued_at": datetime.now(timezone.utc).isoformat(),
        "customer": {
            "name": req.customer_name.strip(),
            "email": req.customer_email.strip(),
            "organization": (req.customer_organization or "").strip() or None,
        },
        "machine_fingerprint": req.machine_fingerprint,
        "valid_from": req.valid_from.isoformat(),
        "valid_until": req.valid_until.isoformat(),
        "max_machines": int(req.max_machines),
        "features": list(req.features or ["all"]),
        "product": PRODUCT,
        "product_version_max": None,
    }


def sign_payload(payload: dict, private_key: Ed25519PrivateKey) -> str:
    """Serialize + sign + wrap in PEM envelope. Returns the .lic text."""
    # sort_keys + compact separators = deterministic bytes, so the signed
    # message exactly matches what the verifier reconstructs.
    payload_bytes = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    signature = private_key.sign(payload_bytes)

    payload_b64 = base64.b64encode(payload_bytes).decode("ascii")
    sig_b64 = base64.b64encode(signature).decode("ascii")

    return f"{PEM_HEADER}\n{payload_b64}\n.\n{sig_b64}\n{PEM_FOOTER}\n"


def save_license(text: str, out_dir: Path, customer_name: str) -> Path:
    slug = "".join(c if c.isalnum() else "_" for c in customer_name.strip().lower())[:40]
    stamp = date.today().isoformat()
    filename = f"spectra_license_{slug}_{stamp}.lic"
    out_path = Path(out_dir) / filename
    out_path.write_text(text, encoding="utf-8")
    return out_path


def append_history(payload: dict, history_path: Path) -> None:
    """Append the issued license to a local JSON log (for your records)."""
    history_path = Path(history_path)
    if history_path.exists():
        try:
            data = json.loads(history_path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                data = []
        except (OSError, json.JSONDecodeError):
            data = []
    else:
        data = []
    entry = {
        "issued_at": payload["issued_at"],
        "license_id": payload["license_id"],
        "customer": payload["customer"],
        "machine_fingerprint": payload["machine_fingerprint"],
        "valid_from": payload["valid_from"],
        "valid_until": payload["valid_until"],
        "max_machines": payload["max_machines"],
        "features": payload["features"],
    }
    data.append(entry)
    history_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
