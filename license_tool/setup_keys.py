"""One-shot bootstrap: generates the Ed25519 keypair used to sign licenses.

Run once, then:
  1. Keep ``keys/private.pem`` on THIS machine only, and back it up offline.
  2. Copy the printed PUBLIC KEY block into
     ``backend/licensing/public_key.py`` of the Spectra repo, replacing
     the ``LICENSE_PUBLIC_KEY_PEM`` placeholder.

If the private key is lost, you cannot issue new licenses and must:
  - generate a new keypair
  - update the client with the new public key
  - reissue licenses to all existing customers

Running this script again will REFUSE to overwrite an existing private key
unless you pass --force (prevents accidental rotation).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


KEYS_DIR = Path(__file__).resolve().parent / "keys"
PRIVATE_PATH = KEYS_DIR / "private.pem"
PUBLIC_PATH = KEYS_DIR / "public.pem"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Ed25519 signing keypair.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing keys (DANGEROUS — rotates the product key).",
    )
    args = parser.parse_args()

    KEYS_DIR.mkdir(parents=True, exist_ok=True)

    if PRIVATE_PATH.exists() and not args.force:
        print(f"refuse: {PRIVATE_PATH} already exists. Use --force to rotate.", file=sys.stderr)
        return 1

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    PRIVATE_PATH.write_bytes(private_pem)
    try:
        PRIVATE_PATH.chmod(0o600)
    except OSError:
        pass
    PUBLIC_PATH.write_bytes(public_pem)

    print(f"Private key written to: {PRIVATE_PATH}")
    print(f"Public key written to:  {PUBLIC_PATH}")
    print()
    print("=" * 68)
    print("PASTE THE FOLLOWING INTO backend/licensing/public_key.py:")
    print("=" * 68)
    print()
    print("LICENSE_PUBLIC_KEY_PEM: bytes = b\"\"\"" + public_pem.decode("ascii").rstrip() + "\n\"\"\"")
    print()
    print("=" * 68)
    print("BACK UP `keys/private.pem` OFFLINE (USB, password manager, etc.).")
    print("If you lose it, you cannot sign new licenses.")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
