"""Embedded Ed25519 public key used to verify license files.

The matching private key is held ONLY on the vendor's machine, inside
``license_tool/keys/private.pem``. Rotating this key requires:
  1. regenerating a keypair with ``license_tool/setup_keys.py``
  2. replacing the ``LICENSE_PUBLIC_KEY_PEM`` constant below
  3. reissuing licenses to all existing customers
  4. shipping a new client release

The constant is bytes so ``cryptography.hazmat.primitives.serialization`` can
load it directly without re-encoding at runtime.
"""

LICENSE_PUBLIC_KEY_PEM: bytes = b"""-----BEGIN PUBLIC KEY-----
MCowBQYDK2VwAyEAoE+LMBTeAr+U4UzejijcQp6Uw1P5hz6LLfP2JUNxqWM=
-----END PUBLIC KEY-----
"""

