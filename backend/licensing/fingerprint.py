"""Cross-platform hardware fingerprint for node-locked licensing.

Combines MAC address, platform-specific machine UUID, and CPU identifiers into
a single SHA-256 digest. Stable across reboots; changes only when the user
switches machine or reinstalls the OS.
"""

from __future__ import annotations

import hashlib
import platform
import re
import subprocess
import sys
import uuid
from functools import lru_cache
from pathlib import Path


_SUBPROCESS_TIMEOUT = 2.0


def _run(cmd: list[str]) -> str:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT,
            check=False,
        )
        return result.stdout or ""
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return ""


def _macos_platform_uuid() -> str:
    out = _run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"])
    match = re.search(r'"IOPlatformUUID"\s*=\s*"([^"]+)"', out)
    return match.group(1) if match else ""


def _windows_platform_uuid() -> str:
    out = _run(["wmic", "csproduct", "get", "uuid"])
    for line in out.splitlines():
        line = line.strip()
        if line and line.lower() != "uuid":
            return line
    # PowerShell fallback for systems where wmic is disabled (Win 11+)
    out = _run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance -ClassName Win32_ComputerSystemProduct).UUID",
        ]
    )
    return out.strip()


def _linux_machine_id() -> str:
    for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            value = Path(candidate).read_text().strip()
            if value:
                return value
        except OSError:
            continue
    return ""


def _platform_uuid() -> str:
    if sys.platform == "darwin":
        return _macos_platform_uuid()
    if sys.platform.startswith("win"):
        return _windows_platform_uuid()
    if sys.platform.startswith("linux"):
        return _linux_machine_id()
    return ""


@lru_cache(maxsize=1)
def compute_fingerprint() -> str:
    """Return a stable SHA-256 fingerprint of this machine.

    Format: ``sha256:<64 hex chars>``. Cached for the process lifetime since
    the values it depends on do not change at runtime.
    """
    parts = [
        f"mac={uuid.getnode()}",
        f"plat={_platform_uuid()}",
        f"os={platform.system()}",
        f"arch={platform.machine()}",
        f"proc={platform.processor() or ''}",
    ]
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def machine_info() -> dict:
    """Small metadata packet shipped alongside a fingerprint in activation
    requests — helps the vendor identify the machine in license records."""
    return {
        "fingerprint": compute_fingerprint(),
        "hostname": platform.node(),
        "platform": sys.platform,
        "os_release": platform.release(),
    }
