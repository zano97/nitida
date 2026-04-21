"""Spectra — offline node-locked licensing.

Public API:
    from licensing import manager
    status = manager.get_status()
    request_bytes = manager.create_activation_request(name, email, organization)
    result = manager.install_license(license_text)
"""

from licensing import manager  # noqa: F401
