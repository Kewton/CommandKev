"""HTTPS certificate handling shared by preset downloads and ``kev doctor``."""

from __future__ import annotations

import os
import ssl
import urllib.error
import urllib.request

CERTIFICATE_HELP = (
    "Cannot verify the HTTPS certificate. If you use python.org's Python, run "
    "Install Certificates.command; otherwise set SSL_CERT_FILE (or SSL_CERT_DIR) to "
    "a CA bundle and retry."
)


class CertificateVerifyError(urllib.error.URLError):
    """Raised when an HTTPS request fails TLS certificate verification."""

    def __str__(self) -> str:
        return str(self.reason)


def create_ssl_context() -> ssl.SSLContext:
    """Return an HTTPS context that respects user CA settings and falls back to certifi."""
    context = ssl.create_default_context()
    cert_file = os.environ.get("SSL_CERT_FILE")
    cert_dir = os.environ.get("SSL_CERT_DIR")
    if cert_file or cert_dir:
        context.load_verify_locations(cafile=cert_file or None, capath=cert_dir or None)
        return context
    try:
        import certifi
    except ImportError:
        return context
    context.load_verify_locations(certifi.where())
    return context


def urlopen(request: urllib.request.Request, *, timeout: float):
    """Open ``request`` with the TLS context applied to HTTPS URLs only."""
    url = request.full_url.lower()
    if url.startswith("https://"):
        return urllib.request.urlopen(request, timeout=timeout, context=create_ssl_context())
    return urllib.request.urlopen(request, timeout=timeout)


def is_certificate_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is, or wraps, a TLS certificate verification failure."""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, ssl.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(exc):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        return isinstance(reason, BaseException) and is_certificate_error(reason)
    return False


__all__ = [
    "CERTIFICATE_HELP",
    "CertificateVerifyError",
    "create_ssl_context",
    "is_certificate_error",
    "urlopen",
]
