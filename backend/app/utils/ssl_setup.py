# backend/app/utils/ssl_setup.py
"""
Windows SSL/TLS Certificate Store Bridge
=========================================
On Windows machines with local TLS inspection (e.g., AVG Web Shield, corporate
proxies, or antivirus HTTPS scanning), root CAs live in the Windows Certificate
Store rather than certifi's static cacert.pem.

This helper builds a combined PEM bundle (certifi + Windows ROOT/CA stores)
in the OS temp directory and points REQUESTS_CA_BUNDLE, SSL_CERT_FILE, and
CURL_CA_BUNDLE to it so requests, httpx/openai, and curl_cffi/yfinance all
verify HTTPS certificates cleanly without disabling verification.
"""
import os
import ssl
import sys
import tempfile
import time
from pathlib import Path

_BUNDLE_MAX_AGE_SECONDS = 86400  # 24 hours


def ensure_windows_ssl_bundle(force_refresh: bool = False) -> str | None:
    """Ensure a combined certifi + Windows system CA bundle exists and configure env vars."""
    if sys.platform != "win32":
        return None

    try:
        import certifi
        certifi_path = certifi.where()
    except Exception:
        return None

    if not certifi_path or not os.path.exists(certifi_path):
        return None

    bundle_path = Path(tempfile.gettempdir()) / "mimir_ca_bundle.pem"
    needs_build = force_refresh or not bundle_path.exists() or bundle_path.stat().st_size == 0
    if not needs_build:
        age = time.time() - bundle_path.stat().st_mtime
        if age > _BUNDLE_MAX_AGE_SECONDS:
            needs_build = True

    if needs_build:
        try:
            parts = [Path(certifi_path).read_text(encoding="utf-8", errors="replace")]
            seen = set()
            for store in ("ROOT", "CA"):
                try:
                    for cert_bytes, encoding, _trust in ssl.enum_certificates(store):
                        if encoding == "x509_asn" and cert_bytes not in seen:
                            seen.add(cert_bytes)
                            parts.append(ssl.DER_cert_to_PEM_cert(cert_bytes))
                except Exception:
                    continue

            tmp_path = bundle_path.with_suffix(".pem.tmp")
            tmp_path.write_text("\n".join(parts), encoding="utf-8")
            os.replace(tmp_path, bundle_path)
        except Exception:
            if not bundle_path.exists():
                return None

    bundle_str = str(bundle_path)
    os.environ["REQUESTS_CA_BUNDLE"] = bundle_str
    os.environ["SSL_CERT_FILE"] = bundle_str
    os.environ["CURL_CA_BUNDLE"] = bundle_str
    return bundle_str
