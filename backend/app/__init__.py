# backend/app/__init__.py
__version__ = "1.0.0"

from .utils.ssl_setup import ensure_windows_ssl_bundle

ensure_windows_ssl_bundle()

# Commented out until we build ASGARD
# from .integration.plugin import MIMIRPlugin
# __all__ = ["MIMIRPlugin"]