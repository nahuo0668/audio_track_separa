"""Local web application (stdlib HTTP server + static frontend)."""
from .api import create_server, serve  # noqa: F401

__all__ = ["create_server", "serve"]
