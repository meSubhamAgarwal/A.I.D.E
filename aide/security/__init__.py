"""AIDE security package: network guard, path safety, audit log, and Windows Credential Manager secrets."""

from .audit import AuditLogger
from .network_guard import NetworkBlockedError, NetworkGuard
from .path_safety import PathAccessError, PathGuard
from .secrets import delete_secret, get_secret, set_secret

__all__ = [
    "AuditLogger",
    "NetworkBlockedError",
    "NetworkGuard",
    "PathAccessError",
    "PathGuard",
    "delete_secret",
    "get_secret",
    "set_secret",
]

