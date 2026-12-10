"""App-level outbound network guard hooking Python's socket layer."""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import threading
import time
from typing import Any, Callable, Iterator
from urllib.parse import urlparse

from .audit import AuditLogger

OSM_TILE_HOST = "tile.openstreetmap.org"
LIVE_DATA_HOSTS = frozenset(
    {
        "geocoding-api.open-meteo.com",
        "api.open-meteo.com",
        "rss.marketingtools.apple.com",
        "en.wikipedia.org",
        "api.duckduckgo.com",
    }
)
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class NetworkBlockedError(PermissionError):
    """Raised when an outbound connection violates AIDE's local-only network policy."""


def _normalize_host(host: str | bytes | None) -> str:
    if host is None:
        return ""
    if isinstance(host, bytes):
        host = host.decode("ascii", errors="ignore")
    h = host.strip().lower().rstrip(".")
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    # Strip IPv6 zone index if present
    if "%" in h:
        h = h.split("%", 1)[0]
    return h


def _is_loopback(host: str) -> bool:
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            return ip.ipv4_mapped.is_loopback
        return ip.is_loopback
    except ValueError:
        return False


class NetworkGuard:
    """Blocks all outbound sockets except explicitly allowed local/OSM targets."""

    def __init__(
        self,
        audit: AuditLogger,
        ollama_host: str = "http://localhost:11434",
        ollama_enabled: bool = False,
        offline_mode: bool = True,
        map_tiles_enabled: bool = False,
        cloud_enabled: bool = False,
        cloud_host: str = "",
        live_web_enabled: bool = False,
    ) -> None:
        self._audit = audit
        self._lock = threading.Lock()
        self._installed = False
        self._offline_mode = bool(offline_mode)
        self._map_tiles_enabled = bool(map_tiles_enabled)
        self._map_view_active = False
        self._ollama_enabled = bool(ollama_enabled)
        self._ollama_port = self._parse_port(ollama_host, 11434)
        self._cloud_enabled = bool(cloud_enabled)
        self._cloud_host = _normalize_host(cloud_host)
        self._live_web_enabled = bool(live_web_enabled)
        self._cloud_inflight_hosts: dict[str, int] = {}
        self._cloud_resolved_ips: dict[str, float] = {}
        self._live_inflight_hosts: dict[str, int] = {}
        self._live_resolved_ips: dict[str, float] = {}
        self._internal_ports: set[int] = set()
        # Temporarily allowed resolved IPs for OSM only while map tiles are actively permitted
        self._osm_resolved_ips: dict[str, float] = {}

        # Original stdlib socket functions saved on install
        self._orig_socket_cls = socket.socket
        self._orig_connect: Callable[..., Any] | None = None
        self._orig_connect_ex: Callable[..., Any] | None = None
        self._orig_create_connection: Callable[..., Any] | None = None
        self._orig_getaddrinfo: Callable[..., Any] | None = None

    @staticmethod
    def _parse_port(url: str, default: int) -> int:
        try:
            parsed = urlparse(url)
            return int(parsed.port or default)
        except Exception:
            return default

    @property
    def offline_mode(self) -> bool:
        with self._lock:
            return self._offline_mode

    def set_offline_mode(self, enabled: bool) -> None:
        with self._lock:
            self._offline_mode = bool(enabled)
            if self._offline_mode:
                self._osm_resolved_ips.clear()
                self._cloud_resolved_ips.clear()
                self._live_resolved_ips.clear()
        self._audit.log_action(
            "network_policy",
            "offline_mode",
            "allowed",
            f"offline_mode={bool(enabled)}",
        )

    def set_map_tiles_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._map_tiles_enabled = bool(enabled)
            if not self._map_tiles_enabled:
                self._osm_resolved_ips.clear()

    def set_map_view_active(self, active: bool) -> None:
        with self._lock:
            self._map_view_active = bool(active)
            if not self._map_view_active:
                self._osm_resolved_ips.clear()

    def set_ollama_enabled(self, enabled: bool, ollama_host: str | None = None) -> None:
        with self._lock:
            self._ollama_enabled = bool(enabled)
            if ollama_host:
                self._ollama_port = self._parse_port(ollama_host, 11434)

    def set_cloud_enabled(self, enabled: bool, cloud_host: str | None = None) -> None:
        with self._lock:
            self._cloud_enabled = bool(enabled)
            if cloud_host is not None:
                self._cloud_host = _normalize_host(cloud_host)
            if not self._cloud_enabled:
                self._cloud_resolved_ips.clear()
                self._live_resolved_ips.clear()

    def set_live_web_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._live_web_enabled = bool(enabled)
            if not self._live_web_enabled:
                self._live_resolved_ips.clear()

    @contextlib.contextmanager
    def live_data_scope(self, host: str) -> Iterator[None]:
        """Temporarily allow 443 sockets to an allowlisted public read-only data host while in flight."""
        norm = _normalize_host(host)
        with self._lock:
            self._live_inflight_hosts[norm] = self._live_inflight_hosts.get(norm, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                cur = self._live_inflight_hosts.get(norm, 0) - 1
                if cur <= 0:
                    self._live_inflight_hosts.pop(norm, None)
                    if not self._live_inflight_hosts:
                        self._live_resolved_ips.clear()
                else:
                    self._live_inflight_hosts[norm] = cur

    def _live_host_currently_allowed(self, host_norm: str) -> bool:
        with self._lock:
            return (
                not self._offline_mode
                and self._cloud_enabled
                and self._live_web_enabled
                and host_norm in LIVE_DATA_HOSTS
                and self._live_inflight_hosts.get(host_norm, 0) > 0
            )

    def _any_live_currently_allowed(self) -> bool:
        with self._lock:
            return (
                not self._offline_mode
                and self._cloud_enabled
                and self._live_web_enabled
                and bool(self._live_inflight_hosts)
            )

    @contextlib.contextmanager
    def cloud_request_scope(self, host: str) -> Iterator[None]:
        """Temporarily allow 443 sockets to exact cloud provider host ONLY while request is in flight."""
        norm = _normalize_host(host)
        with self._lock:
            self._cloud_inflight_hosts[norm] = self._cloud_inflight_hosts.get(norm, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                cur = self._cloud_inflight_hosts.get(norm, 0) - 1
                if cur <= 0:
                    self._cloud_inflight_hosts.pop(norm, None)
                    self._cloud_resolved_ips.clear()
                else:
                    self._cloud_inflight_hosts[norm] = cur

    def _cloud_host_currently_allowed(self, host_norm: str) -> bool:
        with self._lock:
            return (
                not self._offline_mode
                and self._cloud_enabled
                and bool(self._cloud_host)
                and host_norm == self._cloud_host
                and self._cloud_inflight_hosts.get(host_norm, 0) > 0
            )

    def _any_cloud_currently_allowed(self) -> bool:
        with self._lock:
            return (
                not self._offline_mode
                and self._cloud_enabled
                and bool(self._cloud_host)
                and self._cloud_inflight_hosts.get(self._cloud_host, 0) > 0
            )

    def register_internal_port(self, port: int) -> None:
        """Allow AIDE's own local loopback UI/tile server port."""
        with self._lock:
            self._internal_ports.add(int(port))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "installed": self._installed,
                "offline_mode": self._offline_mode,
                "map_tiles_enabled": self._map_tiles_enabled,
                "map_view_active": self._map_view_active,
                "ollama_enabled": self._ollama_enabled,
                "ollama_port": self._ollama_port,
                "cloud_enabled": self._cloud_enabled,
                "cloud_host": self._cloud_host,
                "cloud_in_flight": sum(self._cloud_inflight_hosts.values()),
                "live_web_enabled": self._live_web_enabled,
                "live_in_flight": sum(self._live_inflight_hosts.values()),
            }

    def _osm_currently_allowed(self) -> bool:
        with self._lock:
            return (
                not self._offline_mode
                and self._map_tiles_enabled
                and self._map_view_active
            )

    def check_target(self, host: str, port: int, log_loopback: bool = False) -> tuple[bool, str]:
        """Return (allowed, reason) for a target host/port."""
        norm = _normalize_host(host)
        if not norm:
            return False, "empty host"

        if _is_loopback(norm):
            with self._lock:
                if port in self._internal_ports:
                    return True, "internal_ui_loopback"
                if self._ollama_enabled and port == self._ollama_port:
                    return True, "local_ollama"
            # Ephemeral local socket pairs (e.g. asyncio/socketpair or local server accept)
            # Note: outbound connects to arbitrary loopback ports other than UI/Ollama are blocked
            # unless port == 0 (bind/wildcard).
            if port == 0:
                return True, "loopback_ephemeral"
            return False, f"loopback port {port} is not allowlisted"

        if norm == OSM_TILE_HOST:
            if port in (80, 443) and self._osm_currently_allowed():
                return True, "openstreetmap_tiles"
            return False, "openstreetmap disabled (requires offline_mode=off, tiles=on, map_view=open)"

        # Check if host is a freshly resolved IP for OSM while OSM is actively permitted
        if self._osm_currently_allowed() and port in (80, 443):
            with self._lock:
                exp = self._osm_resolved_ips.get(norm)
                if exp and exp > time.time():
                    return True, "openstreetmap_tiles_ip"

        # Allow exact configured cloud provider host over 443 ONLY while cloud enabled, online, and request in flight
        if port == 443 and self._cloud_host_currently_allowed(norm):
            return True, "cloud_llm_https"
        if port == 443 and self._any_cloud_currently_allowed():
            with self._lock:
                exp_c = self._cloud_resolved_ips.get(norm)
                if exp_c and exp_c > time.time():
                    return True, "cloud_llm_https_ip"

        # Allowlisted public read-only live data feeds over 443 ONLY when cloud + live_web + online + in-flight
        if port == 443 and self._live_host_currently_allowed(norm):
            return True, "live_web_https"
        if port == 443 and self._any_live_currently_allowed():
            with self._lock:
                exp_l = self._live_resolved_ips.get(norm)
                if exp_l and exp_l > time.time():
                    return True, "live_web_https_ip"

        return False, "outbound host blocked by AIDE local-only policy"

    def _guard_and_log(self, host: str, port: int, action_label: str = "connect") -> None:
        allowed, reason = self.check_target(host, port)
        # Skip noisy logging for AIDE's own internal UI loopback traffic
        if reason != "internal_ui_loopback":
            self._audit.log_network(
                _normalize_host(host) or "<empty>",
                int(port),
                "allowed" if allowed else "blocked",
                f"{action_label}: {reason}",
            )
        if not allowed:
            raise NetworkBlockedError(
                f"Blocked outbound network request to {host}:{port} ({reason})"
            )

    def install(self) -> None:
        """Install process-wide hooks on Python's socket module (idempotent)."""
        with self._lock:
            if self._installed:
                return
            self._orig_connect = socket.socket.connect
            self._orig_connect_ex = socket.socket.connect_ex
            self._orig_create_connection = socket.create_connection
            self._orig_getaddrinfo = socket.getaddrinfo
            self._installed = True

        guard = self
        orig_connect = self._orig_connect
        orig_connect_ex = self._orig_connect_ex
        orig_create_connection = self._orig_create_connection
        orig_getaddrinfo = self._orig_getaddrinfo

        def _extract_host_port(address: Any) -> tuple[str, int]:
            if isinstance(address, tuple) and len(address) >= 2:
                return str(address[0]), int(address[1])
            return str(address), 0

        def guarded_connect(sock_self: socket.socket, address: Any) -> Any:
            if sock_self.family in (socket.AF_INET, socket.AF_INET6):
                host, port = _extract_host_port(address)
                guard._guard_and_log(host, port, "socket.connect")
            return orig_connect(sock_self, address)

        def guarded_connect_ex(sock_self: socket.socket, address: Any) -> Any:
            if sock_self.family in (socket.AF_INET, socket.AF_INET6):
                host, port = _extract_host_port(address)
                guard._guard_and_log(host, port, "socket.connect_ex")
            return orig_connect_ex(sock_self, address)

        def guarded_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
            host, port = _extract_host_port(address)
            guard._guard_and_log(host, port, "socket.create_connection")
            return orig_create_connection(address, *args, **kwargs)

        def guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
            norm = _normalize_host(host)
            try:
                p_int = int(port) if port is not None and str(port).isdigit() else 0
            except Exception:
                p_int = 0
            if norm and not _is_loopback(norm):
                # Only allow DNS resolution for OSM when OSM is actively permitted
                if norm == OSM_TILE_HOST and guard._osm_currently_allowed():
                    results = orig_getaddrinfo(host, port, *args, **kwargs)
                    exp = time.time() + 60.0
                    with guard._lock:
                        for item in results:
                            sockaddr = item[4]
                            if isinstance(sockaddr, tuple) and sockaddr:
                                guard._osm_resolved_ips[_normalize_host(sockaddr[0])] = exp
                    return results
                # Only allow DNS resolution for exact active cloud host over 443 during an in-flight call
                if p_int in (0, 443) and guard._cloud_host_currently_allowed(norm):
                    results = orig_getaddrinfo(host, port, *args, **kwargs)
                    exp = time.time() + 30.0
                    with guard._lock:
                        for item in results:
                            sockaddr = item[4]
                            if isinstance(sockaddr, tuple) and sockaddr:
                                guard._cloud_resolved_ips[_normalize_host(sockaddr[0])] = exp
                    return results
                if p_int in (0, 443) and guard._live_host_currently_allowed(norm):
                    results = orig_getaddrinfo(host, port, *args, **kwargs)
                    exp = time.time() + 30.0
                    with guard._lock:
                        for item in results:
                            sockaddr = item[4]
                            if isinstance(sockaddr, tuple) and sockaddr:
                                guard._live_resolved_ips[_normalize_host(sockaddr[0])] = exp
                    return results
                guard._audit.log_network(
                    norm,
                    p_int,
                    "blocked",
                    "socket.getaddrinfo: DNS lookup blocked by local-only policy",
                )
                raise NetworkBlockedError(
                    f"Blocked DNS resolution for '{norm}' (local-only policy)"
                )
            return orig_getaddrinfo(host, port, *args, **kwargs)

        socket.socket.connect = guarded_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
        socket.create_connection = guarded_create_connection  # type: ignore[assignment]
        socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]

    def uninstall(self) -> None:
        """Restore original socket functions (primarily for test cleanup)."""
        with self._lock:
            if not self._installed:
                return
            if self._orig_connect:
                socket.socket.connect = self._orig_connect  # type: ignore[method-assign]
            if self._orig_connect_ex:
                socket.socket.connect_ex = self._orig_connect_ex  # type: ignore[method-assign]
            if self._orig_create_connection:
                socket.create_connection = self._orig_create_connection  # type: ignore[assignment]
            if self._orig_getaddrinfo:
                socket.getaddrinfo = self._orig_getaddrinfo  # type: ignore[assignment]
            self._installed = False

