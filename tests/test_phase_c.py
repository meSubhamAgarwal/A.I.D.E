"""Phase C verification tests: locally bundled Leaflet, strict OSM tile gating, and map intents."""

from __future__ import annotations

import io
import pathlib
import re
import tempfile
import urllib.request

import pytest

from aide import config
from aide.app import AideBridge, CSP_HEADER
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.network_guard import NetworkGuard
from aide.security.path_safety import PathGuard
from aide.services.app_index import AppIndex
from aide.services.system_actions import SystemActions


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_c_") as td:
        yield pathlib.Path(td)


def test_leaflet_bundled_locally_with_zero_cdns() -> None:
    ui_dir = config.ROOT / "aide" / "ui"
    leaflet_dir = ui_dir / "vendor" / "leaflet"
    assert (leaflet_dir / "leaflet.js").is_file()
    assert (leaflet_dir / "leaflet.css").is_file()
    assert (leaflet_dir / "images" / "marker-icon.png").is_file()

    html = (ui_dir / "index.html").read_text(encoding="utf-8")
    css = (ui_dir / "styles.css").read_text(encoding="utf-8")
    js = (ui_dir / "app.js").read_text(encoding="utf-8")
    l_css = (leaflet_dir / "leaflet.css").read_text(encoding="utf-8")

    for content in (html, css, js):
        assert "https://" not in content
        assert "http://" not in content
        assert "unpkg.com" not in content
        assert "fonts.googleapis.com" not in content

    # Bundled leaflet.css must not load any external url(...) resources
    assert not re.findall(r"url\(\s*['\"]?https?://", l_css, re.IGNORECASE)

    assert "default-src 'self'" in CSP_HEADER


def test_osm_tile_guard_three_way_gate(tmp_path: pathlib.Path) -> None:
    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(
        audit=audit,
        offline_mode=True,
        map_tiles_enabled=False,
    )
    try:
        # 1. Default: everything off -> blocked
        allowed, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert not allowed

        # 2. Offline off, tiles on, map view CLOSED -> still blocked
        guard.set_offline_mode(False)
        guard.set_map_tiles_enabled(True)
        allowed, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert not allowed

        # 3. Map view OPEN too -> now allowed on port 443
        guard.set_map_view_active(True)
        allowed, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert allowed

        # Non-OSM external hosts still blocked even when map is open
        allowed_other, _ = guard.check_target("nominatim.openstreetmap.org", 443)
        assert not allowed_other

        # Closing map view immediately blocks OSM again
        guard.set_map_view_active(False)
        allowed, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert not allowed

        # Turning Offline Mode on blocks even if map view & tiles are on
        guard.set_map_view_active(True)
        guard.set_offline_mode(True)
        allowed, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert not allowed
    finally:
        audit.close()


def test_tile_proxy_validation_and_fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    # Isolate Bridge audit DB in tmp_path so tests don't touch user's live data/aide.db
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "test_aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        # Out-of-bounds tile coordinates rejected
        code, _, _ = bridge.fetch_map_tile(25, 0, 0)
        assert code == 400
        code, _, _ = bridge.fetch_map_tile(2, 99, 0)
        assert code == 400

        # Blocked by default (offline_mode=True, tiles=False)
        code, _, _ = bridge.fetch_map_tile(2, 1, 1)
        assert code == 403

        # Enable offline_mode=False, map_tiles_enabled=True, map_view_active=True
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("map_tiles_enabled", True)
        bridge.set_map_view_active(True)

        seen_urls: list[str] = []

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=8):  # noqa: ARG001
            seen_urls.append(req.full_url)
            return FakeResp(b"\x89PNG\r\n\x1a\nFAKE_TILE")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        code, body, ctype = bridge.fetch_map_tile(2, 1, 1)
        assert code == 200
        assert ctype == "image/png"
        assert body.startswith(b"\x89PNG")
        assert seen_urls == ["https://tile.openstreetmap.org/2/1/1.png"]

        # Closing map view clears cache & blocks subsequent fetches
        bridge.set_map_view_active(False)
        code, _, _ = bridge.fetch_map_tile(2, 1, 2)
        assert code == 403
    finally:
        bridge.network_guard.uninstall()
        bridge.shutdown()


def test_brain_map_intent(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    cfg.setdefault("security", {})["offline_mode"] = True
    cfg.setdefault("map", {})["tiles_enabled"] = False
    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard([safe_sandbox], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, guard, audit)
    nav: list[str] = []
    brain = Brain(cfg, actions, audit, on_ui_navigate=lambda v: nav.append(v))
    try:
        reply = brain.handle("open map")
        assert nav == ["map"]
        assert "disabled" in reply.lower()
    finally:
        audit.close()
