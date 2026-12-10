"""Phase D security verification suite: traversal/symlink/junctions, blocked hosts, and zero file leakage."""

from __future__ import annotations

import ast
import io
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

import pytest

from aide import config
from aide.app import AideBridge
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.network_guard import NetworkBlockedError, NetworkGuard
from aide.security.path_safety import PathAccessError, PathGuard
from aide.services.app_index import AppIndex
from aide.services.system_actions import SystemActions


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_sec_d_") as td:
        yield pathlib.Path(td)


def test_path_traversal_symlink_and_junction_escapes(safe_sandbox: pathlib.Path) -> None:
    allowed = safe_sandbox / "AllowedDocs"
    allowed.mkdir()
    outside = safe_sandbox / "OutsidePrivate"
    outside.mkdir()
    (outside / "private.txt").write_text("TOP_SECRET_DATA", encoding="utf-8")

    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard(
        [allowed],
        audit=audit,
        internal_dirs=[config.DATA_DIR, config.MODELS_DIR],
        max_read_bytes=4096,
    )
    try:
        # 1. Traversal variants
        for bad in (
            str(allowed / ".." / "OutsidePrivate" / "private.txt"),
            f"{allowed}\\..\\OutsidePrivate\\private.txt",
            str(allowed / "sub" / ".." / ".." / "OutsidePrivate" / "private.txt"),
            r"\\localhost\c$\Windows\win.ini",
            str(allowed / "notes.txt:zone_identifier"),
            str(allowed / "bad\x00.txt"),
        ):
            with pytest.raises(PathAccessError):
                guard.validate(bad, must_exist=False)

        # 2. Sensitive system/user locations
        for sens in (
            r"C:\Windows\System32\cmd.exe",
            r"C:\Program Files\ExampleApp\config.toml",
            str(pathlib.Path.home() / "AppData" / "Roaming" / "secret.txt"),
            str(pathlib.Path.home() / ".ssh" / "id_ed25519"),
            str(pathlib.Path.home() / "Google" / "Chrome" / "User Data" / "Default" / "Login Data"),
            str(config.DATA_DIR / "aide.db"),
            str(config.MODELS_DIR / "whisper"),
        ):
            with pytest.raises(PathAccessError):
                guard.validate(sens, must_exist=False)

        # 3. NTFS junction escape (Windows)
        if os.name == "nt":
            junction = allowed / "junc_escape"
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0 and junction.exists()
            with pytest.raises(PathAccessError):
                guard.validate(junction / "private.txt")

        # 4. Symlink escape (tested whenever OS privilege allows creating symlinks)
        symlink_path = allowed / "sym_escape.txt"
        try:
            os.symlink(outside / "private.txt", symlink_path)
        except OSError:
            symlink_path = None
        if symlink_path is not None:
            with pytest.raises(PathAccessError):
                guard.validate(symlink_path)
    finally:
        audit.close()


def test_blocked_hosts_and_dns_fail_and_log(tmp_path: pathlib.Path) -> None:
    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(audit=audit, offline_mode=True, map_tiles_enabled=False)
    guard.install()
    try:
        # HTTP/HTTPS outbound blocked
        with pytest.raises((NetworkBlockedError, urllib.error.URLError)) as exc:
            urllib.request.urlopen("https://api.openai.com/v1/chat/completions", timeout=2)
        if isinstance(exc.value, urllib.error.URLError):
            assert isinstance(exc.value.reason, NetworkBlockedError)

        # Direct IP connect blocked
        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("8.8.8.8", 443), timeout=1)

        # Raw socket.connect blocked
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(NetworkBlockedError):
                s.connect(("192.168.1.50", 80))
        finally:
            s.close()

        # DNS lookup blocked
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("exfil-test.example.org", 443)

        events = audit.recent(20, category="network")
        assert len(events) >= 4
        assert all(ev["status"] == "blocked" for ev in events[:4])
    finally:
        guard.uninstall()
        audit.close()


def test_no_file_content_appears_in_outbound_requests(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    sentinel = "SECRET_FILE_SENTINEL_99421"
    docs = safe_sandbox / "Docs"
    docs.mkdir()
    secret_file = docs / "secret_doc.txt"
    secret_file.write_text(f"Confidential notes: {sentinel}", encoding="utf-8")

    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    bridge = AideBridge()
    try:
        # Point PathGuard strictly at our sandbox Docs folder
        bridge.path_guard.set_allowed_roots([docs])

        # Read the secret file locally via Brain & UI bridge
        reply = bridge.brain.handle("read file secret_doc")
        assert sentinel in reply
        file_res = bridge.read_file(str(secret_file))
        assert sentinel in file_res["content"]

        captured_requests: list[tuple[str, bytes, dict]] = []

        class FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=10):  # noqa: ARG001
            body = req.data or b""
            captured_requests.append((req.full_url, body, dict(req.header_items())))
            if "11434" in req.full_url:
                return FakeResp(b'{"message": {"content": "Hello from local Ollama."}}')
            return FakeResp(b"\x89PNG\r\n\x1a\nTILE")

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

        # Enable local Ollama chat and send an unrelated user chat message
        bridge.set_setting("llm_enabled", True)
        chat_reply = bridge.brain.handle("tell me a short greeting")
        assert "Ollama" in chat_reply

        # Enable OSM tiles with map open and fetch a tile
        bridge.set_setting("offline_mode", False)
        bridge.set_setting("map_tiles_enabled", True)
        bridge.set_map_view_active(True)
        code, _, _ = bridge.fetch_map_tile(3, 2, 1)
        assert code == 200

        assert len(captured_requests) == 2
        for url, body, headers in captured_requests:
            blob = f"{url} {body.decode('utf-8', errors='ignore')} {headers}"
            assert sentinel not in blob
            assert "secret_doc" not in blob
    finally:
        bridge.network_guard.uninstall()
        bridge.shutdown()


def test_no_unsafe_code_patterns_and_disabled_v01_modules() -> None:
    aide_dir = config.ROOT / "aide"
    for py_file in aide_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        raise AssertionError(f"shell=True found in {py_file}:{node.lineno}")
                if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                    raise AssertionError(f"{node.func.id}() found in {py_file}:{node.lineno}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "evaluate_js":
                    raise AssertionError(f"evaluate_js() found in {py_file}:{node.lineno}")

    for js_file in (aide_dir / "ui").glob("*.js"):
        text = js_file.read_text(encoding="utf-8")
        assert not re.search(r"\beval\s*\(", text), f"eval() found in {js_file}"

    # Verify v0.1 email and music modules remain intact on disk but unimported
    assert (aide_dir / "mail.py").is_file()
    assert (aide_dir / "music.py").is_file()
    assert "aide.mail" not in sys.modules
    assert "aide.music" not in sys.modules
