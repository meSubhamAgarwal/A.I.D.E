"""Phase A verification tests: NetworkGuard, PathGuard, AppIndex, Brain, and offline voice models."""

from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import tempfile
import urllib.error
import urllib.request

import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.network_guard import NetworkBlockedError, NetworkGuard
from aide.security.path_safety import PathAccessError, PathGuard
from aide.services.app_index import AppIndex
from aide.services.system_actions import SystemActions
from aide.services.voice_engine import VoiceEngine


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    """Create a temporary sandbox outside AppData/Program Files so PathGuard treats it as normal user space."""
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_") as td:
        yield pathlib.Path(td)


def test_network_guard_blocks_outbound_and_allows_localhost(tmp_path: pathlib.Path) -> None:
    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(
        audit=audit,
        ollama_host="http://localhost:11434",
        ollama_enabled=False,
        offline_mode=True,
        map_tiles_enabled=False,
    )
    guard.install()
    try:
        with pytest.raises((NetworkBlockedError, urllib.error.URLError)) as exc_info:
            urllib.request.urlopen("https://example.com", timeout=2)
        if isinstance(exc_info.value, urllib.error.URLError):
            assert isinstance(exc_info.value.reason, NetworkBlockedError)

        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("1.1.1.1", 443), timeout=1)

        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("192.168.1.10", 80), timeout=1)

        # Ollama disabled -> localhost:11434 is blocked
        allowed, _ = guard.check_target("127.0.0.1", 11434)
        assert not allowed

        # Enable Ollama -> localhost:11434 allowed, external still blocked
        guard.set_ollama_enabled(True)
        allowed, _ = guard.check_target("127.0.0.1", 11434)
        assert allowed
        allowed_ext, _ = guard.check_target("tile.openstreetmap.org", 443)
        assert not allowed_ext

        counts = audit.summary_counts()
        assert counts["blocked_network"] >= 3
    finally:
        guard.uninstall()
        audit.close()


def test_path_guard_blocks_traversal_sensitive_and_junctions(safe_sandbox: pathlib.Path) -> None:
    root = safe_sandbox / "Docs"
    root.mkdir()
    outside = safe_sandbox / "OutsideSecret"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret", encoding="utf-8")

    safe_file = root / "notes.txt"
    safe_file.write_text("hello aide", encoding="utf-8")

    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard([root], audit=audit, internal_dirs=[safe_sandbox / "internal"], max_read_bytes=1024)
    try:
        # Allowed read + size limit truncation
        big = root / "big.txt"
        big.write_text("A" * 2048, encoding="utf-8")
        text, truncated = guard.read_text_safe(big)
        assert len(text) == 1024
        assert truncated is True

        # Traversal blocked
        with pytest.raises(PathAccessError):
            guard.validate(str(root / ".." / "OutsideSecret" / "secret.txt"))

        # Outside root blocked
        with pytest.raises(PathAccessError):
            guard.validate(outside / "secret.txt")

        # Sensitive locations blocked
        with pytest.raises(PathAccessError):
            guard.validate(r"C:\Windows\System32\drivers\etc\hosts", must_exist=False)
        with pytest.raises(PathAccessError):
            guard.validate(pathlib.Path.home() / ".ssh" / "id_rsa", must_exist=False)
        with pytest.raises(PathAccessError):
            guard.validate(pathlib.Path.home() / "AppData" / "Local" / "test.txt", must_exist=False)

        # ADS & UNC blocked
        with pytest.raises(PathAccessError):
            guard.validate(str(safe_file) + ":hidden")
        with pytest.raises(PathAccessError):
            guard.validate(r"\\127.0.0.1\c$\test.txt", must_exist=False)

        # NTFS junction escape inside allowed root blocked
        if os.name == "nt":
            junction = root / "escape_junction"
            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and junction.exists():
                with pytest.raises(PathAccessError):
                    guard.validate(junction / "secret.txt")
    finally:
        audit.close()


def test_app_index_and_brain_intents(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    audit = AuditLogger(safe_sandbox / "audit.db")
    docs = safe_sandbox / "Documents"
    docs.mkdir()
    (docs / "todo.txt").write_text("buy milk", encoding="utf-8")

    path_guard = PathGuard([docs], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, path_guard, audit)
    brain = Brain(cfg, actions, audit)

    try:
        # Calculator should be indexed and fuzzy-matchable
        calc = app_index.match("calc")
        assert calc is not None
        assert "calc" in calc.name.lower()

        # Date & time intent
        dt_reply = brain.handle("what time is it?")
        assert "It's " in dt_reply

        # Safe file read
        read_reply = brain.handle("read file todo")
        assert "buy milk" in read_reply
        assert "[Read-only file data:" in read_reply

        # Email & Spotify streaming stay disabled
        assert "disabled" in brain.handle("check my emails").lower()
        assert "disabled" in brain.handle("play happy music on spotify").lower()

        # Existing v0.1 modules remain intact on disk
        assert (config.ROOT / "aide" / "mail.py").is_file()
        assert (config.ROOT / "aide" / "music.py").is_file()
    finally:
        audit.close()


def test_offline_voice_models_load_with_network_blocked(tmp_path: pathlib.Path) -> None:
    cfg = config.load()
    audit = AuditLogger(tmp_path / "audit.db")
    guard = NetworkGuard(audit=audit, offline_mode=True)
    guard.install()
    engine = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    try:
        vosk_model = engine._ensure_vosk()
        assert vosk_model is not None
        stt_model = engine._ensure_stt()
        assert stt_model is not None
        counts = audit.summary_counts()
        assert counts["blocked_network"] == 0
    finally:
        guard.uninstall()
        audit.close()
