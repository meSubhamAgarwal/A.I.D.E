"""Phase E verification tests: local owned music library, mood folders, Range streaming, and Brain."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request

import pytest

from aide import config
from aide.app import AideBridge, _LocalUIServer, _make_ui_handler
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.path_safety import PathAccessError, PathGuard
from aide.services.app_index import AppIndex
from aide.services.music_library import MusicLibrary
from aide.services.system_actions import SystemActions


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_e_") as td:
        yield pathlib.Path(td)


def test_music_library_mood_folders_and_junction_safety(safe_sandbox: pathlib.Path) -> None:
    music_root = safe_sandbox / "Music"
    (music_root / "happy").mkdir(parents=True)
    (music_root / "chill").mkdir(parents=True)
    outside = safe_sandbox / "OutsideAudio"
    outside.mkdir()
    (outside / "leaked.mp3").write_bytes(b"ID3OUTSIDE")

    # Owned local files + non-audio file that must be ignored
    (music_root / "happy" / "Sunny_Day.mp3").write_bytes(b"ID3HAPPY123456")
    (music_root / "chill" / "Night_Rain.wav").write_bytes(b"RIFFCHILL123456")
    (music_root / "happy" / "notes.txt").write_text("ignore me", encoding="utf-8")

    # NTFS junction escape inside Music folder
    if os.name == "nt":
        junc = music_root / "escape_mood"
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )

    cfg = config.load()
    cfg.setdefault("music", {})["library_root"] = str(music_root)
    audit = AuditLogger(safe_sandbox / "audit.db")
    try:
        lib = MusicLibrary(cfg, audit)
        data = lib.list_library()
        assert len(data["tracks"]) == 2
        assert set(data["moods"]) == {"happy", "chill"}
        assert all(t["filename"] != "leaked.mp3" for t in data["tracks"])
        assert all(t["filename"] != "notes.txt" for t in data["tracks"])

        mood, tracks = lib.match_mood("happy")
        assert mood == "happy"
        assert len(tracks) == 1
        assert tracks[0].title == "Sunny Day"

        tr = lib.match_track("night rain")
        assert tr is not None
        assert tr.mood == "chill"

        with pytest.raises(PathAccessError):
            lib.get_track_file("0000000000000000")
    finally:
        audit.close()


def test_brain_music_intents_and_spotify_blocked(safe_sandbox: pathlib.Path) -> None:
    music_root = safe_sandbox / "Music"
    (music_root / "focus").mkdir(parents=True)
    (music_root / "focus" / "Deep_Work.mp3").write_bytes(b"ID3FOCUS")

    cfg = config.load()
    cfg.setdefault("music", {})["library_root"] = str(music_root)
    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard([safe_sandbox], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, guard, audit)
    lib = MusicLibrary(cfg, audit)
    cmds: list[tuple[str, list, str]] = []
    nav: list[str] = []

    brain = Brain(
        cfg=cfg,
        actions=actions,
        audit=audit,
        music=lib,
        on_ui_navigate=lambda v: nav.append(v),
        on_music_command=lambda c, t, m: cmds.append((c, t, m)),
    )
    try:
        r1 = brain.handle("play focus music")
        assert "focus" in r1.lower()
        assert cmds[-1][0] == "play_queue"
        assert len(cmds[-1][1]) == 1

        r2 = brain.handle("pause music")
        assert "paused" in r2.lower()
        assert cmds[-1][0] == "pause"

        r3 = brain.handle("next song")
        assert cmds[-1][0] == "next"

        r4 = brain.handle("open music")
        assert nav == ["music"]

        # Spotify / streaming stays disabled and aide.music stays unimported
        r5 = brain.handle("play spotify happy hits")
        assert "disabled" in r5.lower()
        assert "aide.music" not in sys.modules
    finally:
        audit.close()


def test_local_http_audio_range_stream(monkeypatch: pytest.MonkeyPatch, safe_sandbox: pathlib.Path) -> None:
    music_root = safe_sandbox / "Music"
    (music_root / "chill").mkdir(parents=True)
    payload = b"0123456789ABCDEF"
    (music_root / "chill" / "Test_Tone.mp3").write_bytes(payload)

    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    bridge = AideBridge()
    bridge.cfg.setdefault("music", {})["library_root"] = str(music_root)
    bridge.music = MusicLibrary(bridge.cfg, bridge.audit)

    server = _LocalUIServer(("127.0.0.1", 0), _make_ui_handler(config.ROOT / "aide" / "ui", bridge))
    port = server.server_address[1]
    bridge.network_guard.register_internal_port(port)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        tracks = bridge.list_music()["tracks"]
        assert len(tracks) == 1
        tid = tracks[0]["id"]

        # Partial Range request
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/music/track/{tid}",
            headers={"Range": "bytes=2-5"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            assert resp.status == 206
            assert resp.read() == b"2345"
            assert resp.headers.get("Content-Range") == f"bytes 2-5/{len(payload)}"

        # Unknown track ID rejected
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/music/track/deadbeefdeadbeef", timeout=3)
        assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        bridge.network_guard.uninstall()
        bridge.shutdown()

