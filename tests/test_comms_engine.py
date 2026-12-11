"""Tests for AIDE-V2 Communication & Vocabulary Engine, Boss/Sir Tone, Music & Math Fixes."""

from __future__ import annotations

import pathlib
import tempfile
from types import SimpleNamespace

import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.path_safety import PathGuard
from aide.services.app_index import AppIndex
from aide.services.comms import CommsEngine, ResponseMode
from aide.services.music_library import MusicLibrary
from aide.services.system_actions import SystemActions
from aide.services.tts_engine import CANONICAL_ACKS


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_comms_") as td:
        yield pathlib.Path(td)


def test_comms_modes_anti_repetition_and_sir_tone() -> None:
    comms = CommsEngine(config.load())

    assert comms.classify_mode("open_app") == ResponseMode.COMMAND
    assert comms.classify_mode("system_stats") == ResponseMode.TECHNICAL
    assert comms.classify_mode("greeting") == ResponseMode.CONVERSATIONAL
    assert comms.classify_mode("wake_call") == ResponseMode.CONVERSATIONAL
    assert comms.classify_mode("confirm_force_close", urgent=True) == ResponseMode.PRIORITY

    # Strips clichés and narration while preserving respectful 'sir'
    assert comms.polish("Certainly, I will now open Calculator, sir.") == "Open Calculator, sir."
    assert comms.polish("Of course! Here you go: Done, sir.") == "Done, sir."
    assert comms.polish("[Read-only file data: todo.txt]\nhello") == "[Read-only file data: todo.txt] hello"

    # Anti-repetition rotates variants naturally while keeping 'sir'
    g1 = comms.render("greeting")
    g2 = comms.render("greeting")
    g3 = comms.render("greeting")
    assert g1 != g2 and len({g1, g2, g3}) == 3
    assert all("sir" in g.lower() for g in (g1, g2, g3))

    assert comms.render("wake_call") == "At your service, sir."
    assert "sir" in comms.render("good_night").lower()
    assert "sir" in comms.render("good_evening").lower()
    assert comms.format_multi_already_open(["Notepad", "Calculator"]) == "Notepad and Calculator are both already open, sir."
    assert comms.format_multi_not_running(["Calculator", "Notepad"]) == "Neither Calculator nor Notepad is running right now, sir."

    # Canonical playback acks remain synchronized with TtsEngine's RAM cache
    ack_set = {a.lower() for a in CANONICAL_ACKS}
    for key in ("wake_call", "good_morning", "good_evening", "good_night", "music_pause", "music_resume", "music_next", "music_vol_down", "music_vol_up", "music_muted", "cancelled"):
        assert comms.render(key).lower() in ack_set


def test_brain_boss_greetings_silent_micro_music_batch_and_math_hesitation(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    cfg = config.load()
    music_dir = safe_sandbox / "Music"
    music_dir.mkdir()
    (music_dir / "Alpha Song.mp3").write_bytes(b"ID3DATA1")
    (music_dir / "Beta Song.mp3").write_bytes(b"ID3DATA2")
    cfg.setdefault("music", {})["library_root"] = str(music_dir)

    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard([safe_sandbox], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, guard, audit)
    lib = MusicLibrary(cfg, audit)
    cmds: list[tuple[str, list, str]] = []
    brain = Brain(cfg, actions, audit, music=lib, on_music_command=lambda c, t, m: cmds.append((c, t, m)))

    try:
        # 1. Greetings, wake-calls, check-ins & farewells
        assert brain.handle("Hey Jarvis wake up.") == "At your service, sir."
        assert brain.last_should_speak is True
        assert "good morning, sir" in brain.handle("Good morning.").lower()
        assert "good evening, sir" in brain.handle("Good evening.").lower()
        assert "good night, sir" in brain.handle("Good night.").lower()
        assert "sir" in brain.handle("Hello").lower()
        assert "sir" in brain.handle("How are you?").lower()
        assert "sir" in brain.handle("Goodbye").lower()
        assert "sir" in brain.handle("Thank you!").lower()
        assert len(cmds) == 0

        # 2. Math self-correction ("What is 68? What is 60 plus 40?" -> 100)
        r_math = brain.handle("What is 68? What is 60 plus 40?")
        assert "100" in r_math

        # 3. Close dedup + consolidated missing reply ("Calculator's. Calculator and Notepad.")
        monkeypatch.setattr(brain._app_ctrl, "find_running_indexed", lambda q=None: [])
        r_close_dup = brain.handle("Close Calculator's. Calculator and Notepad.")
        assert r_close_dup == "Neither Calculator nor Notepad is running right now, sir."

        # 4. Consolidated multi already-open reply
        app_np = SimpleNamespace(name="Notepad", target="notepad.exe", aliases=[])
        app_calc = SimpleNamespace(name="Calculator", target="calc.exe", aliases=[])
        monkeypatch.setattr(brain._app_ctrl, "find_running_indexed", lambda q=None: [
            {"app": app_np, "hwnds": [1], "pids": [10]} if q and "notepad" in q.lower()
            else {"app": app_calc, "hwnds": [2], "pids": [20]}
        ])
        r_both = brain.handle("Open Notepad and Calculator")
        assert r_both == "Notepad and Calculator are both already open, sir."

        # 5. Micro music tasks execute cleanly & silently (last_should_speak == False),
        #    and new controls (next/prev/forward/shuffle/random) all work
        r_rand = brain.handle("Play a random song")
        assert "random" in r_rand.lower() and cmds[-1][0] == "play_queue" and len(cmds[-1][1]) == 2
        assert brain.last_should_speak is True

        assert brain.handle("Next song") == "Skipped."
        assert brain.last_should_speak is False and cmds[-1][0] == "next"

        assert brain.handle("Previous song") == "Previous track."
        assert brain.last_should_speak is False and cmds[-1][0] == "prev"

        assert brain.handle("Skip forward") == "Skipped forward 15 seconds."
        assert brain.last_should_speak is False and cmds[-1][0] == "forward"

        assert brain.handle("Pause the music") == "Paused playback."
        assert brain.last_should_speak is False and cmds[-1][0] == "pause"

        assert brain.handle("Shuffle the queue") == "Shuffle enabled for the queue."
        assert brain.last_should_speak is False and cmds[-1][0] == "shuffle"

        # 6. Technical stats still include required keywords + sir
        r_stats = brain.handle("How much RAM is AIDE using?")
        assert "CPU is at" in r_stats and "MB" in r_stats and "sir" in r_stats
    finally:
        audit.close()
