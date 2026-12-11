"""Part F2 verification tests: Tier 1 order-independent NLU, rapidfuzz, and clarifying questions."""

from __future__ import annotations

import pathlib
import tempfile

import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.path_safety import PathGuard
from aide.services.app_index import AppIndex
from aide.services.calendar_store import CalendarStore
from aide.services.music_library import MusicLibrary
from aide.services.nlu import parse_utterance
from aide.services.scheduler import SchedulerService
from aide.services.system_actions import SystemActions


@pytest.fixture()
def nlu_brain(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_f2_") as td:
        sb = pathlib.Path(td)
        docs = sb / "Documents"
        downloads = sb / "Downloads"
        docs.mkdir()
        downloads.mkdir()
        (docs / "todo.txt").write_text("buy tea", encoding="utf-8")
        (docs / "notes_work.txt").write_text("sprint notes", encoding="utf-8")
        (docs / "notes_home.txt").write_text("grocery notes", encoding="utf-8")

        music_root = sb / "Music"
        (music_root / "chill").mkdir(parents=True)
        (music_root / "chill" / "LoFi_Beat.mp3").write_bytes(b"ID3TEST")

        cfg = config.load()
        cfg.setdefault("security", {})["offline_mode"] = True
        cfg.setdefault("llm", {})["enabled"] = False
        cfg.setdefault("music", {})["library_root"] = str(music_root)

        audit = AuditLogger(sb / "aide.db")
        guard = PathGuard([docs, downloads], audit=audit)
        app_index = AppIndex(cfg, audit)
        actions = SystemActions(app_index, guard, audit)
        sched = SchedulerService(sb / "aide.db")
        cal = CalendarStore(sb / "aide.db")
        music = MusicLibrary(cfg, audit)

        opened_folders: list[str] = []
        launched_apps: list[str] = []
        nav_views: list[str] = []
        music_cmds: list[tuple[str, list, str]] = []

        # Avoid actually spawning explorer.exe or calc.exe during automated tests
        monkeypatch.setattr(actions, "open_folder", lambda q: (opened_folders.append(str(q)), f"Opening the {pathlib.Path(q).name} folder.")[1])
        monkeypatch.setattr(app_index, "launch", lambda q: (launched_apps.append(q), (True, f"Opening {q}.", None))[1])

        brain = Brain(
            cfg=cfg,
            actions=actions,
            audit=audit,
            scheduler=sched,
            calendar=cal,
            music=music,
            on_ui_navigate=lambda v: nav_views.append(v),
            on_music_command=lambda c, t, m: music_cmds.append((c, t, m)),
        )
        try:
            yield brain, opened_folders, launched_apps, nav_views, music_cmds
        finally:
            sched.stop()
            cal.close()
            audit.close()


def test_nlu_parser_extracts_order_independent_slots() -> None:
    p1 = parse_utterance("Please can you open the download folders for me?")
    assert "open" in p1.actions
    assert "folder" in p1.domains
    assert p1.target_text == "download"

    p2 = parse_utterance("downloads folder launch")
    assert "open" in p2.actions
    assert "folder" in p2.domains
    assert p2.target_text == "downloads"

    p3 = parse_utterance("fire up the calculator app right now")
    assert "open" in p3.actions
    assert p3.target_text == "calculator"


@pytest.mark.parametrize(
    "phrase,expected_substr",
    [
        ("open download folders", "downloads"),
        ("please launch the downloads folder", "downloads"),
        ("downloads directory open", "downloads"),
        ("show me files in documents", "todo.txt"),
        ("documents files list please", "todo.txt"),
        ("read the todo file please", "buy tea"),
        ("what's the time right now?", "It's "),
        ("tell me today's date please", "It's "),
        ("how much ram and cpu is used", "CPU is at"),
        ("play some chill songs please", "chill"),
        ("chill vibes play", "chill"),
        ("pause music", "Paused"),
        ("open voice diagnostics", "Voice Diagnostics"),
    ],
)
def test_tier1_natural_phrases(nlu_brain, phrase: str, expected_substr: str) -> None:
    brain, _, _, _, _ = nlu_brain
    reply = brain.handle(phrase)
    assert expected_substr.lower() in reply.lower(), f"Failed on {phrase!r} -> {reply!r}"


def test_tier1_fuzzy_typos_and_synonyms(nlu_brain) -> None:
    brain, _, launched_apps, _, _ = nlu_brain
    r1 = brain.handle("fire up calculater")
    assert "opening" in r1.lower()
    assert any("calc" in a.lower() for a in launched_apps)

    r2 = brain.handle("boot notepad")
    assert "opening" in r2.lower()

    # If both Notepad and Notepad++ are installed, 'note pad' triggers clarification cleanly
    r3 = brain.handle("boot note pad")
    if "which app did you mean" in r3.lower():
        r3_follow = brain.handle("1")
        assert "opening" in r3_follow.lower()
    else:
        assert "opening" in r3.lower()


def test_clarifying_questions_flow(nlu_brain) -> None:
    brain, _, _, _, _ = nlu_brain

    # Missing timer duration -> asks short clarifying question, then completes on follow-up
    q1 = brain.handle("set a timer")
    assert "how long" in q1.lower()
    r1 = brain.handle("5 minutes")
    assert "300 seconds" in r1.lower()

    # Missing alarm time -> asks short clarifying question, then completes on follow-up
    q2 = brain.handle("set an alarm")
    assert "what time" in q2.lower()
    r2 = brain.handle("7:30 am")
    assert "07:30" in r2

    # Ambiguous file query ("notes" matches notes_home.txt and notes_work.txt closely)
    q3 = brain.handle("read file notes")
    assert "which file" in q3.lower() or "1)" in q3
    r3 = brain.handle("1")
    assert "[Read-only file data:" in r3


@pytest.mark.parametrize(
    "phrase,expected_actions,expected_target",
    [
        ("opens spotify", ["open"], ""),
        ("launching calculator jarvis", ["open"], "calculator"),
        ("starts up notepad", ["open"], "notepad"),
        ("pop open calculator", ["open"], "calculator"),
        ("closes spotify", ["close"], ""),
        ("terminating notepad", ["close"], "notepad"),
        ("shuts down chrome", ["close"], "chrome"),
        ("plays chill tunes", ["play"], "chill"),
        ("pauses music", ["pause"], ""),
        ("stops the music", ["stop"], ""),
        ("resumes music", ["resume"], ""),
        ("skips track", ["next"], ""),
        ("sets a 5 minute timer", ["set"], "5 minute"),
        ("cancels all timers", ["cancel"], "all"),
        ("lists files in documents", ["list"], "documents"),
        ("reads the todo file", ["read"], "todo"),
        ("shows downloads folder", ["show"], "downloads"),
    ],
)
def test_nlu_inflected_verbs_and_expanded_vocab(
    phrase: str,
    expected_actions: list[str],
    expected_target: str,
) -> None:
    p = parse_utterance(phrase)
    for act in expected_actions:
        assert act in p.actions, f"{phrase!r} parsed actions={p.actions}"
    if "spotify" in phrase:
        assert "spotify" in p.domains
    assert p.target_text == expected_target


def test_brain_handles_inflected_open_and_music(nlu_brain) -> None:
    brain, _, launched_apps, _, music_cmds = nlu_brain
    r_open = brain.handle("Jarvis opens Calculator.")
    assert "opening" in r_open.lower()
    assert any("calc" in a.lower() for a in launched_apps)

    r_play = brain.handle("plays chill tunes")
    assert "chill" in r_play.lower()

    r_pause = brain.handle("pauses the music")
    assert "paused" in r_pause.lower()

    r_up = brain.handle("crank up the volume")
    assert "volume" in r_up.lower()
    assert any(cmd[0] == "volume_up" for cmd in music_cmds)
