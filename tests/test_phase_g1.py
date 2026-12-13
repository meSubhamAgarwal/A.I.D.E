"""Phase G Step 1 tests: ToolRegistry, ContextMemory, Safe Math Skill, and Close Apps."""

from __future__ import annotations

import os
import pathlib
import tempfile
from types import SimpleNamespace

import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.path_safety import PathGuard
from aide.services.app_control import PROTECTED_PROCESS_NAMES, AppController
from aide.services.app_index import AppIndex, IndexedApp
from aide.services.calendar_store import CalendarStore
from aide.services.context_memory import ContextMemory
from aide.services.math_skill import SafeMathError, safe_eval_expression, try_evaluate_math
from aide.services.music_library import MusicLibrary
from aide.services.scheduler import SchedulerService
from aide.services.system_actions import SystemActions
from aide.services.tool_registry import ToolRegistry, ToolSpec


@pytest.fixture()
def g1_env(monkeypatch: pytest.MonkeyPatch):
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_g1_") as td:
        sb = pathlib.Path(td)
        docs = sb / "Documents"
        downloads = sb / "Downloads"
        docs.mkdir()
        downloads.mkdir()

        cfg = config.load()
        cfg.setdefault("security", {})["offline_mode"] = True
        cfg.setdefault("llm", {})["enabled"] = False

        audit = AuditLogger(sb / "aide.db")
        guard = PathGuard([docs, downloads], audit=audit)
        app_index = AppIndex(cfg, audit)
        actions = SystemActions(app_index, guard, audit)
        sched = SchedulerService(sb / "aide.db")
        cal = CalendarStore(sb / "aide.db")
        music = MusicLibrary(cfg, audit)
        app_ctrl = AppController(app_index, audit)

        launched: list[str] = []
        math_cards: list[dict] = []
        confirm_prompts: list[tuple[str, str, str, dict]] = []

        monkeypatch.setattr(
            app_index,
            "launch",
            lambda q: (launched.append(q), (True, f"Opening {q}.", None))[1],
        )

        brain = Brain(
            cfg=cfg,
            actions=actions,
            audit=audit,
            scheduler=sched,
            calendar=cal,
            music=music,
            app_controller=app_ctrl,
            on_math_result=lambda d: math_cards.append(d),
            on_confirm_action=lambda k, t, m, d: confirm_prompts.append((k, t, m, d)),
        )
        try:
            yield {
                "brain": brain,
                "audit": audit,
                "app_index": app_index,
                "app_ctrl": app_ctrl,
                "launched": launched,
                "math_cards": math_cards,
                "confirm_prompts": confirm_prompts,
            }
        finally:
            sched.stop()
            cal.close()
            audit.close()


# --- Safe Math Skill ---

def test_math_skill_expressions_and_indian_units() -> None:
    r1 = try_evaluate_math("what's 15 percent of 2400")
    assert r1 is not None and r1.value == pytest.approx(360.0)

    r2 = try_evaluate_math("12 times 8 plus 5")
    assert r2 is not None and r2.value == pytest.approx(101.0)

    r3 = try_evaluate_math("square root of 144")
    assert r3 is not None and r3.value == pytest.approx(12.0)

    r4 = try_evaluate_math("2 to the power 10")
    assert r4 is not None and r4.value == pytest.approx(1024.0)

    r5 = try_evaluate_math("split 1250 between 4 people")
    assert r5 is not None and r5.value == pytest.approx(312.5)

    r6 = try_evaluate_math("convert 5 kilometres to miles")
    assert r6 is not None and r6.value == pytest.approx(3.106855, rel=1e-4)

    r7 = try_evaluate_math("what is 2 lakh plus 50 thousand rupees")
    assert r7 is not None and r7.value == pytest.approx(250000.0)
    assert r7.is_currency is True
    assert "2,50,000" in r7.formatted

    r8 = try_evaluate_math("1 crore divided by 2")
    assert r8 is not None and r8.value == pytest.approx(5000000.0)


def test_math_skill_discount_log_trig_and_verb_presets() -> None:
    assert try_evaluate_math("20% off 1500").value == pytest.approx(1200.0)
    assert try_evaluate_math("1500 minus 20%").value == pytest.approx(1200.0)
    assert try_evaluate_math("18% gst on 1000").value == pytest.approx(1180.0)
    assert try_evaluate_math("log of 100").value == pytest.approx(2.0)
    assert try_evaluate_math("log base 2 of 32").value == pytest.approx(5.0)
    assert try_evaluate_math("ln of 1").value == pytest.approx(0.0)
    assert try_evaluate_math("5 factorial").value == pytest.approx(120.0)
    assert try_evaluate_math("cube root of 27").value == pytest.approx(3.0)
    assert try_evaluate_math("sin 30 degrees").value == pytest.approx(0.5, rel=1e-4)
    assert try_evaluate_math("subtract 200 from 1000").value == pytest.approx(800.0)
    assert try_evaluate_math("add 50, 30 and 20").value == pytest.approx(100.0)
    assert try_evaluate_math("half of 500").value == pytest.approx(250.0)
    assert try_evaluate_math("average of 10, 20 and 30").value == pytest.approx(20.0)
    assert try_evaluate_math("convert 2 hours to minutes").value == pytest.approx(120.0)
    assert try_evaluate_math("convert 60 kmh to mph").value == pytest.approx(37.282, rel=1e-3)
    assert try_evaluate_math("show audit log") is None


def test_math_skill_rejects_unsafe_code() -> None:
    with pytest.raises(SafeMathError):
        safe_eval_expression("__import__('os').system('calc')")
    with pytest.raises(SafeMathError):
        safe_eval_expression("(lambda x: x)(5)")
    with pytest.raises(SafeMathError):
        safe_eval_expression("2 ** 1050")


def test_open_calculator_remains_app_launch(g1_env: dict) -> None:
    brain: Brain = g1_env["brain"]
    reply = brain.handle("open calculator")
    assert "Opening" in reply
    assert len(g1_env["launched"]) == 1 and "calculator" in g1_env["launched"][0].lower()
    assert g1_env["math_cards"] == []


# --- ToolRegistry & ContextMemory ---

def test_tool_registry_allowlist_and_confirm_gate(g1_env: dict) -> None:
    audit: AuditLogger = g1_env["audit"]
    reg = ToolRegistry(audit)
    reg.register(ToolSpec(
        name="safe_ping",
        description="Ping test",
        args_schema={"msg": "string"},
        risk_level="safe",
        handler=lambda a: f"pong:{a.get('msg', '')}",
    ))
    reg.register(ToolSpec(
        name="risky_wipe",
        description="Risky test",
        args_schema={},
        risk_level="confirm",
        handler=lambda _a: "wiped",
    ))

    unknown = reg.execute("exec_shell", {"cmd": "whoami"})
    assert unknown.ok is False and "not an allowlisted tool" in unknown.output.lower()

    denied = reg.execute("risky_wipe", {}, confirmed=False)
    assert denied.ok is False and denied.needs_confirm is True

    ok = reg.execute("risky_wipe", {}, confirmed=True)
    assert ok.ok is True and ok.output == "wiped"
    assert len(reg.describe_for_llm()) == 2


def test_context_memory_followups_and_bounds(g1_env: dict) -> None:
    brain: Brain = g1_env["brain"]
    mem = ContextMemory(max_turns=3)
    for i in range(5):
        mem.add_turn(f"u{i}", f"a{i}")
    assert len(mem.recent_turns()) == 3

    reply1 = brain.handle("what is 100 plus 50")
    assert "150" in reply1
    assert len(g1_env["math_cards"]) == 1

    reply2 = brain.handle("and times 3")
    assert "450" in reply2
    assert len(g1_env["math_cards"]) == 2


# --- Close Apps ---

def test_app_controller_never_touches_protected_or_self(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    app_ctrl: AppController = g1_env["app_ctrl"]
    terminated: list[int] = []

    class FakeProc:
        def __init__(self, pid: int, name: str):
            self.info = {"pid": pid, "name": name}
            self._name = name

        def name(self) -> str:
            return self._name

        def terminate(self) -> None:
            terminated.append(self.info["pid"])

    own_pid = os.getpid()
    monkeypatch.setattr("psutil.process_iter", lambda _attrs: [
        FakeProc(own_pid, "python.exe"),
        FakeProc(4, "System"),
        FakeProc(500, "explorer.exe"),
    ])
    monkeypatch.setattr("psutil.Process", lambda pid: FakeProc(pid, "explorer.exe" if pid == 500 else "python.exe"))

    assert "explorer.exe" in PROTECTED_PROCESS_NAMES
    res = app_ctrl.force_close("Explorer", [own_pid, 500])
    assert terminated == []
    assert "already closed" in res

    matches = app_ctrl.find_running_indexed()
    for m in matches:
        assert own_pid not in m["pids"]
        assert 500 not in m["pids"]


def test_close_app_graceful_then_confirm_force_kill(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_ctrl: AppController = g1_env["app_ctrl"]
    fake_notepad = IndexedApp(
        app_id="app-notepad",
        name="Notepad",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\notepad.exe",
        target_path=r"C:\Windows\System32\notepad.exe",
        aliases=["notepad"],
    )

    state = {"running": True, "forced": False}
    monkeypatch.setattr(
        app_ctrl,
        "find_running_indexed",
        lambda query=None: [{"app": fake_notepad, "pids": [4242], "exes": ["notepad.exe"]}] if state["running"] else [],
    )
    monkeypatch.setattr(
        app_ctrl,
        "close_graceful",
        lambda name, pids: {"closed": False, "still_running": list(pids), "message": f"{name} is still open (it may have unsaved changes). Confirm if you want me to force close it."},
    )
    monkeypatch.setattr(
        app_ctrl,
        "force_close",
        lambda name, pids: (state.__setitem__("forced", True), state.__setitem__("running", False), f"Force closed {name}.")[2],
    )

    r1 = brain.handle("shut down notepad")
    assert "still open" in r1.lower()
    assert g1_env["confirm_prompts"] == []  # oral confirmation only, no popup confirm buttons
    assert brain.expects_followup is True

    r2 = brain.handle("Hey Jarvis, yes force close")
    assert brain.expects_followup is False
    assert state["forced"] is True
    assert "Force closed Notepad" in r2


def test_close_all_and_open_then_close_it(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_ctrl: AppController = g1_env["app_ctrl"]
    calc = IndexedApp(
        app_id="app-calc",
        name="Calculator",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\calc.exe",
        target_path=r"C:\Windows\System32\calc.exe",
        aliases=["calc", "calculator"],
    )
    paint = IndexedApp(
        app_id="app-paint",
        name="Paint",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\mspaint.exe",
        target_path=r"C:\Windows\System32\mspaint.exe",
        aliases=["paint", "mspaint"],
    )

    closed_names: list[str] = []
    monkeypatch.setattr(
        app_ctrl,
        "find_running_indexed",
        lambda query=None: (
            [{"app": calc, "pids": [111], "exes": ["calculatorapp.exe"]}]
            if (query and "calc" in query.lower())
            else [
                {"app": calc, "pids": [111], "exes": ["calculatorapp.exe"]},
                {"app": paint, "pids": [222], "exes": ["mspaint.exe"]},
            ]
        ),
    )
    monkeypatch.setattr(
        app_ctrl,
        "close_graceful",
        lambda name, pids: (closed_names.append(name), {"closed": True, "still_running": [], "message": f"Closed {name}."})[1],
    )
    monkeypatch.setattr(
        app_ctrl,
        "close_all_graceful",
        lambda items: {
            "closed_names": [it["app"].name for it in items],
            "still_open_names": [],
            "still_force_items": [],
        },
    )

    # Pronoun memory: "open calculator" -> "close it"
    brain.handle("open calculator")
    r_close = brain.handle("close it")
    assert "Closed Calculator" in r_close

    # "close all apps" executes immediately with NO confirmation prompt
    r_all = brain.handle("close all apps")
    assert g1_env["confirm_prompts"] == []
    assert brain.expects_followup is False
    assert "Closed Calculator, Paint" in r_all


def test_close_app_disambiguation_when_multiple_match(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_ctrl: AppController = g1_env["app_ctrl"]
    chrome = IndexedApp(
        app_id="app-chrome",
        name="Google Chrome",
        launch_kind="exe",
        launch_path=r"C:\Program Files\Google\Chrome\chrome.exe",
        target_path=r"C:\Program Files\Google\Chrome\chrome.exe",
        aliases=["chrome", "google chrome"],
    )
    docs = IndexedApp(
        app_id="app-docs",
        name="Google Docs",
        launch_kind="exe",
        launch_path=r"C:\Program Files\Google\Docs\docs.exe",
        target_path=r"C:\Program Files\Google\Docs\docs.exe",
        aliases=["docs", "google docs"],
    )

    running_items = [
        {"app": chrome, "pids": [1001], "exes": ["chrome.exe"]},
        {"app": docs, "pids": [1002], "exes": ["docs.exe"]},
    ]
    monkeypatch.setattr(
        app_ctrl,
        "find_running_indexed",
        lambda query=None: [
            item for item in running_items if not query or query.lower() in item["app"].name.lower()
        ],
    )
    monkeypatch.setattr(
        app_ctrl,
        "close_graceful",
        lambda name, pids: {"closed": True, "still_running": [], "message": f"Closed {name}."},
    )

    r1 = brain.handle("close google")
    assert "Which running app should I close" in r1
    r2 = brain.handle("Google Chrome")
    assert "Closed Google Chrome" in r2


def test_task_chaining_multiple_apps(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]
    monkeypatch.setattr(app_ctrl, "find_running_indexed", lambda query=None: [])
    whatsapp = IndexedApp(
        app_id="app-wa",
        name="WhatsApp",
        launch_kind="exe",
        launch_path=r"C:\Program Files\WhatsApp\WhatsApp.exe",
        target_path=r"C:\Program Files\WhatsApp\WhatsApp.exe",
        aliases=["whatsapp"],
    )
    calc = IndexedApp(
        app_id="app-calc",
        name="Calculator",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\calc.exe",
        target_path=r"C:\Windows\System32\calc.exe",
        aliases=["calculator", "calc"],
    )
    app_index._apps = [whatsapp, calc]  # noqa: SLF001

    reply = brain.handle("open whatsapp and calculator")
    assert g1_env["launched"] == ["WhatsApp", "Calculator"]
    assert "WhatsApp" in reply and "Calculator" in reply

    g1_env["launched"].clear()
    reply2 = brain.handle("open calculator then open whatsapp")
    assert g1_env["launched"] == ["Calculator", "WhatsApp"]
    assert "Calculator" in reply2 and "WhatsApp" in reply2


def test_close_all_excludes_aide_entry_by_name(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    app_ctrl: AppController = g1_env["app_ctrl"]
    app_index: AppIndex = g1_env["app_index"]
    aide_fake = IndexedApp(
        app_id="app-aide",
        name="AIDE",
        launch_kind="exe",
        launch_path=r"C:\Apps\AIDE\aide.exe",
        target_path=r"C:\Apps\AIDE\aide.exe",
        aliases=["aide"],
    )
    notepad = IndexedApp(
        app_id="app-np",
        name="Notepad",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\notepad.exe",
        target_path=r"C:\Windows\System32\notepad.exe",
        aliases=["notepad"],
    )
    app_index._apps = [aide_fake, notepad]  # noqa: SLF001

    class FakeProc:
        def __init__(self, pid: int, name: str):
            self.info = {"pid": pid, "name": name}

    monkeypatch.setattr("psutil.process_iter", lambda _attrs: [
        FakeProc(9001, "aide.exe"),
        FakeProc(9002, "notepad.exe"),
    ])
    monkeypatch.setattr(
        app_ctrl,
        "_list_visible_windows",
        lambda _protected: [{"hwnd": 55501, "pid": 9002, "pname": "notepad.exe", "title": "Untitled - Notepad"}],
    )
    matches = app_ctrl.find_running_indexed()
    names = [m["app"].name for m in matches]
    assert "Notepad" in names
    assert "AIDE" not in names


def test_store_uwp_indexing_launch_and_window_closing(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    store = IndexedApp(
        app_id="uwp_microsoft_store",
        name="Microsoft Store",
        launch_kind="uwp",
        launch_path="Microsoft.WindowsStore_8wekyb3d8bbwe!App",
        target_path="Microsoft.WindowsStore_8wekyb3d8bbwe!App",
        aliases=["microsoft store", "store"],
    )
    quick_share = IndexedApp(
        app_id="uwp_quick_share",
        name="Quick Share",
        launch_kind="uwp",
        launch_path="NearbyShare_21hpf16v5xp10!NearbyShare",
        target_path="NearbyShare_21hpf16v5xp10!NearbyShare",
        aliases=["quick share", "nearbyshare"],
    )
    everything = IndexedApp(
        app_id="lnk_everything",
        name="Everything",
        launch_kind="lnk",
        launch_path=r"C:\ProgramData\Everything.lnk",
        target_path=r"C:\Program Files\Everything\Everything.exe",
        aliases=["everything"],
    )
    app_index._apps = [everything, store, quick_share]  # noqa: SLF001

    class FakeProc:
        def __init__(self, pid: int, name: str):
            self.info = {"pid": pid, "name": name}

    # Everything.exe runs silently in tray (no visible window); Store uses ApplicationFrameHost; Quick Share uses nearby_share.exe
    monkeypatch.setattr("psutil.process_iter", lambda _attrs: [
        FakeProc(3001, "Everything.exe"),
        FakeProc(3002, "ApplicationFrameHost.exe"),
        FakeProc(3003, "nearby_share.exe"),
    ])
    monkeypatch.setattr(
        app_ctrl,
        "_list_visible_windows",
        lambda _protected: [
            {"hwnd": 7001, "pid": 3002, "pname": "applicationframehost.exe", "title": "Microsoft Store"},
            {"hwnd": 7002, "pid": 3003, "pname": "nearby_share.exe", "title": "Quick Share"},
        ],
    )

    # "close all apps" (query=None) picks visible Store + Quick Share, NOT silent tray Everything
    all_matches = app_ctrl.find_running_indexed(None)
    all_names = [m["app"].name for m in all_matches]
    assert "Microsoft Store" in all_names
    assert "Quick Share" in all_names
    assert "Everything" not in all_names

    # Explicit query matches Store by UWP hwnd cleanly
    st = app_ctrl.find_running_indexed("microsoft store")
    assert len(st) == 1 and 7001 in st[0]["hwnds"]

    # Real UWP launch via AppIndex uses explorer.exe shell:AppsFolder without shell=True
    popen_calls: list[tuple[list[str], bool]] = []
    monkeypatch.undo()
    monkeypatch.setattr(
        "subprocess.Popen",
        lambda cmd, **kw: popen_calls.append((cmd, kw.get("shell", False))),
    )
    ok, msg, _ = AppIndex.launch(app_index, "whatsapp")  # missing before add -> blocked
    assert ok is False
    app_index._apps.append(IndexedApp(  # noqa: SLF001
        app_id="uwp_whatsapp",
        name="WhatsApp",
        launch_kind="uwp",
        launch_path="5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
        target_path="5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
        aliases=["whatsapp"],
    ))
    ok2, msg2, _ = AppIndex.launch(app_index, "whatsapp")
    assert ok2 is True and "Opening WhatsApp" in msg2
    assert popen_calls[-1] == (["explorer.exe", r"shell:AppsFolder\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"], False)


def test_voice_engine_auto_listens_after_followup_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import time
    from aide.services.voice_engine import VoiceEngine

    cfg = config.load()
    cfg.setdefault("voice", {})["tts_enabled"] = True
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    monkeypatch.setattr(
        ve._tts_engine,  # noqa: SLF001
        "speak",
        lambda text, voice_id="", rate=175, stop_check=None: {"ok": True, "engine": "mock", "sentences": 1, "first_word_ms": 5, "total_ms": 10},
    )
    ve._tts_thread = __import__("threading").Thread(target=ve._tts_loop, daemon=True)  # noqa: SLF001
    ve._tts_thread.start()
    try:
        ve.say("Are you sure you want to close all?", follow_up=True)
        deadline = time.time() + 2.0
        while time.time() < deadline and not ve._ptt_event.is_set():  # noqa: SLF001
            time.sleep(0.05)
        assert ve._ptt_event.is_set() is True  # noqa: SLF001
        assert ve._followup_listen_event.is_set() is True  # noqa: SLF001
    finally:
        ve.stop()
        ve._tts_thread.join(timeout=2.0)


def test_office_word_msi_stub_matching_and_antigravity_excluded(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    word = IndexedApp(
        app_id="lnk_word_2016",
        name="Word 2016",
        launch_kind="lnk",
        launch_path=r"C:\ProgramData\Word 2016.lnk",
        target_path=r"C:\WINDOWS\Installer\{90160000}\wordicon.exe",
        aliases=["word 2016"],
    )
    antigravity = IndexedApp(
        app_id="uwp_antigravity_ide",
        name="Antigravity IDE",
        launch_kind="uwp",
        launch_path="Google.AntigravityIDE",
        target_path="Google.AntigravityIDE",
        aliases=["antigravity ide"],
    )
    app_index._apps = [word, antigravity]  # noqa: SLF001

    class FakeProc:
        def __init__(self, pid: int, name: str):
            self.info = {"pid": pid, "name": name}

    monkeypatch.setattr("psutil.process_iter", lambda _attrs: [
        FakeProc(8001, "WINWORD.EXE"),
        FakeProc(8002, "Antigravity IDE.exe"),
    ])
    monkeypatch.setattr(
        app_ctrl,
        "_list_visible_windows",
        lambda _protected: [
            {"hwnd": 9101, "pid": 8001, "pname": "winword.exe", "title": "Document1 - Word"},
            {"hwnd": 9102, "pid": 8002, "pname": "antigravity ide.exe", "title": "AIDE - Antigravity"},
        ],
    )

    # "close all apps" includes Word 2016 (even via MSI wordicon.exe stub!) and excludes Antigravity IDE
    all_matches = app_ctrl.find_running_indexed(None)
    all_names = [m["app"].name for m in all_matches]
    assert "Word 2016" in all_names
    assert "Antigravity IDE" not in all_names

    # Explicit "close word 2016" finds WINWORD.EXE & hwnd cleanly
    w_match = app_ctrl.find_running_indexed("word 2016")
    assert len(w_match) == 1 and 8001 in w_match[0]["pids"] and 9101 in w_match[0]["hwnds"]

    # Explicit "close antigravity" still works if asked directly
    ag_match = app_ctrl.find_running_indexed("antigravity")
    assert len(ag_match) == 1

    # Whisper comma after verb ("Close, Word 2016.") must NOT split into empty-target menu
    brain: Brain = g1_env["brain"]
    monkeypatch.setattr(
        app_ctrl,
        "close_graceful",
        lambda name, pids, hwnds=None: {"closed": True, "still_running": [], "message": f"Closed {name}."},
    )
    r_comma = brain.handle("Close, Word 2016.")
    assert "Closed Word 2016" in r_comma


def test_open_spotify_app_allowed_leading_and_short_reply_and_fg_word_in_close_all(
    g1_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    spotify = IndexedApp(
        app_id="lnk_spotify",
        name="Spotify",
        launch_kind="lnk",
        launch_path=r"C:\Users\testuser\AppData\Roaming\Spotify\Spotify.exe",
        target_path=r"C:\Users\testuser\AppData\Roaming\Spotify\Spotify.exe",
        aliases=["spotify"],
    )
    word = IndexedApp(
        app_id="lnk_word_2016",
        name="Word 2016",
        launch_kind="lnk",
        launch_path=r"C:\ProgramData\Word 2016.lnk",
        target_path=r"C:\WINDOWS\Installer\{90160000}\wordicon.exe",
        aliases=["word 2016"],
    )
    app_index._apps = [spotify, word]  # noqa: SLF001

    # "And Open Spotify." opens the desktop app instead of blocking
    r_sp = brain.handle("And Open Spotify.")
    assert "Opening Spotify" in r_sp
    assert "Spotify" in g1_env["launched"]

    # Spotify music streaming stays blocked
    r_play = brain.handle("play spotify happy songs")
    assert "disabled" in r_play.lower()

    # Unknown command gives crisp short reply
    assert brain.handle("blargle flargle") == "Didn't catch that."

    # "And Close All Apps." still finds WINWORD.EXE (even across desktops if hwnds=[])
    class FakeProc:
        def __init__(self, pid: int, name: str):
            self.info = {"pid": pid, "name": name}

    monkeypatch.setattr("psutil.process_iter", lambda _attrs: [FakeProc(13060, "WINWORD.EXE")])
    monkeypatch.setattr(app_ctrl, "_list_visible_windows", lambda _protected: [])
    monkeypatch.setattr(
        app_ctrl,
        "close_all_graceful",
        lambda items: {
            "closed_names": [it["app"].name for it in items],
            "still_open_names": [],
            "still_force_items": [],
        },
    )
    r_all = brain.handle("And Close All Apps.")
    assert "Closed Word 2016" in r_all


def test_open_already_open_app_short_circuits(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    calc = IndexedApp(
        app_id="app-calc",
        name="Calculator",
        launch_kind="exe",
        launch_path=r"C:\Windows\System32\calc.exe",
        target_path=r"C:\Windows\System32\calc.exe",
        aliases=["calc", "calculator"],
    )
    app_index._apps = [calc]  # noqa: SLF001
    monkeypatch.setattr(
        app_ctrl,
        "find_running_indexed",
        lambda query=None: [{"app": calc, "pids": [501], "hwnds": [901], "is_foreground": True, "exes": ["calculatorapp.exe"]}],
    )
    reply = brain.handle("open calculator")
    assert reply == "Calculator is already open."
    assert g1_env["launched"] == []


def test_selective_multi_close_and_close_all_except(g1_env: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    calc = IndexedApp("app-calc", "Calculator", "exe", r"C:\Windows\System32\calc.exe", r"C:\Windows\System32\calc.exe", ["calc", "calculator"])
    chrome = IndexedApp("app-chrome", "Google Chrome", "lnk", r"C:\Chrome.lnk", r"C:\chrome.exe", ["chrome", "google chrome"])
    word = IndexedApp("app-word", "Word 2016", "lnk", r"C:\Word.lnk", r"C:\wordicon.exe", ["word 2016"])
    spotify = IndexedApp("app-sp", "Spotify", "lnk", r"C:\Spotify.lnk", r"C:\Spotify.exe", ["spotify"])
    app_index._apps = [calc, chrome, word, spotify]  # noqa: SLF001

    all_running = [
        {"app": calc, "pids": [101], "hwnds": [201], "is_foreground": True, "exes": ["calculatorapp.exe"]},
        {"app": chrome, "pids": [102], "hwnds": [202], "is_foreground": True, "exes": ["chrome.exe"]},
        {"app": word, "pids": [103], "hwnds": [203], "is_foreground": True, "exes": ["winword.exe"]},
        {"app": spotify, "pids": [104], "hwnds": [204], "is_foreground": True, "exes": ["spotify.exe"]},
    ]
    monkeypatch.setattr(
        app_ctrl,
        "find_running_indexed",
        lambda query=None: (
            all_running
            if query is None
            else [it for it in all_running if query.lower() in it["app"].name.lower() or any(query.lower() in al for al in it["app"].aliases)]
        ),
    )
    closed_batches: list[list[str]] = []
    monkeypatch.setattr(
        app_ctrl,
        "close_all_graceful",
        lambda items: (
            closed_batches.append([it["app"].name for it in items]),
            {"closed_names": [it["app"].name for it in items], "still_open_names": [], "still_force_items": []},
        )[1],
    )

    # Selective multi-app close
    r_sel = brain.handle("close calculator and chrome")
    assert closed_batches[-1] == ["Calculator", "Google Chrome"]
    assert "Closed Calculator, Google Chrome." in r_sel

    # Close all apps except chrome and spotify (including comma & Whisper "accept" variant)
    r_exc = brain.handle("close all apps except chrome and spotify")
    assert closed_batches[-1] == ["Calculator", "Word 2016"]
    assert "Closed Calculator, Word 2016 (kept Google Chrome, Spotify)." in r_exc

    r_exc2 = brain.handle("Close all apps, accept Chrome.")
    assert closed_batches[-1] == ["Calculator", "Word 2016", "Spotify"]
    assert "(kept Google Chrome)" in r_exc2


def test_open_comma_chain_with_apps_and_spotify_and_divide_it_with_memory(
    g1_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]
    monkeypatch.setattr(app_ctrl, "find_running_indexed", lambda query=None: [])

    calc = IndexedApp("app-calc", "Calculator", "exe", r"C:\Windows\System32\calc.exe", r"C:\Windows\System32\calc.exe", ["calc", "calculator"])
    spotify = IndexedApp("app-sp", "Spotify", "lnk", r"C:\Spotify.lnk", r"C:\Spotify.exe", ["spotify"])
    chrome = IndexedApp("app-chrome", "Google Chrome", "lnk", r"C:\Chrome.lnk", r"C:\chrome.exe", ["chrome", "google chrome"])
    app_index._apps = [calc, spotify, chrome]  # noqa: SLF001

    r_open = brain.handle("Open Calculator, Apps, Spotify, Google Chrome.")
    assert g1_env["launched"] == ["Calculator", "Spotify", "Google Chrome"]
    assert "Calculator" in r_open and "Spotify" in r_open and "Google Chrome" in r_open

    # Memory across turns + "Divide it with 3."
    r_m1 = brain.handle("what is 150 plus 0")
    assert "150" in r_m1
    brain.handle("open calculator")  # interleaved non-math command should NOT wipe last_math_value
    r_m2 = brain.handle("Divide it with 3.")
    assert "50" in r_m2



def test_bridge_transcript_seq_advances_past_40_turns(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    from aide.app import AideBridge

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        for i in range(45):
            bridge._append_turn("You", f"cmd {i}")  # noqa: SLF001
        payload = bridge._live_payload()  # noqa: SLF001
        assert len(payload["transcript"]) == 40
        assert payload["transcript_seq"] >= 46
        assert payload["transcript"][-1]["text"] == "cmd 44"
    finally:
        bridge.calendar.close()
        bridge.scheduler.stop()
        bridge.audit.close()


def test_group3_aide_launched_chrome_child_process_not_protected_and_batch_close(
    g1_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: Chrome spawned under AIDE's PID must not be skipped by _aide_protected_pids when closing."""
    import types
    import psutil
    from aide.services import app_control

    brain: Brain = g1_env["brain"]
    app_index: AppIndex = g1_env["app_index"]
    app_ctrl: AppController = g1_env["app_ctrl"]

    calc = IndexedApp("app-calc", "Calculator", "exe", r"C:\Windows\System32\calc.exe", r"C:\Windows\System32\calc.exe", ["calc", "calculator"])
    chrome = IndexedApp("app-chrome", "Google Chrome", "lnk", r"C:\Chrome.lnk", r"C:\Program Files\Google\Chrome\Application\chrome.exe", ["chrome", "google chrome"])
    app_index._apps = [calc, chrome]  # noqa: SLF001

    # Simulate Chrome running as a direct child of AIDE (plus WebView2 internal child that MUST stay protected)
    fake_children = [
        types.SimpleNamespace(pid=99001, name=lambda: "chrome.exe"),
        types.SimpleNamespace(pid=99002, name=lambda: "msedgewebview2.exe"),
    ]
    proc_names = {99001: "chrome.exe", 99002: "msedgewebview2.exe", 99003: "CalculatorApp.exe"}

    def fake_process(pid=None):
        if pid is None or pid in proc_names:
            nm = proc_names.get(pid, "python.exe")
            return types.SimpleNamespace(
                name=lambda n=nm: n,
                children=lambda recursive=True: fake_children,
                parents=lambda: [],
            )
        return types.SimpleNamespace(
            name=lambda: "python.exe",
            children=lambda recursive=True: fake_children,
            parents=lambda: [],
        )

    monkeypatch.setattr(psutil, "Process", fake_process)

    prot = app_control._aide_protected_pids()  # noqa: SLF001
    assert 99002 in prot  # Internal WebView2 child remains protected
    assert 99001 not in prot  # Launched user browser chrome.exe is NOT protected!

    # Verify find_running_indexed finds BOTH Chrome (child PID 99001) and Calculator (99003) and batch close closes both
    fake_procs = [
        types.SimpleNamespace(info={"pid": 99001, "name": "chrome.exe"}),
        types.SimpleNamespace(info={"pid": 99002, "name": "msedgewebview2.exe"}),
        types.SimpleNamespace(info={"pid": 99003, "name": "CalculatorApp.exe"}),
    ]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: fake_procs)
    posted_hwnds: list[int] = []
    monkeypatch.setattr(
        app_control,
        "_enum_visible_windows_raw",
        lambda: [] if posted_hwnds else [
            {"hwnd": 111, "pid": 99001, "title": "New Tab - Google Chrome"},
            {"hwnd": 222, "pid": 99003, "title": "Calculator"},
        ],
    )
    monkeypatch.setattr(app_control, "_is_window_cloaked", lambda hwnd: False)
    monkeypatch.setattr(
        app_control,
        "_post_wm_close_hwnds",
        lambda hwnds: posted_hwnds.extend(hwnds) or len(hwnds),
    )
    # After WM_CLOSE, pretend both PIDs & windows exited cleanly
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: False if posted_hwnds else True)

    chrome_matches = app_ctrl.find_running_indexed("Google Chrome")
    assert len(chrome_matches) == 1
    assert chrome_matches[0]["app"].name == "Google Chrome"
    assert 99001 in chrome_matches[0]["pids"]

    res = brain.handle("close chrome and calculator")
    assert "Google Chrome" in res
    assert "Calculator" in res
    assert "not currently running" not in res.lower()
    assert set(posted_hwnds) == {111, 222}







