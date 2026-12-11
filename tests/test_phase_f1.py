"""Part F1 tests: Voice diagnostics, device/voice enumeration, wake-word tuning, and COM-safe TTS."""

from __future__ import annotations

import json
import pathlib
import tempfile

import pytest

from aide import config
from aide.app import AideBridge, _LocalUIServer, _acquire_instance_lock, _make_ui_handler, _notify_existing_instance
from aide.services.voice_engine import VoiceEngine


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_f1_") as td:
        yield pathlib.Path(td)


def test_voice_wake_tuning_and_diagnostics(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    log_file = safe_sandbox / "voice.log"
    engine = VoiceEngine(config.ROOT, cfg, log_path=log_file)

    # Accepts valid wake phrase with good confidence
    res_good = json.dumps({
        "text": "hey jarvis",
        "result": [{"word": "hey", "conf": 0.9}, {"word": "jarvis", "conf": 0.85}],
    })
    assert engine._check_wake_phrase(res_good, is_partial=False) is True

    # Reset cooldown and tighten sensitivity to 0.35 (strict -> min_conf ~0.73)
    engine._last_wake_ts = 0.0
    engine._wake_sensitivity = 0.35
    res_weak = json.dumps({
        "text": "okay jarvis",
        "result": [{"word": "okay", "conf": 0.45}, {"word": "jarvis", "conf": 0.40}],
    })
    assert engine._check_wake_phrase(res_weak, is_partial=False) is False

    diag = engine.diagnostics()
    assert diag["wake_count"] == 1
    assert "hey jarvis" in diag["last_wake_text"]
    assert log_file.is_file()
    assert "Rejected" in log_file.read_text(encoding="utf-8")


def test_voice_tts_worker_and_device_lists(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    engine = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")
    devices = engine.list_input_devices()
    assert len(devices) >= 1
    assert devices[0]["index"] == -1

    voices = engine.list_tts_voices()
    assert len(voices) >= 1

    # Start TTS worker only (no audio stream needed for unit test)
    import threading
    engine._stop_event.clear()
    engine._tts_thread = threading.Thread(target=engine._tts_loop, daemon=True)
    engine._tts_thread.start()
    try:
        res = engine.test_tts("Testing Jarvis Part F1.")
        assert res["ok"] is True
        assert res["error"] == ""
    finally:
        engine.stop()
        engine._tts_thread.join(timeout=3)


def test_bridge_voice_settings_validation(monkeypatch: pytest.MonkeyPatch, safe_sandbox: pathlib.Path) -> None:
    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    bridge = AideBridge()
    try:
        snap = bridge.set_setting("wake_sensitivity", 0.82)
        assert snap["settings"]["wake_sensitivity"] == 0.82

        snap = bridge.set_setting("speak_typed_replies", True)
        assert snap["settings"]["speak_typed_replies"] is True

        snap = bridge.set_setting("input_device", 1)
        assert snap["settings"]["input_device"] == 1

        # Out-of-range device index rejected (unchanged)
        snap = bridge.set_setting("input_device", 9999)
        assert snap["settings"]["input_device"] == 1

        diag_payload = bridge.get_voice_diagnostics(include_devices=True)
        assert "diag" in diag_payload
        assert "devices" in diag_payload
        assert "voices" in diag_payload
    finally:
        bridge.network_guard.uninstall()
        bridge.shutdown()


def test_single_instance_mutex_and_wakeup(monkeypatch: pytest.MonkeyPatch, safe_sandbox: pathlib.Path) -> None:
    import os
    import threading
    import win32api

    if os.name != "nt":
        return

    name = f"Local\\AIDE_Test_Mutex_{os.getpid()}"
    h1, already1 = _acquire_instance_lock(name)
    assert already1 is False
    assert h1 is not None

    try:
        h2, already2 = _acquire_instance_lock(name)
        assert already2 is True
        assert h2 is None
    finally:
        win32api.CloseHandle(h1)

    # Verify /internal/show token enforcement
    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    bridge = AideBridge()
    called: list[bool] = []
    monkeypatch.setattr(bridge, "show_main_window", lambda: called.append(True))

    token = "secret_test_token"
    server = _LocalUIServer(("127.0.0.1", 0), _make_ui_handler(config.ROOT / "aide" / "ui", bridge, token))
    port = server.server_address[1]
    bridge.network_guard.register_internal_port(port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        info_file = safe_sandbox / "instance.json"
        info_file.write_text(json.dumps({"port": port, "token": "wrong"}), encoding="utf-8")
        assert _notify_existing_instance(info_file) is False
        assert called == []

        info_file.write_text(json.dumps({"port": port, "token": token}), encoding="utf-8")
        assert _notify_existing_instance(info_file) is True
        assert called == [True]
    finally:
        server.shutdown()
        server.server_close()
        bridge.network_guard.uninstall()
        bridge.shutdown()

