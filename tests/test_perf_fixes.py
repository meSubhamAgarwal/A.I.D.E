"""Regression tests for Phase 2/Perf reliability and latency fixes."""

from __future__ import annotations

import pathlib
import re

import pytest

from aide import config
from aide.services.voice_engine import VOICE_LOG_MAX_BYTES, VoiceEngine


def test_voice_log_ms_precision_rotation_and_report(tmp_path: pathlib.Path) -> None:
    from tools.latency_report import analyze_voice_log, load_log_lines

    log_file = tmp_path / "voice.log"
    cfg = config.load()
    ve = VoiceEngine(config.ROOT, cfg, log_path=log_file)
    ve.log_event("CAPTURE", "start source=ptt")
    ve.log_event("CAPTURE", "end speech_ms=900 trailing_silence_ms=850 total_ms=1750")
    ve.log_event("STT", "model_load device=cuda model=small load_ms=1400")
    ve.log_event("STT", "transcribe_start audio_ms=1100 model=small device=cuda cold=1")
    ve.log_event("STT", "transcribe_end elapsed_ms=720 audio_ms=1100 cold=1 model=small device=cuda")
    ve.log_event("BRAIN", "handled_ms=3 reply_words=2 route=get_datetime")
    ve.log_event("TTS", "enqueue q_depth=1 words=2")
    ve.log_event("TTS", "synth_start queue_wait_ms=4 words=2 voice=piper:en_GB-alan-medium")
    ve.log_event("TTS", "first_audio engine=piper first_audio_ms=140 total_ms=1140 sent=1 words=2")

    raw_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert re.match(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}\] \[CAPTURE\]", raw_lines[0])

    # Verify size-based rotation up to 3 backups
    log_file.write_bytes(b"x" * VOICE_LOG_MAX_BYTES)
    ve.log_event("INIT", "rotated-1")
    assert pathlib.Path(f"{log_file}.1").is_file()
    log_file.write_bytes(b"y" * VOICE_LOG_MAX_BYTES)
    ve.log_event("INIT", "rotated-2")
    assert pathlib.Path(f"{log_file}.2").is_file()

    # latency_report parses sample cleanly
    sample_lines = raw_lines
    rep = analyze_voice_log(sample_lines)
    assert rep["sources"] == {"ptt": 1}
    assert rep["stages"]["capture_speech_ms"]["median"] == 900.0
    assert rep["stages"]["stt_cold_ms"]["median"] == 720.0
    assert rep["stages"]["brain_handled_ms"]["median"] == 3.0
    assert rep["tts_first_audio_by_engine"]["piper"]["median"] == 140.0
    assert len(load_log_lines(log_file)) >= 2


def test_lazy_model_loading_locks_prevent_double_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import sys
    import threading
    import time
    import types

    cfg = config.load()
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")

    counts = {"stt": 0, "vosk": 0, "piper": 0}
    cnt_lock = threading.Lock()

    class DummyWhisper:
        def __init__(self, *a, **kw):
            time.sleep(0.05)
            with cnt_lock:
                counts["stt"] += 1

    class DummyVoskModel:
        def __init__(self, *a, **kw):
            time.sleep(0.05)
            with cnt_lock:
                counts["vosk"] += 1

    class DummyPiper:
        @staticmethod
        def load(*a, **kw):
            time.sleep(0.05)
            with cnt_lock:
                counts["piper"] += 1
            return object()

    fw_mod = types.ModuleType("faster_whisper")
    fw_mod.WhisperModel = DummyWhisper  # type: ignore[attr-defined]
    ct_mod = types.ModuleType("ctranslate2")
    ct_mod.get_cuda_device_count = lambda: 0  # type: ignore[attr-defined]
    vosk_mod = types.ModuleType("vosk")
    vosk_mod.SetLogLevel = lambda _x: None  # type: ignore[attr-defined]
    vosk_mod.Model = DummyVoskModel  # type: ignore[attr-defined]
    piper_mod = types.ModuleType("piper_tts")
    piper_mod.PiperVoice = DummyPiper  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "faster_whisper", fw_mod)
    monkeypatch.setitem(sys.modules, "ctranslate2", ct_mod)
    monkeypatch.setitem(sys.modules, "vosk", vosk_mod)
    monkeypatch.setitem(sys.modules, "piper_tts", piper_mod)

    barrier = threading.Barrier(6)

    def load_all():
        barrier.wait(timeout=2.0)
        ve._ensure_stt()
        ve._ensure_vosk()
        ve._tts_engine._ensure_piper()

    threads = [threading.Thread(target=load_all) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert counts == {"stt": 1, "vosk": 1, "piper": 1}


def test_idle_unload_defaults_and_rss_logging(tmp_path: pathlib.Path) -> None:
    cfg = config.load()
    v = cfg.get("voice", {})
    assert v.get("stt_idle_unload_sec") == 1800
    assert v.get("tts_idle_unload_sec") == 900

    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    assert ve._stt_idle_unload_sec == 1800.0
    assert ve._tts_idle_unload_sec == 900.0
    ve._stt_active_device = "cuda"
    assert ve._effective_stt_idle_unload_sec() == 1800.0
    ve._stt_active_device = "cpu"
    assert ve._effective_stt_idle_unload_sec() == 300.0


def test_stt_prompt_cached_until_app_or_music_version_changes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from aide.app import AideBridge

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        calls = {"apps": 0, "music": 0}
        orig_apps = bridge.app_index.list_apps
        orig_music = bridge.music.list_library

        def spy_apps():
            calls["apps"] += 1
            return orig_apps()

        def spy_music(mood=None):
            calls["music"] += 1
            return orig_music(mood=mood)

        monkeypatch.setattr(bridge.app_index, "list_apps", spy_apps)
        monkeypatch.setattr(bridge.music, "list_library", spy_music)

        p1 = bridge._build_stt_prompt()
        p2 = bridge._build_stt_prompt()
        p3 = bridge._build_stt_prompt()
        assert p1 == p2 == p3
        assert calls == {"apps": 1, "music": 1}

        # Invalidates only when AppIndex rebuilds or MusicLibrary scans
        bridge.app_index.rebuild()
        bridge._build_stt_prompt()
        assert calls == {"apps": 2, "music": 2}

        bridge.music.scan()
        bridge._build_stt_prompt()
        assert calls == {"apps": 3, "music": 3}
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_poll_live_state_uses_cached_summaries_until_dirty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from aide.app import AideBridge

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        db_calls = {"alarms": 0, "timers": 0, "cal": 0}
        orig_la = bridge.scheduler.list_alarms
        orig_lt = bridge.scheduler.list_timers
        orig_lc = bridge.calendar.list_events

        def spy_la():
            db_calls["alarms"] += 1
            return orig_la()

        def spy_lt():
            db_calls["timers"] += 1
            return orig_lt()

        def spy_lc(*a, **kw):
            db_calls["cal"] += 1
            return orig_lc(*a, **kw)

        monkeypatch.setattr(bridge.scheduler, "list_alarms", spy_la)
        monkeypatch.setattr(bridge.scheduler, "list_timers", spy_lt)
        monkeypatch.setattr(bridge.calendar, "list_events", spy_lc)

        # First poll warms cache
        bridge.poll_live_state()
        assert db_calls == {"alarms": 1, "timers": 1, "cal": 1}

        # Repeated polls hit RAM only (0 SQLite calls)
        for _ in range(10):
            bridge.poll_live_state()
        assert db_calls == {"alarms": 1, "timers": 1, "cal": 1}

        # Mutation marks dirty -> next poll refreshes once
        bridge.scheduler.add_alarm("22:30", "Sleep")
        bridge.calendar.add_event("Standup", "2099-01-01T10:00")
        p = bridge.poll_live_state()
        assert db_calls == {"alarms": 2, "timers": 2, "cal": 2}
        assert p["next_event"]["title"] == "Standup"
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_brain_ui_and_voice_paths_serialized_by_rlock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import threading
    import time
    from aide.app import AideBridge

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()

    active = 0
    max_active = 0
    cnt_lock = threading.Lock()
    orig_inner = bridge.brain._handle_inner

    def guarded_inner(txt: str) -> str:
        nonlocal active, max_active
        with cnt_lock:
            active += 1
            if active > max_active:
                max_active = active
        try:
            time.sleep(0.04)
            return orig_inner(txt)
        finally:
            with cnt_lock:
                active -= 1

    monkeypatch.setattr(bridge.brain, "_handle_inner", guarded_inner)
    monkeypatch.setattr(bridge.voice, "say", lambda *a, **kw: None)
    monkeypatch.setattr(bridge.voice, "open_followup_window", lambda: None)

    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def ui_worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            bridge.send_command("what time is it")
            bridge.set_setting("wake_sensitivity", 0.7)
        except BaseException as exc:
            errors.append(exc)

    def voice_worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            bridge._on_voice_transcript("hello")
        except BaseException as exc:
            errors.append(exc)

    def confirm_worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            with bridge._lock:
                bridge._pending_confirm = {
                    "id": "c1",
                    "kind": "close_all_apps",
                    "target": "all",
                    "title": "Confirm",
                    "message": "Confirm",
                }
            bridge.resolve_confirmation("c1", False)
        except BaseException as exc:
            errors.append(exc)

    try:
        threads = [
            threading.Thread(target=ui_worker),
            threading.Thread(target=voice_worker),
            threading.Thread(target=ui_worker),
            threading.Thread(target=confirm_worker),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert not errors
        assert max_active == 1
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_bounded_tts_queue_and_clean_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from aide.app import AideBridge

    cfg = config.load()
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    assert ve._tts_queue.maxsize == 16

    # Enqueue 1 priority item + 15 normal items -> full (16)
    ve.say("Alert priority", priority=True)
    for i in range(15):
        ve.say(f"msg-{i}", priority=False)
    assert ve._tts_queue.qsize() == 16

    # 17th item drops oldest non-priority ("msg-0"), keeping "Alert priority"
    ve.say("msg-15", priority=False)
    items = []
    while not ve._tts_queue.empty():
        items.append(ve._tts_queue.get_nowait()[0])
    assert len(items) == 16
    assert items[0] == "Alert priority"
    assert "msg-0" not in items
    assert items[-1] == "msg-15"

    # Verify _on_scheduler_fire enqueues directly without spawning a thread & stop joins scheduler thread
    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        bridge.scheduler.start()
        said: list[tuple[str, bool]] = []
        monkeypatch.setattr(bridge.voice, "say", lambda m, **kw: said.append((m, bool(kw.get("priority")))))
        bridge._on_scheduler_fire({"kind": "timer", "label": "Tea"})
        assert said == [("Timer: Tea", True)]
        bridge.shutdown()
        assert bridge.scheduler._thread is None or not bridge.scheduler._thread.is_alive()
    finally:
        bridge.network_guard.uninstall()


def test_http_get_catches_connection_aborted_and_logs_other_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import io
    from aide.app import AideBridge, _make_ui_handler, UI_DIR

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        handler_cls = _make_ui_handler(UI_DIR, bridge, "tok")
        h = handler_cls.__new__(handler_cls)
        h.path = "/index.html"
        h.headers = {}
        h.send_response = lambda *a: None
        h.send_header = lambda *a: None
        h.end_headers = lambda: None
        sent_errs: list[int] = []
        h.send_error = lambda code, *a: sent_errs.append(code)

        def abort_write(_data):
            raise ConnectionAbortedError("client disconnected")

        h.wfile = type("W", (), {"write": staticmethod(abort_write)})()
        # Must swallow ConnectionAbortedError silently without logging error
        h.do_GET()
        assert sent_errs == []

        # Non-socket error logs to audit and sends 500
        def boom(_path):
            raise RuntimeError("unexpected boom")

        h._serve_get = boom
        h.do_GET()
        assert sent_errs == [500]
        evs = bridge.audit.recent(5, category="action")
        assert any(e["action"] == "http_get" and e["status"] == "error" for e in evs)
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_endpoint_silence_configurable_with_unchanged_defaults(tmp_path: pathlib.Path) -> None:
    cfg = config.load()
    assert cfg["voice"]["endpoint_silence_short_sec"] == 1.05
    assert cfg["voice"]["endpoint_silence_long_sec"] == 0.85

    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    assert ve._endpoint_silence_short_sec == 1.05
    assert ve._endpoint_silence_long_sec == 0.85

    cfg_custom = config.load()
    cfg_custom["voice"]["endpoint_silence_short_sec"] = 0.6
    cfg_custom["voice"]["endpoint_silence_long_sec"] = 0.45
    ve.update_config(cfg_custom)
    assert ve._endpoint_silence_short_sec == 0.6
    assert ve._endpoint_silence_long_sec == 0.45


def test_piper_pipelining_and_active_voice_ack_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from aide.services.tts_engine import CANONICAL_ACKS, TtsEngine

    cfg = config.load()
    played: list[int] = []
    monkeypatch.setattr(TtsEngine, "_play_audio", staticmethod(lambda arr, sr, evt=None: played.append(len(arr))))

    tts = TtsEngine(config.ROOT, cfg, log_fn=lambda _t, _m: None)
    try:
        added = tts.preload_acks(voice_id="piper:en_GB-alan-medium", rate=175, max_bytes=5 * 1024 * 1024)
        assert added == len(CANONICAL_ACKS)
        assert 0 < tts._ack_cache_bytes <= 5 * 1024 * 1024
        print(f"PIPER_ACK_CACHE_BYTES={tts._ack_cache_bytes}")

        # Exact match reply serves from RAM without invoking Piper.synthesize
        piper_v = tts._ensure_piper()
        orig_synth = piper_v.synthesize
        synth_calls: list[str] = []

        def spy_synth(txt, *a, **kw):
            synth_calls.append(txt)
            return orig_synth(txt, *a, **kw)

        monkeypatch.setattr(piper_v, "synthesize", spy_synth)
        res_hit = tts.speak("Done, sir.", voice_id="piper:en_GB-alan-medium")
        assert res_hit["ok"] is True and res_hit["engine"] == "piper"
        assert synth_calls == []

        # Multi-sentence Piper reply executes through pipelined producer-consumer path
        res_multi = tts.speak("Checking first item. Second item follows.", voice_id="piper:en_GB-alan-medium")
        assert res_multi["ok"] is True and res_multi["engine"] == "piper"
        assert res_multi["sentences"] == 2
        assert len(synth_calls) == 2
        assert len(played) == 3
    finally:
        tts.force_unload()


def test_non_shutdown_exceptions_are_logged(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    from aide.app import AideBridge
    from aide.services.scheduler import SchedulerService

    cfg = config.load()
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    monkeypatch.setattr(ve, "_ensure_stt", lambda: (_ for _ in ()).throw(RuntimeError("stt boom")))
    monkeypatch.setattr(ve._tts_engine, "preload_acks", lambda **_kw: (_ for _ in ()).throw(RuntimeError("tts boom")))
    ve._prewarm_models()
    log_text = (tmp_path / "voice.log").read_text(encoding="utf-8")
    assert "STT warmup failed: stt boom" in log_text
    assert "TTS ack warmup failed: tts boom" in log_text

    sched_errs: list[str] = []
    sched = SchedulerService(
        tmp_path / "sched.db",
        on_fire=lambda _a: (_ for _ in ()).throw(RuntimeError("fire callback failed")),
        log_fn=sched_errs.append,
    )
    monkeypatch.setattr("aide.services.scheduler._play_chime", lambda _log=None: None)
    try:
        sched.add_timer(1, label="t")
        sched._conn.execute("UPDATE timers SET fire_ts = 0")
        sched._conn.commit()
        sched.check_due()
        assert any("Alert callback failed" in m for m in sched_errs)
    finally:
        sched.stop()

    monkeypatch.setattr(config, "AUDIT_DB_PATH", tmp_path / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    bridge = AideBridge()
    try:
        bad_win = type("Win", (), {"show": staticmethod(lambda: (_ for _ in ()).throw(RuntimeError("show fail"))), "restore": staticmethod(lambda: None)})()
        bridge._window = bad_win
        bridge.show_main_window()
        evs = bridge.audit.recent(5, category="action")
        assert any(e["action"] == "window_show" and e["status"] == "error" for e in evs)
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_onset_ring_prevents_stale_preroll_splice_and_preserves_consonants(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import queue
    from collections import deque
    import numpy as np
    from aide.services.voice_engine import BLOCK, SR

    cfg = config.load()
    ve = VoiceEngine(config.ROOT, cfg, log_path=tmp_path / "voice.log")
    captured_audios: list[np.ndarray] = []

    class FakeSeg:
        text = "open calculator"
        avg_logprob = -0.2
        no_speech_prob = 0.05
        compression_ratio = 1.0

    class FakeStt:
        def transcribe(self, audio, **_kw):
            captured_audios.append(np.array(audio, copy=True))
            return [FakeSeg()], None

    monkeypatch.setattr(ve, "_ensure_stt", lambda: FakeStt())
    monkeypatch.setattr(ve, "_play_chime", lambda _k: None)

    def _tone(freq_hz: float, amp: float = 0.01) -> np.ndarray:
        t = np.arange(BLOCK, dtype=np.float32) / SR
        sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
        return np.clip(sig * 32768.0, -32768, 32767).astype(np.int16)

    def _band_power(arr: np.ndarray, freq_hz: float) -> float:
        spec = np.abs(np.fft.rfft(arr))
        freqs = np.fft.rfftfreq(len(arr), 1.0 / SR)
        mask = (freqs >= freq_hz - 40.0) & (freqs <= freq_hz + 40.0)
        return float(np.max(spec[mask])) if np.any(mask) else 0.0

    stale_pr: deque[np.ndarray] = deque(maxlen=32)
    for _ in range(8):
        stale_pr.append(_tone(2200.0, amp=0.05))

    # 1. Delayed command (idle_wait = 7 > 4): 4 silence + 3 quiet consonant blocks (1100 Hz) before VAD triggers on 500 Hz
    probs = iter([0.05, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.85, 0.85, 0.85] + [0.05] * 30)
    monkeypatch.setattr(ve._stream_vad, "prob", lambda _f32: next(probs, 0.05))

    q_delayed: queue.Queue[np.ndarray] = queue.Queue()
    for _ in range(4):
        q_delayed.put(_tone(300.0, amp=0.0005))
    for _ in range(3):
        q_delayed.put(_tone(1100.0, amp=0.006))
    for _ in range(3):
        q_delayed.put(_tone(500.0, amp=0.08))
    for _ in range(30):
        q_delayed.put(np.zeros(BLOCK, dtype=np.int16))

    ve._capture_and_transcribe(q_delayed, pre_roll=stale_pr, drain_initial=False, strip_wake=True)
    audio_delayed = captured_audios[-1]
    assert _band_power(audio_delayed, 2200.0) < 1.0
    assert _band_power(audio_delayed, 1100.0) > 5.0

    # 2. Follow-up / PTT (pre_roll=None): 2 quiet consonant blocks (1100 Hz) before VAD triggers
    probs2 = iter([0.12, 0.15, 0.85, 0.85] + [0.05] * 30)
    monkeypatch.setattr(ve._stream_vad, "prob", lambda _f32: next(probs2, 0.05))
    q_follow: queue.Queue[np.ndarray] = queue.Queue()
    for _ in range(2):
        q_follow.put(_tone(1100.0, amp=0.006))
    for _ in range(2):
        q_follow.put(_tone(500.0, amp=0.08))
    for _ in range(30):
        q_follow.put(np.zeros(BLOCK, dtype=np.int16))

    ve._capture_and_transcribe(q_follow, pre_roll=None, drain_initial=True, conv_window=True)
    audio_follow = captured_audios[-1]
    assert _band_power(audio_follow, 1100.0) > 5.0

    # 3. Continuous speech across wake (idle_wait <= 4): pre_roll (2200 Hz) + intermediate frames (1100 Hz) both kept
    probs3 = iter([0.10, 0.15, 0.85, 0.85] + [0.05] * 30)
    monkeypatch.setattr(ve._stream_vad, "prob", lambda _f32: next(probs3, 0.05))
    q_cont: queue.Queue[np.ndarray] = queue.Queue()
    for _ in range(2):
        q_cont.put(_tone(1100.0, amp=0.02))
    for _ in range(2):
        q_cont.put(_tone(500.0, amp=0.08))
    for _ in range(30):
        q_cont.put(np.zeros(BLOCK, dtype=np.int16))

    ve._capture_and_transcribe(q_cont, pre_roll=stale_pr, drain_initial=False, strip_wake=True)
    audio_cont = captured_audios[-1]
    assert _band_power(audio_cont, 2200.0) > 5.0
    assert _band_power(audio_cont, 1100.0) > 5.0
