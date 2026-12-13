"""AIDE-V2 voice pipeline tests: Phase 2 capture, Silero VAD, preprocessing, WASAPI, and safety gates."""

from __future__ import annotations

import pathlib
import queue
import tempfile
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from aide import config
from aide.services.tts_engine import TtsEngine
from aide.services.voice_engine import (
    BLOCK,
    SR,
    VoiceEngine,
    _preprocess_utterance,
    _resample_to_16k_int16,
)


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_v2_") as td:
        yield pathlib.Path(td)


def _synth_16k_f32(tts: TtsEngine, text: str) -> np.ndarray:
    kokoro = tts._ensure_kokoro()
    samples, sr = kokoro.create(text, voice="bm_george", speed=1.0, lang="en-gb")
    n_out = max(1, int(round(len(samples) * SR / float(sr))))
    return np.interp(
        np.linspace(0.0, float(len(samples) - 1), n_out),
        np.arange(len(samples), dtype=np.float32),
        np.asarray(samples, dtype=np.float32),
    ).astype(np.float32)


def _push_chunks(q: "queue.Queue[np.ndarray]", audio_f32: np.ndarray) -> None:
    arr = np.clip(np.round(audio_f32 * 32768.0), -32768, 32767).astype(np.int16)
    rem = len(arr) % BLOCK
    if rem:
        arr = np.pad(arr, (0, BLOCK - rem))
    for i in range(0, len(arr), BLOCK):
        q.put_nowait(arr[i : i + BLOCK])


def test_wasapi_auto_selection_and_48k_decimation(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    engine = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")

    class _FakeSD:
        default = SimpleNamespace(device=(1, 4))

        def query_hostapis(self):
            return [{"name": "MME"}, {"name": "Windows WASAPI"}]

        def query_devices(self, idx=None):
            devs = [
                {"name": "MME Headset (BthHfEnum)", "max_input_channels": 1, "hostapi": 0, "default_samplerate": 16000.0},
                {"name": "Microphone Array (Realtek)", "max_input_channels": 2, "hostapi": 0, "default_samplerate": 44100.0},
                {"name": "Headset (realme Buds)", "max_input_channels": 1, "hostapi": 1, "default_samplerate": 16000.0},
                {"name": "Microphone Array (Realtek(R) Audio)", "max_input_channels": 2, "hostapi": 1, "default_samplerate": 48000.0},
            ]
            return devs[idx] if idx is not None else devs

        def check_input_settings(self, *, device, samplerate, channels, dtype):
            if device == 3 and samplerate == 16000:
                raise ValueError("Invalid sample rate")

    kwargs, dev_name = engine._stream_kwargs(_FakeSD())
    assert kwargs["device"] == 3
    assert kwargs["samplerate"] == 48000
    assert kwargs["blocksize"] == 3072
    assert "Realtek" in dev_name

    # Verify 48 kHz -> 16 kHz decimation preserves 1 kHz tone frequency and length ratio
    t = np.arange(3072, dtype=np.float32) / 48000.0
    sig_48k = (np.sin(2.0 * np.pi * 1000.0 * t) * 12000.0).astype(np.int16)
    sig_16k = _resample_to_16k_int16(sig_48k, 48000)
    assert len(sig_16k) == 1024
    peak_hz = float(np.fft.rfftfreq(len(sig_16k), 1.0 / SR)[np.argmax(np.abs(np.fft.rfft(sig_16k)))])
    assert abs(peak_hz - 1000.0) < 25.0


def test_preprocess_hpf_removes_45hz_rumble_and_boosts_quiet_speech() -> None:
    t = np.arange(SR, dtype=np.float32) / SR
    hum = 0.08 * np.sin(2.0 * np.pi * 45.0 * t)
    voice = 0.008 * np.sin(2.0 * np.pi * 420.0 * t)  # quiet ~-42 dB sine proxy for soft speech
    out = _preprocess_utterance(hum + voice)
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), 1.0 / SR)
    p45 = float(np.max(spec[(freqs >= 35) & (freqs <= 55)]))
    p420 = float(np.max(spec[(freqs >= 400) & (freqs <= 440)]))
    assert p420 > p45 * 10.0
    assert float(np.sqrt(np.mean(out ** 2))) > 0.03


def test_capture_continuity_pause_and_quiet_speech(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    cfg.setdefault("voice", {})["stt_model"] = "base.en"
    tts = TtsEngine(config.ROOT, cfg)
    engine = VoiceEngine(
        config.ROOT,
        cfg,
        log_path=safe_sandbox / "voice.log",
        initial_prompt_fn=lambda: "Jarvis desktop commands: open Calculator, Chrome, Spotify, set volume.",
    )
    try:
        # 1. Connected speech across wake trigger (pre_roll + non-drained audio_q + wake strip)
        wake_tail = _synth_16k_f32(tts, "Hey Jarvis.")
        cmd_part = _synth_16k_f32(tts, "open Calculator.")
        pre_roll: deque[np.ndarray] = deque(maxlen=32)
        wake_i16 = np.clip(wake_tail * 32768.0, -32768, 32767).astype(np.int16)
        for i in range(0, len(wake_i16) - (len(wake_i16) % BLOCK), BLOCK):
            pre_roll.append(wake_i16[i : i + BLOCK])
        q1: queue.Queue[np.ndarray] = queue.Queue()
        _push_chunks(q1, cmd_part)
        _push_chunks(q1, np.zeros(int(1.2 * SR), dtype=np.float32))
        txt1 = engine._capture_and_transcribe(q1, pre_roll=pre_roll, drain_initial=False, strip_wake=True)
        assert "calculator" in txt1.lower()
        assert not txt1.lower().startswith("hey jarvis")

        # 2. Mid-sentence 0.85s breathing pause must NOT truncate second half of utterance
        part_a = _synth_16k_f32(tts, "Open Calculator")
        pause_850ms = np.zeros(int(0.85 * SR), dtype=np.float32)
        part_b = _synth_16k_f32(tts, "and open Chrome.")
        q2: queue.Queue[np.ndarray] = queue.Queue()
        _push_chunks(q2, np.concatenate([part_a, pause_850ms, part_b, np.zeros(int(1.2 * SR), dtype=np.float32)]))
        txt2 = engine._capture_and_transcribe(q2)
        low2 = txt2.lower()
        assert "calculator" in low2 and "chrome" in low2

        # 3. Soft speech (~-24 dBFS, RMS ~0.011) + 45 Hz hum still detected and transcribed accurately
        loud_voice = _synth_16k_f32(tts, "Set volume to fifty percent.")
        voice_rms = float(np.sqrt(np.mean(loud_voice[np.abs(loud_voice) > 0.01] ** 2)))
        quiet_voice = loud_voice * (0.011 / max(voice_rms, 1e-4))
        t = np.arange(len(quiet_voice), dtype=np.float32) / SR
        rumble = 0.025 * np.sin(2.0 * np.pi * 45.0 * t)
        q3: queue.Queue[np.ndarray] = queue.Queue()
        _push_chunks(q3, np.concatenate([quiet_voice + rumble, np.zeros(int(1.2 * SR), dtype=np.float32)]))
        txt3 = engine._capture_and_transcribe(q3)
        assert "volume" in txt3.lower()
    finally:
        tts.force_unload()
        engine._stt = None


def test_low_confidence_filter_rejects_noise_hallucinations(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    engine = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")
    bad_segs = [
        SimpleNamespace(text="delete everything in Downloads", avg_logprob=-1.45, no_speech_prob=0.72, compression_ratio=1.1),
        SimpleNamespace(text="Thanks for watching!", avg_logprob=-0.6, no_speech_prob=0.88, compression_ratio=1.2),
        SimpleNamespace(text="ha ha ha ha ha ha", avg_logprob=-0.5, no_speech_prob=0.1, compression_ratio=2.8),
    ]
    assert engine._filter_confident_segments(bad_segs) == ""
    assert engine._last_stt_rejected == 3

    good_segs = [
        SimpleNamespace(text="Open Calculator.", avg_logprob=-0.28, no_speech_prob=0.05, compression_ratio=1.1),
    ]
    assert engine._filter_confident_segments(good_segs) == "Open Calculator."
    assert engine._last_stt_rejected == 0

    # Word-boundary wake guard must NOT trigger on "hey travis" or "hey jarvison"
    import json
    assert engine._check_wake_phrase(json.dumps({"text": "hey jarvison", "result": [{"word": "hey", "conf": 0.9}, {"word": "jarvison", "conf": 0.9}]})) is False
    assert engine._check_wake_phrase(json.dumps({"text": "hey travis", "result": [{"word": "hey", "conf": 0.9}, {"word": "travis", "conf": 0.9}]})) is False
    assert engine._check_wake_phrase(json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.9}, {"word": "jarvis", "conf": 0.9}]})) is True


def test_tts_phase3_speed_cache_ort_and_pipelining(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    from aide.services.tts_engine import (
        CANONICAL_ACKS,
        rate_to_kokoro_speed,
        rate_to_piper_length_scale,
    )

    assert rate_to_kokoro_speed(175) == 1.18
    assert rate_to_piper_length_scale(175) == 0.82
    assert rate_to_kokoro_speed(200) > rate_to_kokoro_speed(150)
    assert rate_to_piper_length_scale(200) < rate_to_piper_length_scale(145)

    played: list[tuple[int, int]] = []
    monkeypatch.setattr(TtsEngine, "_play_audio", staticmethod(lambda arr, sr, evt=None: played.append((len(arr), sr))))

    tts = TtsEngine(config.ROOT, config.load())
    try:
        # 1. Verify ORT CPU EP & SessionOptions thread tuning (no DirectML)
        kokoro = tts._ensure_kokoro()
        assert "CPUExecutionProvider" in kokoro.sess.get_providers()

        # 2. Verify tts_rate actually speeds up Piper duration (rate=195 shorter than rate=145)
        played.clear()
        tts.speak("Testing calibrated speaking speed on the local voice engine.", voice_id="piper:en_GB-alan-medium", rate=145)
        dur_slow = played[-1][0]
        tts.speak("Testing calibrated speaking speed on the local voice engine.", voice_id="piper:en_GB-alan-medium", rate=195)
        dur_fast = played[-1][0]
        assert dur_fast < dur_slow

        # 3. Verify canonical ack cache (< 10 MB) and near-instant hit latency (< 50 ms)
        added = tts.preload_acks(voice_name="bm_george", rate=175)
        assert added == len(CANONICAL_ACKS)
        assert tts._ack_cache_bytes < 10 * 1024 * 1024

        res_ack = tts.speak("Done.", voice_id="kokoro:bm_george", rate=175)
        assert res_ack["ok"] is True
        assert res_ack["engine"] == "kokoro"
        assert res_ack["first_word_ms"] < 50

        # 4. Multi-sentence pipelining works and long >22-word prose auto-routes to fast Piper
        played.clear()
        res_pipe = tts.speak("First update ready. Second action verified.", voice_id="kokoro:bm_george", rate=175)
        assert res_pipe["ok"] is True
        assert res_pipe["engine"] == "kokoro"
        assert res_pipe["sentences"] == 2
        assert len(played) == 2

        long_prose = (
            "Your system diagnostics show normal CPU load across all six cores, "
            "healthy disk space on the primary drive, and offline mode fully active "
            "without any pending background updates right now."
        )
        res_long = tts.speak(long_prose, voice_id="kokoro:bm_george", rate=175)
        assert res_long["ok"] is True
        assert res_long["engine"] == "piper"
    finally:
        tts.force_unload()


def test_stt_phase4_cuda_small_and_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    import ctranslate2

    cfg = config.load()
    cfg.setdefault("voice", {})["stt_model"] = "small"
    cfg["voice"]["stt_device"] = "auto"

    tts = TtsEngine(config.ROOT, cfg)
    engine = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")
    try:
        # 1. GTX 1650 CUDA path (falls back gracefully on CUDA-less host, asserts CUDA here)
        stt = engine._ensure_stt()
        assert stt is not None
        diag = engine.diagnostics()
        if ctranslate2.get_cuda_device_count() > 0:
            assert diag["stt_device"] == "cuda"
            assert diag["stt_compute"] == "int8_float16"

        q = queue.Queue()
        audio = _synth_16k_f32(tts, "Eighteen percent GST on twelve thousand rupees.")
        _push_chunks(q, np.concatenate([audio, np.zeros(int(1.2 * SR), dtype=np.float32)]))
        txt = engine._capture_and_transcribe(q)
        assert "18" in txt or "eighteen" in txt.lower()
        assert "gst" in txt.lower()

        # 2. Automatic CPU fallback when CUDA reports 0 GPUs
        engine._stt = None
        monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
        stt_fb = engine._ensure_stt()
        assert stt_fb is not None
        diag_fb = engine.diagnostics()
        assert diag_fb["stt_device"] == "cpu"
        assert diag_fb["stt_compute"] == "int8"
    finally:
        tts.force_unload()
        engine._stt = None


def test_dispatch_resets_thinking_to_idle_on_silent_reply(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    seen: list[str] = []
    engine = VoiceEngine(
        config.ROOT,
        cfg,
        on_transcript=lambda txt: seen.append(txt),
        log_path=safe_sandbox / "voice.log",
    )
    engine._set_state("thinking")
    engine._dispatch_transcript("Pause music.")
    assert seen == ["Pause music."]
    assert engine.state == "idle"


def test_ora_wake_chimes_followup_window_and_ctrl_f1_hotkey(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    import json
    from aide.services.hotkey import GlobalHotkeyListener, MOD_CONTROL, MOD_NOREPEAT, VK_F1, parse_hotkey

    cfg = config.load()
    engine = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")

    # 1. Jarvis wake phrase recognition + prefix stripping + Brain._strip_leading_vocative
    from aide.brain import Brain
    assert engine._check_wake_phrase(json.dumps({"text": "jarvis", "result": [{"word": "jarvis", "conf": 0.9}]})) is True
    engine._last_wake_ts = 0.0
    assert engine._check_wake_phrase(json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.9}, {"word": "jarvis", "conf": 0.9}]})) is True
    engine._last_wake_ts = 0.0
    assert engine._check_wake_phrase(json.dumps({"text": "okay jarvis", "result": [{"word": "okay", "conf": 0.9}, {"word": "jarvis", "conf": 0.9}]})) is True
    engine._last_wake_ts = 0.0
    assert engine._check_wake_phrase(json.dumps({"text": "wake up jarvis", "result": [{"word": "wake", "conf": 0.9}, {"word": "up", "conf": 0.9}, {"word": "jarvis", "conf": 0.9}]})) is True
    assert engine._strip_wake_prefix("Jarvis, open Spotify.") == "open Spotify."
    assert engine._strip_wake_prefix("Hey Jarvis, set timer 2 minutes.") == "set timer 2 minutes."
    assert engine._strip_wake_prefix("Okay Jarvis, what time is it?") == "what time is it?"
    assert Brain._strip_leading_vocative("Jarvis, open Calculator.") == "open Calculator."
    assert Brain._strip_leading_vocative("Hey Jarvis, open Calculator.") == "open Calculator."
    assert Brain._strip_leading_vocative("Okay Jarvis, open Calculator.") == "open Calculator."

    # 2. Synthesized trigger & timeout-close chimes fire cleanly on inactivity
    chimes_played: list[str] = []
    monkeypatch.setattr(engine, "_play_chime", lambda kind: chimes_played.append(kind))
    monkeypatch.setattr(engine, "_followup_window_sec", 0.25)
    monkeypatch.setattr(engine, "_listen_timeout_sec", 0.25)
    q_empty: queue.Queue[np.ndarray] = queue.Queue()
    out_empty = engine._capture_and_transcribe(q_empty, play_wake_chime=True, conv_window=True)
    assert out_empty == ""
    assert engine.state == "idle"
    assert chimes_played == ["wake", "timeout"]  # distinct close sound fires on timeout

    # Verify Ctrl+F1 while already listening cancels cleanly
    engine._set_state("listening")
    engine.trigger_push_to_talk()
    assert engine._cancel_listen_event.is_set() is True
    engine._set_state("idle")
    engine._cancel_listen_event.clear()

    # 3. Passive conversation window opens cleanly (both explicit & via say conv_window=True)
    engine.open_followup_window()
    assert engine._conv_window_event.is_set() is True
    assert engine._followup_listen_event.is_set() is True
    assert engine._ptt_event.is_set() is True

    # Manual Ctrl+F1 trigger clears passive conv flag so manual trigger plays wake chime
    engine.trigger_push_to_talk()
    assert engine._conv_window_event.is_set() is False
    assert engine._ptt_event.is_set() is True

    # 4. Global Ctrl+F1 Win32 hotkey parsing + start/stop registration
    mods, vk = parse_hotkey("ctrl+f1")
    assert (mods & MOD_CONTROL) and (mods & MOD_NOREPEAT) and vk == VK_F1
    hk = GlobalHotkeyListener("ctrl+f1", on_trigger=engine.trigger_push_to_talk, log_fn=engine._log)
    started = hk.start()
    try:
        assert isinstance(started, bool)
    finally:
        hk.stop()
        assert hk.active is False


def test_group2_wake_word_partial_ignored_and_music_guards(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    import json
    from aide.services.voice_engine import _SileroStreamVAD

    cfg = config.load()
    music_playing = {"active": False}
    engine = VoiceEngine(
        config.ROOT,
        cfg,
        log_path=safe_sandbox / "voice.log",
        is_music_active_fn=lambda: music_playing["active"],
    )

    # 1. Partial-only Vosk matches are ALWAYS ignored
    partial_json = json.dumps({"partial": "hey jarvis"})
    assert engine._check_wake_phrase(partial_json, is_partial=True) is False
    # Even text JSON marked is_partial=True must be rejected
    assert engine._check_wake_phrase(
        json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.99}]}),
        is_partial=True,
    ) is False

    # 2. Music playing requires higher confidence & real word scores
    music_playing["active"] = True
    engine._last_wake_ts = 0.0
    assert engine._check_wake_phrase(json.dumps({"text": "hey jarvis"})) is False  # no word scores
    assert engine._check_wake_phrase(
        json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.70}, {"word": "jarvis", "conf": 0.70}]})
    ) is False
    assert engine._check_wake_phrase(
        json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.92}, {"word": "jarvis", "conf": 0.90}]})
    ) is True

    # 3. Minimum duration (>= 450 ms) & leading wake-phrase verification when music is active
    monkeypatch.setattr(engine, "_play_chime", lambda _k: None)
    monkeypatch.setattr(
        _SileroStreamVAD,
        "prob",
        lambda _self, _chunk: 0.95 if float(np.sqrt(np.mean(_chunk ** 2))) >= 0.01 else 0.01,
    )
    stt_calls: list[int] = []
    fake_text = {"val": "How about the credit?"}

    class FakeSTT:
        def transcribe(self, audio, **kwargs):
            stt_calls.append(len(audio))
            return [SimpleNamespace(text=fake_text["val"], avg_logprob=-0.2, no_speech_prob=0.1, compression_ratio=1.1)], None

    monkeypatch.setattr(engine, "_ensure_stt", lambda: FakeSTT())

    # 3a. Too short (< 450 ms: 5 speech chunks = 320 ms) -> dropped BEFORE STT!
    def _tone(n_chunks: int) -> np.ndarray:
        n_samp = BLOCK * n_chunks
        return (np.sin(2.0 * np.pi * 300.0 * np.arange(n_samp, dtype=np.float32) / SR) * 0.2).astype(np.float32)

    q_short: queue.Queue[np.ndarray] = queue.Queue()
    _push_chunks(q_short, _tone(5))
    _push_chunks(q_short, np.zeros(BLOCK * 20, dtype=np.float32))
    assert engine._capture_and_transcribe(q_short, strip_wake=True, source="wake") == ""
    assert len(stt_calls) == 0

    # 3b. Long enough (9 speech chunks = 576 ms), but transcript doesn't start with wake phrase -> dropped!
    q_non_wake: queue.Queue[np.ndarray] = queue.Queue()
    _push_chunks(q_non_wake, _tone(9))
    _push_chunks(q_non_wake, np.zeros(BLOCK * 20, dtype=np.float32))
    assert engine._capture_and_transcribe(q_non_wake, strip_wake=True, source="wake") == ""
    assert len(stt_calls) == 1

    # 3c. Long enough AND starts with wake phrase -> passes and strips prefix!
    fake_text["val"] = "Hey Jarvis, pause music"
    q_valid: queue.Queue[np.ndarray] = queue.Queue()
    _push_chunks(q_valid, _tone(9))
    _push_chunks(q_valid, np.zeros(BLOCK * 20, dtype=np.float32))
    out = engine._capture_and_transcribe(q_valid, strip_wake=True, source="wake")
    assert out == "pause music"


def test_group2_play_music_noop_and_no_followup_window(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    import keyring as kr
    from aide.app import AideBridge

    music_dir = safe_sandbox / "Music"
    music_dir.mkdir()
    (music_dir / "Alpha Song.mp3").write_bytes(b"ID3ALPHA")
    (music_dir / "Beta Track.mp3").write_bytes(b"ID3BETA")

    kr_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", safe_sandbox / "runtime.log")

    cfg = config.load()
    cfg["music"]["library_root"] = str(music_dir)
    monkeypatch.setattr(config, "load", lambda: cfg)

    bridge = AideBridge()
    try:
        say_calls: list[dict[str, object]] = []
        opened_followup = {"n": 0}
        monkeypatch.setattr(
            bridge.voice,
            "say",
            lambda txt, **kw: say_calls.append({"txt": txt, **kw}),
        )
        monkeypatch.setattr(
            bridge.voice,
            "open_followup_window",
            lambda: opened_followup.__setitem__("n", opened_followup["n"] + 1),
        )

        # 1. play_music via voice transcript starts song AND does NOT open follow-up window
        bridge._on_voice_transcript("play Alpha Song")  # noqa: SLF001
        assert say_calls and say_calls[-1]["conv_window"] is False
        assert opened_followup["n"] == 0
        assert bridge._now_playing["playing"] is True  # noqa: SLF001

        # 2. Cloud play_music result also suppresses conv_window
        bridge._on_cloud_result(  # noqa: SLF001
            {
                "spoken": "Playing Beta Track.",
                "blocks": [],
                "speak": True,
                "tools_used": [{"name": "play_music", "ok": True}],
            }
        )
        assert say_calls[-1]["conv_window"] is False

        # 3. play_music when requested track is ALREADY playing is a strict no-op
        bridge.report_music_state("Alpha Song", "general", True)
        cmds_before = bridge._music_seq  # noqa: SLF001
        noop_reply = bridge.brain.handle("play alpha song")
        assert "already playing" in noop_reply.lower()
        assert bridge._music_seq == cmds_before  # noqa: SLF001
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()


def test_group2_force_mute_stream_blocks_all_and_ui_badge(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    import json
    import sys
    import time as _time
    from types import ModuleType
    import keyring as kr
    from aide.app import AideBridge

    kr_store: dict[tuple[str, str], str] = {}
    monkeypatch.setattr(kr, "set_password", lambda s, n, v: kr_store.__setitem__((s, n), v))
    monkeypatch.setattr(kr, "get_password", lambda s, n: kr_store.get((s, n)))
    monkeypatch.setattr(kr, "delete_password", lambda s, n: kr_store.pop((s, n), None))
    monkeypatch.setattr(config, "AUDIT_DB_PATH", safe_sandbox / "aide.db")
    monkeypatch.setattr(config, "SETTINGS_PATH", safe_sandbox / "settings.json")
    monkeypatch.setattr(config, "RUNTIME_LOG_PATH", safe_sandbox / "runtime.log")

    bridge = AideBridge()
    try:
        # 1. Verify UI HTML includes Mute button next to Live Talk + clear MUTED badge
        html_txt = (config.ROOT / "aide" / "ui" / "index.html").read_text(encoding="utf-8")
        assert 'id="mute-mic-btn"' in html_txt
        assert 'id="mute-badge-chip"' in html_txt
        assert ">MUTED<" in html_txt

        # 2. Mock sounddevice/vosk to observe real stream open/close without touching hardware
        stream_events = {"entered": 0, "exited": 0}

        class FakeStream:
            def __enter__(self):
                stream_events["entered"] += 1
                return self

            def __exit__(self, *args):
                stream_events["exited"] += 1

        fake_sd = ModuleType("sounddevice")
        monkeypatch.setattr(fake_sd, "InputStream", lambda **kw: FakeStream(), raising=False)

        class FakeRec:
            def SetWords(self, _v): pass
            def AcceptWaveform(self, _b): return False
            def Result(self): return "{}"
            def Reset(self): pass

        fake_vosk = ModuleType("vosk")
        monkeypatch.setattr(fake_vosk, "KaldiRecognizer", lambda *a, **k: FakeRec(), raising=False)
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        monkeypatch.setitem(sys.modules, "vosk", fake_vosk)
        monkeypatch.setattr(bridge.voice, "_ensure_vosk", lambda: object())
        monkeypatch.setattr(
            bridge.voice,
            "_open_input_stream",
            lambda sd, q: (FakeStream(), "Mock Mic", SR),
        )

        bridge.voice.start()
        for _ in range(40):
            if stream_events["entered"] >= 1:
                break
            _time.sleep(0.02)
        assert stream_events["entered"] >= 1

        # Enable Live Talk first, then engage Force Mute via voice command ("mute microphone")
        bridge.toggle_live_mode(True)
        assert bridge.voice.live_mode is True

        reply = bridge.brain.handle("Jarvis, mute microphone")
        assert bridge.brain.last_route == "force_mute"
        assert "muted" in reply.lower()
        for _ in range(40):
            if stream_events["exited"] >= stream_events["entered"]:
                break
            _time.sleep(0.02)

        assert stream_events["exited"] == stream_events["entered"]  # Input stream closed!
        assert bridge.voice.muted is True
        assert bridge.voice.live_mode is False
        assert bridge.voice.state == "muted"
        assert bridge.poll_live_state()["settings"]["mic_muted"] is True

        # Blocks wake, follow-up, Live Talk, and Ctrl+F1 (push_to_talk) while muted
        assert bridge.voice._check_wake_phrase(
            json.dumps({"text": "hey jarvis", "result": [{"word": "hey", "conf": 0.99}, {"word": "jarvis", "conf": 0.99}]})
        ) is False
        bridge.voice.open_followup_window()
        assert bridge.voice._ptt_event.is_set() is False
        assert bridge.toggle_live_mode(True)["ok"] is False
        assert bridge.voice.live_mode is False
        assert bridge.push_to_talk()["ok"] is False
        assert bridge.voice._ptt_event.is_set() is False

        # Unmute via toggle_force_mute(False) restores stream and unlocks controls
        res_unmute = bridge.toggle_force_mute(False)
        assert res_unmute["mic_muted"] is False
        assert bridge.voice.muted is False
        for _ in range(40):
            if stream_events["entered"] >= 2:
                break
            _time.sleep(0.02)
        assert stream_events["entered"] >= 2
    finally:
        bridge.shutdown()
        bridge.network_guard.uninstall()





