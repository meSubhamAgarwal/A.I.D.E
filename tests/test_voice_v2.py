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




