"""Part F3 tests: offline Kokoro-82M & Piper TTS, fallback chain, idle unload, and base.en STT + VAD."""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.network_guard import NetworkGuard
from aide.security.path_safety import PathGuard
from aide.services.app_index import AppIndex
from aide.services.music_library import MusicLibrary
from aide.services.system_actions import SystemActions
from aide.services.tts_engine import TtsEngine, sanitize_for_speech
from aide.services.voice_engine import VoiceEngine


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_f3_") as td:
        yield pathlib.Path(td)


def test_kokoro_and_piper_offline_fallback_and_unload(
    monkeypatch: pytest.MonkeyPatch,
    safe_sandbox: pathlib.Path,
) -> None:
    cfg = config.load()
    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = NetworkGuard(audit=audit, offline_mode=True)
    guard.install()

    played: list[tuple[int, int]] = []
    monkeypatch.setattr(TtsEngine, "_play_audio", staticmethod(lambda arr, sr, evt=None: played.append((len(arr), sr))))

    tts = TtsEngine(config.ROOT, cfg)
    try:
        voices = tts.list_voices()
        ids = {v["id"] for v in voices}
        assert "kokoro:bm_george" in ids
        assert "piper:en_GB-alan-medium" in ids

        # 1. Kokoro sentence-by-sentence offline synthesis
        res_k = tts.speak("Hello user. Systems are ready.", voice_id="kokoro:bm_george")
        assert res_k["ok"] is True
        assert res_k["engine"] == "kokoro"
        assert res_k["sentences"] == 2
        assert len(played) == 2

        # 2. Piper offline synthesis
        res_p = tts.speak("Checking fallback voice.", voice_id="piper:en_GB-alan-medium")
        assert res_p["ok"] is True
        assert res_p["engine"] == "piper"

        # 3. Fallback from Kokoro -> Piper when Kokoro errors
        monkeypatch.setattr(tts, "_speak_kokoro", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        res_fb = tts.speak("Fallback check.", voice_id="kokoro:bm_george")
        assert res_fb["ok"] is True
        assert res_fb["engine"] == "piper"

        # 4. Idle unload clears references
        tts._last_used = 0.0
        assert tts.unload_if_idle(10.0) is True
        assert tts._kokoro is None and tts._piper is None

        assert audit.summary_counts()["blocked_network"] == 0
    finally:
        tts.force_unload()
        guard.uninstall()
        audit.close()


def test_base_en_stt_with_vad_and_prompt_offline(safe_sandbox: pathlib.Path) -> None:
    """Generate real spoken audio offline via Kokoro and transcribe via faster-whisper base.en + VAD."""
    cfg = config.load()
    cfg.setdefault("voice", {})["stt_model"] = "base.en"
    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = NetworkGuard(audit=audit, offline_mode=True)
    guard.install()

    tts = TtsEngine(config.ROOT, cfg)
    engine = VoiceEngine(
        config.ROOT,
        cfg,
        log_path=safe_sandbox / "voice.log",
        initial_prompt_fn=lambda: "Jarvis commands: open Downloads folder, Calculator, Chrome.",
    )
    try:
        kokoro = tts._ensure_kokoro()
        samples, sr = kokoro.create("Open Downloads folder.", voice="bm_george", speed=1.0, lang="en-gb")
        # Resample 24 kHz -> 16 kHz linearly for Whisper
        n_out = int(len(samples) * 16000 / sr)
        audio_16k = np.interp(
            np.linspace(0, len(samples) - 1, n_out),
            np.arange(len(samples)),
            samples,
        ).astype(np.float32)

        stt = engine._ensure_stt()
        segs, _ = stt.transcribe(
            audio_16k,
            language="en",
            initial_prompt=engine._initial_prompt_fn(),
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 150},
        )
        transcript = " ".join(s.text for s in segs).strip().lower()
        assert "open" in transcript and "download" in transcript
        assert audit.summary_counts()["blocked_network"] == 0
    finally:
        tts.force_unload()
        engine._stt = None
        guard.uninstall()
        audit.close()


def test_speech_sanitization_barge_in_and_music_song_match(safe_sandbox: pathlib.Path) -> None:
    # 1. Never read Windows paths or URLs aloud
    s1 = sanitize_for_speech(r"Could not find file in C:\Users\testuser\Documents\secret.txt")
    assert "C:\\" not in s1 and "testuser" not in s1
    s2 = sanitize_for_speech("[Read-only file data: todo.txt]\nbuy tea and milk")
    assert "todo.txt" in s2 and "buy tea" not in s2
    s3 = sanitize_for_speech("Visit https://calendar.google.com/calendar/u/0 for details.")
    assert "https://" not in s3

    # 2. Music library strips leading track numbers & Brain auto-rescans new songs + handles 'play song'
    music_root = safe_sandbox / "Music"
    music_root.mkdir()
    cfg = config.load()
    cfg.setdefault("music", {})["library_root"] = str(music_root)
    audit = AuditLogger(safe_sandbox / "audit.db")
    guard = PathGuard([safe_sandbox], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, guard, audit)
    lib = MusicLibrary(cfg, audit)
    cmds: list[tuple[str, list, str]] = []
    brain = Brain(cfg, actions, audit, music=lib, on_music_command=lambda c, t, m: cmds.append((c, t, m)))

    try:
        # Copy numbered/long-credit MP3s AFTER initial scan -> auto-rescan + clean short titles!
        (music_root / "1. Preet Re - From _Dhadak 2_.mp3").write_bytes(b"ID3DATA")
        (music_root / "Tum Ho Toh Song  Saiyaara  Ahaan Panday, Aneet Padda  Vishal Mishra.mp3").write_bytes(b"ID3DATA2")
        r_song = brain.handle("play song")
        assert "2 songs" in r_song.lower()
        assert cmds[-1][0] == "play_queue"

        r_title = brain.handle("play preet re")
        assert r_title == "Playing Preet Re."

        r_long = brain.handle("play tum ho toh")
        assert r_long == "Playing Tum Ho Toh."

        # Volume voice commands
        assert "lowered" in brain.handle("Lower down the volume.").lower()
        assert cmds[-1][0] == "volume_down"
        assert "raised" in brain.handle("turn volume up").lower()
        assert cmds[-1][0] == "volume_up"
        assert "40%" in brain.handle("set volume to 40%").lower()
        assert cmds[-1][0] == "volume_set" and cmds[-1][2] == "40"
        assert "muted" in brain.handle("mute music").lower()
        assert cmds[-1][0] == "volume_set" and cmds[-1][2] == "0"

        # 3. Barge-in clears queued TTS & resets speaking state
        ve = VoiceEngine(config.ROOT, cfg, log_path=safe_sandbox / "voice.log")
        ve.say("First long sentence. Second long sentence.")
        assert ve.state == "speaking"
        ve.interrupt_speaking()
        assert ve.state == "idle"
        assert ve._tts_queue.empty()
    finally:
        audit.close()

