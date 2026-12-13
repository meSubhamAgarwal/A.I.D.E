"""Offline voice engine: diagnostics, Vosk wake word, faster-whisper STT, and COM-safe TTS worker."""

from __future__ import annotations

import datetime
import difflib
import gc
import json
import os
import pathlib
import queue
import re
import sys
import threading
import time
from collections import deque
from typing import Any, Callable

# Enforce offline-only Hugging Face / Transformers before importing faster_whisper
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from .. import config as _aide_config
from .tts_engine import TtsEngine, _process_rss_mb

VOICE_LOG_MAX_BYTES = 1_048_576
VOICE_LOG_BACKUPS = 3

def _register_cuda_dll_dirs() -> list[str]:
    """Register bundled pip nvidia CUDA/cuDNN bin dirs for CTranslate2 on Windows."""
    added: list[str] = []
    nv_root = pathlib.Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nv_root.is_dir():
        return added
    cur_path = os.environ.get("PATH", "")
    for sub in sorted(nv_root.iterdir()):
        bin_dir = sub / "bin"
        if not bin_dir.is_dir():
            continue
        b_str = str(bin_dir)
        added.append(b_str)
        if b_str not in cur_path:
            os.environ["PATH"] = b_str + os.pathsep + cur_path
            cur_path = os.environ["PATH"]
        add_dll = getattr(os, "add_dll_directory", None)
        if callable(add_dll):
            try:
                add_dll(b_str)
            except OSError:
                pass
    return added


SR = 16000
BLOCK = 1024
PRE_ROLL_BLOCKS = 32  # ~2.05 s continuous mono 16 kHz ring buffer


def _build_chime_wave(kind: str, sr: int = 24000) -> np.ndarray:
    """Generate soft raised-cosine dual-tone audio cue ('wake', 'thinking', or 'timeout')."""
    def _tone(freq: float, dur_ms: float, amp: float) -> np.ndarray:
        n = max(16, int(sr * dur_ms / 1000.0))
        t = np.arange(n, dtype=np.float32) / float(sr)
        w = amp * np.sin(2.0 * np.pi * freq * t)
        fade = max(8, min(n // 3, int(sr * 0.012)))
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        w[:fade] *= ramp
        w[-fade:] *= ramp[::-1]
        return w.astype(np.float32)

    gap = np.zeros(int(sr * 0.014), dtype=np.float32)
    if kind == "wake":
        return np.concatenate([_tone(659.25, 55.0, 0.16), gap, _tone(880.0, 80.0, 0.16)])
    if kind == "timeout":
        return np.concatenate([_tone(440.0, 65.0, 0.13), gap, _tone(311.13, 100.0, 0.13)])
    return np.concatenate([_tone(740.0, 50.0, 0.12), gap, _tone(523.25, 65.0, 0.12)])


def _resample_to_16k_int16(chunk: np.ndarray, src_sr: int) -> np.ndarray:
    """Convert raw mono int16 mic samples at src_sr down to 16 kHz int16."""
    arr = np.asarray(chunk).reshape(-1)
    if arr.size == 0 or src_sr <= 0 or src_sr == SR:
        return arr.astype(np.int16, copy=False)
    if src_sr % SR == 0:
        factor = src_sr // SR
        usable = (arr.size // factor) * factor
        if usable <= 0:
            return arr.astype(np.int16, copy=False)
        decimated = arr[:usable].astype(np.float32).reshape(-1, factor).mean(axis=1)
        return np.clip(np.round(decimated), -32768, 32767).astype(np.int16)
    n_out = max(1, int(round(arr.size * SR / float(src_sr))))
    resamp = np.interp(
        np.linspace(0.0, float(arr.size - 1), n_out),
        np.arange(arr.size, dtype=np.float32),
        arr.astype(np.float32),
    )
    return np.clip(np.round(resamp), -32768, 32767).astype(np.int16)


def _preprocess_utterance(audio: np.ndarray, target_rms: float = 0.11, max_gain: float = 8.0) -> np.ndarray:
    """Apply DC removal, 80 Hz high-pass filter, and soft AGC with peak safety."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    # Zero-phase 80 Hz FFT high-pass filter removes desk thumps, AC hum, and laptop fan rumble
    if x.size >= 64:
        freqs = np.fft.rfftfreq(x.size, d=1.0 / SR)
        spec = np.fft.rfft(x)
        spec[freqs < 80.0] = 0.0
        x = np.fft.irfft(spec, n=x.size).astype(np.float32)

    # Measure active speech RMS (above subtle floor) so quiet pauses do not deflate gain
    abs_x = np.abs(x)
    active = x[abs_x > 0.002]
    speech_rms = float(np.sqrt(np.mean(active ** 2))) if active.size >= 160 else float(np.sqrt(np.mean(x ** 2)))
    if speech_rms >= 0.0025:
        gain = min(max_gain, target_rms / max(speech_rms, 1e-5))
        if gain > 1.05 or speech_rms > 0.35:
            x = x * gain
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.92:
        x = np.tanh(x * (0.92 / peak)) / np.tanh(0.92) * 0.92
    return np.clip(x, -1.0, 1.0).astype(np.float32)


class _SileroStreamVAD:
    """Stateful streaming wrapper over faster-whisper's bundled Silero VAD ONNX model."""

    def __init__(self) -> None:
        self._vad = None
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)
        self._available = True

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._ctx.fill(0.0)

    def _ensure(self) -> bool:
        if self._vad is not None:
            return True
        if not self._available:
            return False
        try:
            from faster_whisper.vad import get_vad_model

            self._vad = get_vad_model()
            return True
        except Exception:
            self._available = False
            return False

    def prob(self, chunk_f32: np.ndarray) -> float | None:
        """Return max speech probability in [0, 1] across 512-sample frames, or None if unavailable."""
        if not self._ensure():
            return None
        x = np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return 0.0
        rem = x.size % 512
        if rem:
            x = np.pad(x, (0, 512 - rem))
        max_p = 0.0
        for i in range(0, x.size, 512):
            win = x[i : i + 512].reshape(1, 512)
            inp = np.concatenate([self._ctx, win], axis=1)
            out, self._h, self._c = self._vad.session.run(
                None,
                {"input": inp, "h": self._h, "c": self._c},
            )
            self._ctx = win[:, -64:].copy()
            p = float(np.asarray(out).reshape(-1)[0])
            if p > max_p:
                max_p = p
        return max_p


class VoiceEngine:
    """Manages offline wake-word detection, push-to-talk capture, STT, TTS, and diagnostics."""

    def __init__(
        self,
        root_dir: pathlib.Path,
        cfg: dict[str, Any],
        on_state: Callable[[str], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        log_path: pathlib.Path | None = None,
        initial_prompt_fn: Callable[[], str] | None = None,
        is_music_active_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._root = root_dir
        self._cfg = cfg
        self._on_state = on_state or (lambda _: None)
        self._on_level = on_level or (lambda _: None)
        self._on_transcript = on_transcript or (lambda _: None)
        self._log_path = log_path or (
            _aide_config.VOICE_LOG_PATH if root_dir == _aide_config.ROOT else root_dir / "data" / "voice.log"
        )
        self._log_lock = threading.Lock()
        self._initial_prompt_fn = initial_prompt_fn or (lambda: "")
        self._is_music_active_fn = is_music_active_fn
        self._muted = False

        self._state = "idle"
        self._state_lock = threading.Lock()
        self._diag_lock = threading.Lock()
        self._stt_load_lock = threading.Lock()
        self._vosk_load_lock = threading.Lock()
        self._ptt_event = threading.Event()
        self._followup_listen_event = threading.Event()
        self._conv_window_event = threading.Event()
        self._cancel_listen_event = threading.Event()
        self._reopen_stream_event = threading.Event()
        self._stop_event = threading.Event()

        v = cfg.get("voice", {})
        self._assistant_name = str(cfg.get("name") or "Jarvis").strip() or "Jarvis"
        self._wake_enabled = bool(v.get("wake_word_enabled", True))
        self._tts_enabled = bool(v.get("tts_enabled", True))
        self._speak_typed = bool(v.get("speak_typed_replies", False))
        self._input_device = int(v.get("input_device", -1))
        self._wake_sensitivity = float(v.get("wake_sensitivity", 0.68))
        self._speech_threshold = float(v.get("speech_threshold", 0.014))
        self._tts_voice = str(v.get("tts_voice", "kokoro:bm_george"))
        self._tts_rate = int(v.get("tts_rate", 175))
        self._stt_model_name = str(v.get("stt_model", "small"))
        self._stt_device_pref = str(v.get("stt_device", "auto")).strip().lower()
        self._listen_timeout_sec = max(2.0, min(15.0, float(v.get("listen_timeout_sec", 5.0))))
        self._followup_window_sec = max(2.0, min(20.0, float(v.get("follow_up_window_sec", 8.0))))
        self._endpoint_silence_short_sec = max(0.25, min(5.0, float(v.get("endpoint_silence_short_sec", 1.05))))
        self._endpoint_silence_long_sec = max(0.25, min(5.0, float(v.get("endpoint_silence_long_sec", 0.85))))
        self._live_mode = bool(v.get("live_mode_enabled", False))
        self._live_silence_sec = max(1.0, min(6.0, float(v.get("live_mode_silence_sec", 2.2))))
        self._live_max_sec = max(15.0, min(90.0, float(v.get("live_mode_max_sec", 45.0))))
        self._live_wait_sec = max(8.0, min(60.0, float(v.get("live_mode_wait_sec", 25.0))))
        self._stt_idle_unload_sec = max(30.0, float(v.get("stt_idle_unload_sec", 1800.0)))
        self._tts_idle_unload_sec = max(30.0, float(v.get("tts_idle_unload_sec", 900.0)))
        self._chimes_enabled = bool(v.get("chimes_enabled", True))
        self._chime_waves = {
            "wake": _build_chime_wave("wake"),
            "thinking": _build_chime_wave("thinking"),
            "timeout": _build_chime_wave("timeout"),
        }
        self._stt_active_device = ""
        self._stt_active_compute = ""
        self._stt_loaded_model = self._stt_model_name
        self._tts_echo_lock = threading.Lock()
        self._tts_playing = False
        self._last_tts_end_mono = 0.0
        self._recent_tts: deque[tuple[float, str]] = deque(maxlen=8)

        self._stt = None
        self._last_stt_used = 0.0
        self._vosk_model = None
        self._stream_vad = _SileroStreamVAD()
        self._last_stt_rejected = 0
        self._tts_engine = TtsEngine(root_dir, cfg, log_fn=self._log)
        self._worker_thread: threading.Thread | None = None
        self._tts_thread: threading.Thread | None = None
        self._warmup_thread: threading.Thread | None = None
        self._tts_q_lock = threading.Lock()
        self._tts_queue: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=16)

        self._last_wake_ts = 0.0
        self._last_error: str | None = None
        self._mic_status = "closed"
        self._mic_device_name = "Default"
        self._mic_level = 0.0
        self._peak_level = 0.0
        self._wake_count = 0
        self._last_wake_text = ""
        self._last_stt_text = ""
        self._last_stt_ms = 0
        self._last_tts_text = ""
        self._last_tts_ms = 0
        self._last_tts_engine = ""
        self._last_tts_error = ""
        self._voice_log: deque[str] = deque(maxlen=80)

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def wake_enabled(self) -> bool:
        return self._wake_enabled

    @property
    def speak_typed(self) -> bool:
        return self._speak_typed

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def live_mode(self) -> bool:
        return bool(self._live_mode)

    @property
    def muted(self) -> bool:
        return bool(self._muted)

    def _is_music_active(self) -> bool:
        return bool(self._is_music_active_fn()) if self._is_music_active_fn is not None else False

    def set_muted(self, muted: bool) -> bool:
        """Force mute or unmute microphone: closes input stream and blocks all voice capture while muted."""
        flag = bool(muted)
        self._muted = flag
        if flag:
            self._live_mode = False
            self._conv_window_event.clear()
            self._followup_listen_event.clear()
            self._ptt_event.clear()
            self._cancel_listen_event.set()
            self._reopen_stream_event.set()
            self._set_level(0.0)
            with self._diag_lock:
                self._mic_status = "muted (forced)"
            self._set_state("muted")
            self._log("VOICE", "Force Mute ON: closed input stream and blocked voice capture.")
        else:
            self._cancel_listen_event.clear()
            self._reopen_stream_event.set()
            if self.state == "muted":
                self._set_state("idle")
            self._log("VOICE", "Force Mute OFF: microphone unlocked.")
        return self._muted

    def set_live_mode(self, enabled: bool) -> bool:
        """Enable or disable continuous Jarvis-style turn-by-turn conversation with calm pauses."""
        flag = bool(enabled)
        if flag and self._muted:
            self._live_mode = False
            self._log("VOICE", "Blocked Live Mode ON while microphone is force-muted.")
            return False
        self._live_mode = flag
        if flag:
            self._cancel_listen_event.clear()
            self._log(
                "VOICE",
                f"Live Mode ON (silence={self._live_silence_sec:.1f}s, max_turn={int(self._live_max_sec)}s, wait={int(self._live_wait_sec)}s).",
            )
            if self.state == "idle":
                self.open_followup_window()
        else:
            self._conv_window_event.clear()
            self._followup_listen_event.clear()
            self._ptt_event.clear()
            if self.state == "listening":
                self._cancel_listen_event.set()
            self._log("VOICE", "Live Mode OFF.")
        return self._live_mode

    def _rotate_log_if_needed(self) -> None:
        if not self._log_path.exists():
            return
        if self._log_path.stat().st_size < VOICE_LOG_MAX_BYTES:
            return
        for idx in range(VOICE_LOG_BACKUPS, 1, -1):
            src = pathlib.Path(f"{self._log_path}.{idx - 1}")
            dst = pathlib.Path(f"{self._log_path}.{idx}")
            if src.exists():
                src.replace(dst)
        self._log_path.replace(pathlib.Path(f"{self._log_path}.1"))

    def log_event(self, tag: str, message: str) -> None:
        """Public thread-safe event logger for Brain/App instrumentation."""
        self._log(tag, message)

    def _log(self, tag: str, message: str) -> None:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        line = f"[{ts}] [{tag}] {message}"
        with self._diag_lock:
            self._voice_log.append(line)
        with self._log_lock:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate_log_if_needed()
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

    def _set_state(self, new_state: str) -> None:
        with self._state_lock:
            self._state = new_state
        self._on_state(new_state)

    def _set_level(self, level: float) -> None:
        val = max(0.0, min(1.0, float(level)))
        with self._diag_lock:
            self._mic_level = val
            if val > self._peak_level:
                self._peak_level = val
        self._on_level(val)

    def update_config(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg
        v = cfg.get("voice", {})
        old_dev = self._input_device
        old_stt = self._stt_model_name
        self._wake_enabled = bool(v.get("wake_word_enabled", self._wake_enabled))
        self._tts_enabled = bool(v.get("tts_enabled", self._tts_enabled))
        self._speak_typed = bool(v.get("speak_typed_replies", self._speak_typed))
        self._input_device = int(v.get("input_device", self._input_device))
        self._wake_sensitivity = float(v.get("wake_sensitivity", self._wake_sensitivity))
        self._speech_threshold = float(v.get("speech_threshold", self._speech_threshold))
        self._tts_voice = str(v.get("tts_voice", self._tts_voice))
        self._tts_rate = int(v.get("tts_rate", self._tts_rate))
        old_dev_pref = getattr(self, "_stt_device_pref", "auto")
        self._stt_model_name = str(v.get("stt_model", self._stt_model_name))
        self._stt_device_pref = str(v.get("stt_device", old_dev_pref)).strip().lower()
        self._listen_timeout_sec = max(2.0, min(15.0, float(v.get("listen_timeout_sec", self._listen_timeout_sec))))
        self._followup_window_sec = max(2.0, min(20.0, float(v.get("follow_up_window_sec", self._followup_window_sec))))
        self._endpoint_silence_short_sec = max(0.25, min(5.0, float(v.get("endpoint_silence_short_sec", self._endpoint_silence_short_sec))))
        self._endpoint_silence_long_sec = max(0.25, min(5.0, float(v.get("endpoint_silence_long_sec", self._endpoint_silence_long_sec))))
        if "live_mode_enabled" in v:
            self._live_mode = bool(v.get("live_mode_enabled", self._live_mode))
        self._live_silence_sec = max(1.0, min(6.0, float(v.get("live_mode_silence_sec", self._live_silence_sec))))
        self._live_max_sec = max(15.0, min(90.0, float(v.get("live_mode_max_sec", self._live_max_sec))))
        self._live_wait_sec = max(8.0, min(60.0, float(v.get("live_mode_wait_sec", self._live_wait_sec))))
        self._stt_idle_unload_sec = max(30.0, float(v.get("stt_idle_unload_sec", self._stt_idle_unload_sec)))
        self._tts_idle_unload_sec = max(30.0, float(v.get("tts_idle_unload_sec", self._tts_idle_unload_sec)))
        self._chimes_enabled = bool(v.get("chimes_enabled", self._chimes_enabled))
        self._tts_engine.update_config(cfg)
        if (old_stt != self._stt_model_name or old_dev_pref != self._stt_device_pref) and self._stt is not None:
            self._stt = None
            self._stt_active_device = ""
            self._stt_active_compute = ""
            gc.collect()
            self._log("STT", f"Switched Whisper model to '{self._stt_model_name}' (device={self._stt_device_pref})")
        if old_dev != self._input_device:
            self._reopen_stream_event.set()

    def start(self) -> None:
        """Start background audio loop and dedicated COM-safe TTS worker thread."""
        if not (self._tts_thread and self._tts_thread.is_alive()):
            self._stop_event.clear()
            self._tts_thread = threading.Thread(
                target=self._tts_loop, name="aide-tts-worker", daemon=True
            )
            self._tts_thread.start()

        if not self._cfg.get("voice", {}).get("enabled", True):
            self._mic_status = "disabled in config.toml"
            return
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._worker_thread = threading.Thread(
            target=self._audio_loop, name="aide-voice-loop", daemon=True
        )
        self._worker_thread.start()
        self._warmup_thread = threading.Thread(
            target=self._prewarm_models, name="aide-voice-warmup", daemon=True
        )
        self._warmup_thread.start()
        self._log("INIT", "Voice engine started.")

    def _prewarm_models(self) -> None:
        """Warm up local STT and neural TTS ack cache in background so first response is fast."""
        try:
            if self._stop_event.is_set():
                return
            self._ensure_stt()
            self._last_stt_used = time.time()
        except Exception as exc:
            self._log("WARMUP", f"STT warmup failed: {exc}")
        try:
            if self._stop_event.is_set() or not self._tts_enabled:
                return
            if self._tts_voice.startswith("kokoro:") or self._tts_voice.startswith("piper:"):
                self._tts_engine.preload_acks(
                    voice_id=self._tts_voice,
                    rate=self._tts_rate,
                    stop_check=self._stop_event.is_set,
                    max_bytes=5 * 1024 * 1024,
                )
        except Exception as exc:
            self._log("WARMUP", f"TTS ack warmup failed: {exc}")

    def _enqueue_tts(self, item: tuple[Any, ...]) -> int:
        """Enqueue TTS item into bounded queue (maxsize 16), dropping oldest non-priority on overflow."""
        with self._tts_q_lock:
            try:
                self._tts_queue.put_nowait(item)
                return self._tts_queue.qsize()
            except queue.Full:
                items: list[tuple[Any, ...]] = []
                while True:
                    try:
                        items.append(self._tts_queue.get_nowait())
                    except queue.Empty:
                        break
                drop_idx = next(
                    (i for i, it in enumerate(items) if not (len(it) >= 6 and bool(it[5]))),
                    0,
                )
                if items:
                    dropped = items.pop(drop_idx)
                    if len(dropped) >= 3:
                        done_evt, res_dict = dropped[1], dropped[2]
                        if res_dict is not None:
                            res_dict["ok"] = False
                            res_dict["error"] = "Dropped due to full TTS queue"
                        if done_evt is not None:
                            done_evt.set()
                for kept in items:
                    self._tts_queue.put_nowait(kept)
                self._tts_queue.put_nowait(item)
                self._log("TTS", "queue_full dropped_oldest=1")
                return self._tts_queue.qsize()

    def stop(self) -> None:
        self._stop_event.set()
        self._ptt_event.set()
        self._reopen_stream_event.set()
        self._tts_engine.stop_now()
        self._enqueue_tts(("", None, None, False, time.perf_counter(), True))
        cur = threading.current_thread()
        for thr, tout in (
            (self._worker_thread, 2.0),
            (self._tts_thread, 2.0),
            (self._warmup_thread, 1.0),
        ):
            if thr is not None and thr.is_alive() and thr is not cur:
                thr.join(timeout=tout)

    def interrupt_speaking(self) -> None:
        """Immediately stop active TTS playback and clear queued sentences (barge-in)."""
        while not self._tts_queue.empty():
            try:
                item = self._tts_queue.get_nowait()
                _, done_evt, res_dict, _ = item[:4]
                if res_dict is not None:
                    res_dict["ok"] = False
                    res_dict["error"] = "Interrupted by user"
                if done_evt is not None:
                    done_evt.set()
            except queue.Empty:
                break
        self._tts_engine.stop_now()
        if self.state == "speaking":
            self._set_state("idle")
        self._log("TTS", "Interrupted by user barge-in.")

    def _play_chime(self, kind: str) -> None:
        """Play non-blocking synthesized 'wake' or 'thinking' chime when enabled."""
        if not getattr(self, "_chimes_enabled", True) or self._stop_event.is_set():
            return
        wave = self._chime_waves.get(kind)
        if wave is None:
            return
        try:
            import sounddevice as sd

            sd.play(wave, 24000, blocking=False)
        except Exception as exc:
            self._log("AUDIO", f"Chime playback failed: {exc}")

    def trigger_push_to_talk(self) -> None:
        """Start listening on Ctrl+F1/Speak, or cancel immediately if already listening."""
        if self._muted:
            self._ptt_event.clear()
            self._conv_window_event.clear()
            self._followup_listen_event.clear()
            self._log("VOICE", "Blocked Push-to-Talk while microphone is force-muted.")
            return
        if self.state == "listening":
            self._cancel_listen_event.set()
            self._ptt_event.clear()
            self._conv_window_event.clear()
            self._followup_listen_event.clear()
            return
        self.interrupt_speaking()
        self._cancel_listen_event.clear()
        self._conv_window_event.clear()
        self._followup_listen_event.clear()
        self._ptt_event.set()

    def open_followup_window(self) -> None:
        """Keep mic actively listening for follow-up commands without repeating wake word."""
        if self._stop_event.is_set() or self._muted:
            return
        self._conv_window_event.set()
        self._followup_listen_event.set()
        self._ptt_event.set()
        self._log("VOICE", f"Conversation window open ({int(self._followup_window_sec)}s).")

    def list_input_devices(self) -> list[dict[str, Any]]:
        """Return available Windows audio input devices."""
        devices: list[dict[str, Any]] = [
            {"index": -1, "name": "System Default Microphone", "channels": 1, "default_sr": SR}
        ]
        try:
            import sounddevice as sd

            default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
            for idx, info in enumerate(sd.query_devices()):
                if int(info.get("max_input_channels", 0)) > 0:
                    raw_name = str(info.get("name", f"Device {idx}")).replace("\r", " ").replace("\n", " ")
                    low_name = raw_name.lower()
                    is_bt = any(tok in low_name for tok in ("headset", "hands-free", "bthhfenum"))
                    suffix = " (Default)" if idx == default_in else ""
                    if is_bt:
                        suffix += " [BT Call Mode - Muffled Audio]"
                    devices.append(
                        {
                            "index": idx,
                            "name": raw_name + suffix,
                            "is_bluetooth_hfp": is_bt,
                            "channels": int(info.get("max_input_channels", 1)),
                            "default_sr": int(info.get("default_samplerate", SR)),
                        }
                    )
        except Exception as exc:
            self._log("MIC", f"Failed to query devices: {exc}")
        return devices

    def list_tts_voices(self) -> list[dict[str, str]]:
        """List installed Kokoro, Piper, and SAPI5 voices."""
        return self._tts_engine.list_voices()

    def diagnostics(self) -> dict[str, Any]:
        """Return live voice health & diagnostics snapshot for the Voice Test page."""
        with self._diag_lock:
            return {
                "mic_status": self._mic_status,
                "mic_device_index": self._input_device,
                "mic_device_name": self._mic_device_name,
                "mic_level": round(self._mic_level, 3),
                "peak_level": round(self._peak_level, 3),
                "speech_threshold": self._speech_threshold,
                "live_mode": self._live_mode,
                "muted": self._muted,
                "wake_enabled": self._wake_enabled,
                "wake_sensitivity": self._wake_sensitivity,
                "wake_count": self._wake_count,
                "last_wake_text": self._last_wake_text,
                "stt_model": self._stt_loaded_model or self._stt_model_name,
                "stt_device": self._stt_active_device or "unloaded",
                "stt_compute": self._stt_active_compute,
                "last_stt_text": self._last_stt_text,
                "last_stt_ms": self._last_stt_ms,
                "stt_loaded": self._stt is not None,
                "vosk_loaded": self._vosk_model is not None,
                "tts_enabled": self._tts_enabled,
                "speak_typed_replies": self._speak_typed,
                "tts_voice": self._tts_voice,
                "last_tts_text": self._last_tts_text,
                "last_tts_ms": self._last_tts_ms,
                "last_tts_engine": self._last_tts_engine,
                "last_tts_error": self._last_tts_error,
                "last_error": self._last_error or "",
                "log_lines": list(self._voice_log)[-40:],
            }

    def reset_peak_meter(self) -> None:
        with self._diag_lock:
            self._peak_level = 0.0

    def _effective_stt_idle_unload_sec(self) -> float:
        """Keep CPU Whisper unload capped at 300s while letting CUDA stay warm per stt_idle_unload_sec."""
        if self._stt_active_device == "cuda":
            return float(self._stt_idle_unload_sec)
        return min(float(self._stt_idle_unload_sec), 300.0)

    def _ensure_vosk(self):
        if self._vosk_model is not None:
            return self._vosk_model
        with self._vosk_load_lock:
            if self._vosk_model is not None:
                return self._vosk_model
            import vosk

            vosk.SetLogLevel(-1)
            rel = self._cfg.get("voice", {}).get(
                "vosk_model_dir", "models/vosk-model-small-en-us-0.15"
            )
            model_path = pathlib.Path(rel)
            if not model_path.is_absolute():
                model_path = self._root / model_path
            if not model_path.exists():
                raise FileNotFoundError(f"Vosk model not found at {model_path}")
            rss_before = _process_rss_mb()
            self._vosk_model = vosk.Model(str(model_path))
            rss_after = _process_rss_mb()
            self._log("WAKE", f"Loaded Vosk model from {model_path.name} (rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f})")
            return self._vosk_model

    def _ensure_stt(self):
        if self._stt is not None:
            return self._stt
        with self._stt_load_lock:
            if self._stt is not None:
                return self._stt
            import ctranslate2
            from faster_whisper import WhisperModel

            v = self._cfg.get("voice", {})
            model_name = self._stt_model_name or v.get("stt_model", "small")
            cache_rel = v.get("whisper_cache_dir", "models/whisper")
            cache_dir = pathlib.Path(cache_rel)
            if not cache_dir.is_absolute():
                cache_dir = self._root / cache_rel

            dev_pref = getattr(self, "_stt_device_pref", "auto")
            t_load = time.perf_counter()
            rss_before = _process_rss_mb()
            if dev_pref in ("auto", "cuda"):
                _register_cuda_dll_dirs()
                try:
                    if ctranslate2.get_cuda_device_count() > 0:
                        self._stt = WhisperModel(
                            model_name,
                            device="cuda",
                            compute_type="int8_float16",
                            download_root=str(cache_dir),
                            local_files_only=True,
                        )
                        load_ms = int((time.perf_counter() - t_load) * 1000)
                        rss_after = _process_rss_mb()
                        self._stt_active_device = "cuda"
                        self._stt_active_compute = "int8_float16"
                        self._stt_loaded_model = model_name
                        self._log("STT", f"Loaded faster-whisper '{model_name}' (CUDA int8_float16 offline) in {load_ms}ms")
                        self._log(
                            "STT",
                            f"model_load device=cuda model={model_name} load_ms={load_ms} rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f}",
                        )
                        return self._stt
                except Exception as exc:
                    self._log("STT", f"CUDA Whisper load unavailable ({exc}); falling back to CPU int8")

            # CPU fallback: prefer fast base.en when CUDA small cannot load (keeps fallback <0.8s & ~110 MB RAM)
            cpu_model = model_name
            if dev_pref == "auto" and model_name in ("small", "large-v3-turbo"):
                base_cache = cache_dir / "models--Systran--faster-whisper-base.en"
                if base_cache.is_dir():
                    cpu_model = "base.en"
            t_cpu = time.perf_counter()
            self._stt = WhisperModel(
                cpu_model,
                device="cpu",
                compute_type="int8",
                download_root=str(cache_dir),
                local_files_only=True,
            )
            load_ms = int((time.perf_counter() - t_cpu) * 1000)
            rss_after = _process_rss_mb()
            self._stt_active_device = "cpu"
            self._stt_active_compute = "int8"
            self._stt_loaded_model = cpu_model
            self._log("STT", f"Loaded faster-whisper '{cpu_model}' (CPU int8 offline) in {load_ms}ms")
            self._log(
                "STT",
                f"model_load device=cpu model={cpu_model} load_ms={load_ms} rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f}",
            )
            return self._stt

    def say(self, text: str, follow_up: bool = False, conv_window: bool = False, priority: bool = False) -> None:
        """Queue text to be spoken asynchronously; optionally auto-listen for reply or follow-up window."""
        mode: Any = True if follow_up else ("conv" if conv_window else False)
        if not self._tts_enabled or not text or not text.strip():
            if follow_up and not self._stop_event.is_set():
                self._conv_window_event.clear()
                self._followup_listen_event.set()
                self._ptt_event.set()
            elif conv_window and not self._stop_event.is_set():
                self.open_followup_window()
            else:
                self._set_state("idle")
            return
        clean_txt = text.strip()[:700]
        words = len(clean_txt.split())
        enq_ts = time.perf_counter()
        if self.state == "listening":
            self._conv_window_event.clear()
            self._followup_listen_event.clear()
            self._cancel_listen_event.set()
        self._set_state("speaking")
        is_prio = bool(priority or follow_up)
        q_depth = self._enqueue_tts((clean_txt, None, None, mode, enq_ts, is_prio))
        self._log("TTS", f"enqueue q_depth={q_depth} words={words}")

    def test_tts(self, text: str | None = None) -> dict[str, Any]:
        """Speak text synchronously for the Voice Test page and report latency & any error."""
        done = threading.Event()
        result: dict[str, Any] = {}
        clean_txt = (str(text or "").strip() or f"{self._assistant_name} offline voice check. Systems are ready.")[:400]
        q_depth = self._enqueue_tts((clean_txt, done, result, False, time.perf_counter(), True))
        self._log("TTS", f"enqueue q_depth={q_depth} words={len(clean_txt.split())}")
        done.wait(timeout=15.0)
        if not result:
            return {"ok": False, "error": "TTS worker timed out."}
        return result

    def _tts_loop(self) -> None:
        """Dedicated TTS loop using Kokoro-82M -> Piper -> SAPI5 fallback with idle unload."""
        coinit = False
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
            coinit = True
        except Exception as exc:
            self._last_tts_error = f"CoInitialize failed: {exc}"
            self._log("TTS", self._last_tts_error)

        try:
            while not self._stop_event.is_set():
                try:
                    item = self._tts_queue.get(timeout=1.0)
                except queue.Empty:
                    self._tts_engine.unload_if_idle(self._tts_idle_unload_sec)
                    continue
                if len(item) >= 5:
                    text, done_evt, res_dict, follow_up, enq_ts = item[:5]
                else:
                    text, done_evt, res_dict, follow_up = item
                    enq_ts = time.perf_counter()
                if self._stop_event.is_set() or not text:
                    if done_evt:
                        done_evt.set()
                    continue

                words = len(text.split())
                queue_wait_ms = max(0, int((time.perf_counter() - float(enq_ts)) * 1000))
                self._log("TTS", f"synth_start queue_wait_ms={queue_wait_ms} words={words} voice={self._tts_voice}")
                self._record_tts_spoken(text, playing=True)
                self._set_state("speaking")
                try:
                    res = self._tts_engine.speak(
                        text,
                        voice_id=self._tts_voice,
                        rate=self._tts_rate,
                        stop_check=self._stop_event.is_set,
                    )
                finally:
                    self._record_tts_spoken(text, playing=False)
                with self._diag_lock:
                    self._last_tts_text = text[:160]
                    self._last_tts_ms = int(res.get("first_word_ms", 0))
                    self._last_tts_engine = str(res.get("engine", ""))
                    self._last_tts_error = str(res.get("error", ""))
                if res.get("ok"):
                    self._log(
                        "TTS",
                        f"first_audio engine={res['engine']} first_audio_ms={res['first_word_ms']} total_ms={res['total_ms']} sent={res['sentences']} words={words}",
                    )
                    self._log(
                        "TTS",
                        f"Spoke via {res['engine']} ({res['sentences']} sent, first_word={res['first_word_ms']}ms, total={res['total_ms']}ms)",
                    )
                else:
                    self._last_error = f"TTS error: {res.get('error')}"
                    self._log("TTS", f"ERROR: {res.get('error')}")

                if follow_up and not self._muted and res.get("ok") and not self._stop_event.is_set() and self._tts_queue.empty():
                    time.sleep(0.45)
                    if self._muted:
                        continue
                    if follow_up == "conv":
                        self.open_followup_window()
                    else:
                        self._conv_window_event.clear()
                        self._followup_listen_event.set()
                        self._ptt_event.set()
                        self._log("VOICE", "Listening automatically for oral confirmation/reply.")
                elif self.state == "speaking":
                    time.sleep(0.35)
                    self._set_state("muted" if self._muted else "idle")
                if res_dict is not None:
                    res_dict.update(res)
                if done_evt is not None:
                    done_evt.set()
        finally:
            self._tts_engine.force_unload()
            if coinit:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _wake_phrases(self) -> list[str]:
        nm = self._assistant_name.strip().lower()
        default_phrases = [nm, f"hey {nm}", f"okay {nm}", f"wake up {nm}"]
        raw = self._cfg.get("voice", {}).get("wake_phrases", default_phrases)
        return [str(p).strip().lower() for p in raw if str(p).strip()]

    def _check_wake_phrase(self, result_json: str, is_partial: bool = False) -> bool:
        if self._muted or is_partial:
            return False
        try:
            data = json.loads(result_json)
        except Exception:
            return False
        text = (data.get("text") or "").strip().lower()
        if not text:
            return False
        phrases = self._wake_phrases()
        matched = next((p for p in phrases if re.search(rf"\b{re.escape(p)}\b", text)), None)
        if not matched:
            return False

        music_active = self._is_music_active()
        sensitivity = max(0.30, min(0.95, float(self._wake_sensitivity)))
        words = data.get("result") or []
        avg_conf = 1.0
        min_conf = max(0.25, 1.08 - sensitivity)
        if music_active:
            min_conf = max(0.85, min(0.95, min_conf + 0.35))
            if not words:
                self._log("WAKE", f"Rejected '{text}' during music playback (no word confidence scores)")
                return False
        if words:
            avg_conf = sum(float(w.get("conf", 1.0)) for w in words) / len(words)
            if avg_conf < min_conf:
                self._log(
                    "WAKE",
                    f"Rejected '{text}' (conf={avg_conf:.2f} < {min_conf:.2f} at sens={sensitivity:.2f})",
                )
                return False

        now = time.time()
        if now - self._last_wake_ts < 1.8:
            return False
        self._last_wake_ts = now
        with self._diag_lock:
            self._wake_count += 1
            self._last_wake_text = f"{text} (conf={avg_conf:.2f})"
        self._log("WAKE", f"Detected '{text}' (conf={avg_conf:.2f}, partial=False)")
        return True

    def _transcript_starts_with_wake(self, text: str) -> bool:
        """Return True if raw Whisper transcript begins with a configured wake phrase."""
        norm = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
        norm = re.sub(r"\s+", " ", norm)
        if not norm:
            return False
        return any(
            norm == p or norm.startswith(p + " ")
            for p in self._wake_phrases()
        )

    def _validate_music_wake_capture(self, raw_text: str, speech_ms: int) -> bool:
        """Enforce >= 450 ms speech and leading wake phrase when music is playing."""
        if not self._is_music_active():
            return True
        if speech_ms < 450:
            self._log("VOICE", f"Dropped wake capture during music playback (speech_ms={speech_ms} < 450)")
            return False
        if not self._transcript_starts_with_wake(raw_text):
            self._log("VOICE", f"Dropped non-wake capture during music playback: {raw_text!r}")
            return False
        return True

    def _strip_wake_prefix(self, text: str) -> str:
        """Strip a residual leading wake phrase without touching normal commands."""
        nm = re.escape(self._assistant_name.strip().lower())
        cleaned = re.sub(
            rf"^\s*(?:(?:okay|ok|alright|hey|hi|hello|please|wake\s+up)[,\s]+)*{nm}\b[,\s:.-]*",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        ).strip()
        return cleaned

    def _filter_confident_segments(self, segments: list[Any]) -> str:
        """Reject likely noise hallucinations using Whisper confidence metrics."""
        kept: list[str] = []
        rejected = 0
        for seg in segments:
            txt = (getattr(seg, "text", "") or "").strip()
            if not txt:
                continue
            avg_lp = float(getattr(seg, "avg_logprob", -0.3))
            no_sp = float(getattr(seg, "no_speech_prob", 0.0))
            comp = float(getattr(seg, "compression_ratio", 1.0))
            if no_sp > 0.80 or comp > 2.4 or (avg_lp < -1.15 and no_sp > 0.50) or avg_lp < -1.65:
                rejected += 1
                self._log(
                    "STT",
                    f"Rejected low-confidence segment {txt!r} (lp={avg_lp:.2f}, nsp={no_sp:.2f}, cr={comp:.2f})",
                )
                continue
            kept.append(txt)
        with self._diag_lock:
            self._last_stt_rejected = rejected
        return " ".join(kept).strip()

    def _capture_and_transcribe(
        self,
        audio_q: "queue.Queue[np.ndarray]",
        pre_roll: deque[np.ndarray] | None = None,
        *,
        drain_initial: bool = False,
        strip_wake: bool = False,
        play_wake_chime: bool = False,
        conv_window: bool = False,
        source: str | None = None,
    ) -> str:
        """Capture spoken command via Silero VAD + wall-clock inactivity timer, preprocess, and transcribe."""
        if self._muted:
            return ""
        is_live_turn = bool(self._live_mode)
        cap_source = source or ("live" if is_live_turn else ("followup" if conv_window else ("wake" if strip_wake else "ptt")))
        self._log("CAPTURE", f"start source={cap_source}")
        thresh = max(0.0025, min(float(self._speech_threshold), 0.008))
        capture_limit_sec = float(self._live_max_sec) if is_live_turn else 15.0
        max_blocks = int(capture_limit_sec * SR / BLOCK)
        wait_sec = float(
            self._live_wait_sec
            if is_live_turn
            else (self._followup_window_sec if conv_window else self._listen_timeout_sec)
        )
        onset_timeout = max(2, int(wait_sec * SR / BLOCK))
        sil_short = float(self._live_silence_sec) if is_live_turn else float(self._endpoint_silence_short_sec)
        sil_long = float(self._live_silence_sec) if is_live_turn else float(self._endpoint_silence_long_sec)
        pause_limit_short = max(1, int(sil_short * SR / BLOCK))
        pause_limit_long = max(1, int(sil_long * SR / BLOCK))

        blocks: list[np.ndarray] = []
        onset_ring: deque[np.ndarray] = deque(maxlen=5)  # ~320 ms live lookback right before onset
        started = False
        quiet = 0
        active_speech_blocks = 0
        idle_wait = 0

        self._cancel_listen_event.clear()
        self._stream_vad.reset()
        self._set_state("listening")
        if play_wake_chime:
            self._play_chime("wake")

        t_listen_start = time.monotonic()
        t_onset_deadline = t_listen_start + wait_sec
        t_total_deadline = t_listen_start + capture_limit_sec

        # Drain stale audio ONLY after ORA's own TTS follow-up prompt so connected speech after wake is intact.
        if drain_initial:
            while not audio_q.empty():
                try:
                    audio_q.get_nowait()
                except queue.Empty:
                    break

        for _ in range(max_blocks):
            if (
                self._stop_event.is_set()
                or self._muted
                or self._reopen_stream_event.is_set()
                or self._cancel_listen_event.is_set()
                or (conv_window and self._is_tts_active_or_recent(cooldown_sec=0.0))
            ):
                break
            now_mono = time.monotonic()
            if not started and now_mono >= t_onset_deadline:
                break
            if started and now_mono >= t_total_deadline:
                break
            try:
                chunk = audio_q.get(timeout=0.25)
            except queue.Empty:
                if not started:
                    idle_wait += 4
                    if idle_wait >= onset_timeout or time.monotonic() >= t_onset_deadline:
                        break
                elif quiet > 0:
                    quiet += 4
                    if quiet > pause_limit_long:
                        break
                continue

            f32 = chunk.astype(np.float32) / 32768.0
            f32 = f32 - float(np.mean(f32))
            rms = float(np.sqrt(np.mean(f32 ** 2)))
            self._set_level(min(1.0, rms * 14.0))

            vad_p = self._stream_vad.prob(f32)
            # Require genuine vocal activity before locking started=True so fan/desk hum cannot stall listening
            onset_p = 0.48 if conv_window else 0.44
            if vad_p is not None:
                if started:
                    is_speech = (vad_p >= 0.32 and rms >= thresh) or (vad_p >= 0.44)
                elif conv_window:
                    is_speech = (vad_p >= onset_p) and (rms >= max(thresh, 0.004))
                else:
                    is_speech = (vad_p >= onset_p and rms >= max(thresh * 0.7, 0.0025)) or (rms >= 0.045)
            else:
                is_speech = rms >= thresh

            if is_speech:
                if not started:
                    if pre_roll and idle_wait <= 4:
                        # Continuous speech right across wake trigger: keep pre-wake context + intermediate frames contiguously.
                        tail = list(pre_roll)[-24:]
                        for pr in tail:
                            pr_f = pr.astype(np.float32) / 32768.0
                            blocks.append(pr_f - float(np.mean(pr_f)))
                        blocks.extend(onset_ring)
                    elif onset_ring:
                        # Paused after wake or follow-up/PTT: keep only the live ~320 ms directly before onset
                        # so soft leading consonants (/k/, /s/, /p/) aren't clipped and stale pre_roll isn't spliced.
                        blocks.extend(onset_ring)
                    onset_ring.clear()
                    started = True
                active_speech_blocks += 1
                quiet = 0
            elif started:
                quiet += 1
            else:
                onset_ring.append(f32)
                idle_wait += 1
                if idle_wait >= onset_timeout or time.monotonic() >= t_onset_deadline:
                    break

            if started:
                blocks.append(f32)
                active_sec = active_speech_blocks * BLOCK / SR
                limit = pause_limit_long if active_sec >= 3.0 else pause_limit_short
                if quiet > limit:
                    break

        self._set_level(0.0)
        if self._muted:
            self._set_state("muted")
            return ""
        if not blocks or active_speech_blocks < 2:
            # Recover very fast single-breath speech right inside pre_roll ONLY if not cancelled and music is idle
            if strip_wake and pre_roll and not self._cancel_listen_event.is_set() and active_speech_blocks == 0 and not self._is_music_active():
                voiced_tail = [
                    (pr.astype(np.float32) / 32768.0)
                    for pr in list(pre_roll)[-PRE_ROLL_BLOCKS:]
                    if float(np.sqrt(np.mean((pr.astype(np.float32) / 32768.0) ** 2))) >= thresh
                ]
                if len(voiced_tail) >= 6:
                    blocks = voiced_tail
            if not blocks or (active_speech_blocks < 2 and len(blocks) < 6):
                self._cancel_listen_event.clear()
                self._set_state("idle")
                self._play_chime("timeout")
                cap_total_ms = int((time.monotonic() - t_listen_start) * 1000)
                self._log("CAPTURE", f"end speech_ms=0 trailing_silence_ms={cap_total_ms} total_ms={cap_total_ms} status=timeout")
                self._log("STT", f"Listening closed on inactivity timeout ({wait_sec:.1f}s).")
                if is_live_turn:
                    self._live_mode = False
                    self._log("VOICE", "Live Mode paused on inactivity timeout.")
                return ""

        # Keep ~192 ms (3 blocks) of trailing padding so final consonants are not clipped
        if quiet > 3 and len(blocks) > quiet:
            blocks = blocks[: len(blocks) - (quiet - 3)]

        speech_ms = int(active_speech_blocks * BLOCK * 1000 / SR)
        trailing_silence_ms = int(quiet * BLOCK * 1000 / SR)
        cap_total_ms = int((time.monotonic() - t_listen_start) * 1000)
        self._log(
            "CAPTURE",
            f"end speech_ms={speech_ms} trailing_silence_ms={trailing_silence_ms} total_ms={cap_total_ms}",
        )

        if (cap_source == "wake" or strip_wake) and self._is_music_active() and speech_ms < 450:
            self._log("VOICE", f"Dropped wake capture during music playback (speech_ms={speech_ms} < 450)")
            self._set_state("muted" if self._muted else "idle")
            self._play_chime("timeout")
            return ""

        self._set_state("thinking")
        self._play_chime("thinking")
        t0 = time.perf_counter()
        raw_audio = np.concatenate(blocks, axis=0)
        audio = _preprocess_utterance(raw_audio)
        audio_ms = int(len(audio) * 1000 / SR)
        was_cold = self._stt is None
        stt = self._ensure_stt()
        self._last_stt_used = time.time()
        extra_vocab = f"{self._assistant_name}, Quick Share, Word 2016, lakh, crore, rupees, GST, percent."
        base_prompt = (self._initial_prompt_fn() or "").strip()
        prompt = (
            f"{base_prompt} {extra_vocab}".strip()
            if base_prompt
            else f"{self._assistant_name} desktop assistant commands: open Calculator, Chrome, Spotify, Downloads, Documents, Desktop. {extra_vocab}"
        )
        # Keep Whisper's internal Silero pass only for longer multi-second captures to avoid double-trimming crisp short utterances
        use_vad = len(audio) > int(4.5 * SR)
        beam_sz = 2 if self._stt_active_device == "cuda" else 1
        self._log(
            "STT",
            f"transcribe_start audio_ms={audio_ms} model={self._stt_loaded_model} device={self._stt_active_device or 'cpu'} cold={int(was_cold)}",
        )
        t_stt = time.perf_counter()
        try:
            segs, _ = stt.transcribe(
                audio,
                language="en",
                task="transcribe",
                initial_prompt=prompt,
                beam_size=beam_sz,
                best_of=1,
                condition_on_previous_text=False,
                vad_filter=use_vad,
                vad_parameters={"min_silence_duration_ms": 450, "speech_pad_ms": 180} if use_vad else None,
            )
            text = self._filter_confident_segments(list(segs))
        except Exception as exc:
            self._log("STT", f"VAD fallback ({exc})")
            segs, _ = stt.transcribe(
                audio,
                language="en",
                task="transcribe",
                initial_prompt=prompt,
                beam_size=beam_sz,
                best_of=1,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            text = self._filter_confident_segments(list(segs))

        if (cap_source == "wake" or strip_wake) and text:
            if not self._validate_music_wake_capture(text, speech_ms):
                self._set_state("muted" if self._muted else "idle")
                self._play_chime("timeout")
                return ""
        if strip_wake and text:
            text = self._strip_wake_prefix(text)
            if not text:
                self._set_state("idle")
                self._play_chime("timeout")

        stt_ms = int((time.perf_counter() - t_stt) * 1000)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        with self._diag_lock:
            self._last_stt_text = text or "(empty)"
            self._last_stt_ms = elapsed_ms
        self._log(
            "STT",
            f"transcribe_end elapsed_ms={stt_ms} audio_ms={audio_ms} cold={int(was_cold)} model={self._stt_loaded_model} device={self._stt_active_device or 'cpu'}",
        )
        self._log(
            "STT",
            f"Transcribed ({self._stt_loaded_model} {self._stt_active_device or 'cpu'}) in {elapsed_ms}ms: {text!r}",
        )
        return text

    def _stream_kwargs(self, sd) -> tuple[dict[str, Any], str]:
        dev_idx = self._input_device
        dev_name = "System Default Microphone"
        hostapis = []
        devices: list[dict[str, Any]] = []
        try:
            hostapis = list(sd.query_hostapis())
            devices = list(sd.query_devices())
        except Exception as exc:
            self._log("AUDIO", f"Audio device query failed: {exc}")

        wasapi_idx = next(
            (i for i, h in enumerate(hostapis) if "wasapi" in str(h.get("name", "")).lower()),
            None,
        )

        if dev_idx < 0 and devices:
            # Prefer Windows WASAPI built-in Microphone Array (~3ms latency), never BT HFP / Sound Mapper.
            def _is_builtin_mic(info: dict[str, Any]) -> bool:
                if int(info.get("max_input_channels", 0)) <= 0:
                    return False
                nm = str(info.get("name", "")).lower()
                bad = ("headset", "hands-free", "bthhfenum", "stereo mix", "sound mapper", "primary sound")
                good = ("microphone array", "realtek", "internal mic")
                return any(g in nm for g in good) and not any(b in nm for b in bad)

            if wasapi_idx is not None:
                for i, info in enumerate(devices):
                    if info.get("hostapi") == wasapi_idx and _is_builtin_mic(info):
                        dev_idx = i
                        self._log("MIC", f"Auto-selected WASAPI built-in mic '{info.get('name')}'")
                        break

            if dev_idx < 0:
                def_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
                def_name = (
                    str(devices[def_in].get("name", "")).lower()
                    if isinstance(def_in, int) and 0 <= def_in < len(devices)
                    else ""
                )
                is_bt_or_mapper = any(
                    tok in def_name for tok in ("headset", "hands-free", "bthhfenum", "sound mapper", "primary sound")
                )
                if is_bt_or_mapper or wasapi_idx is not None:
                    for i, info in enumerate(devices):
                        if _is_builtin_mic(info):
                            dev_idx = i
                            self._log("MIC", f"Auto-selected built-in mic '{info.get('name')}' (keeps BT earbuds hi-fi)")
                            break

        capture_sr = SR
        if dev_idx >= 0:
            try:
                info = sd.query_devices(dev_idx)
                dev_name = str(info.get("name", f"Device {dev_idx}")).replace("\r", " ").replace("\n", " ")
                # Check if device accepts 16 kHz natively; WASAPI Realtek rejects 16 kHz and expects 48 kHz
                check_fn = getattr(sd, "check_input_settings", None)
                if callable(check_fn):
                    try:
                        check_fn(device=dev_idx, samplerate=SR, channels=1, dtype="int16")
                    except Exception:
                        native_sr = int(round(float(info.get("default_samplerate", 48000) or 48000)))
                        if native_sr > SR:
                            capture_sr = native_sr
                            self._log("MIC", f"Using native {capture_sr} Hz -> 16 kHz resampling for '{dev_name}'")
            except Exception:
                dev_name = f"Device {dev_idx}"

        blocksize = max(256, int(round(BLOCK * capture_sr / float(SR))))
        kwargs: dict[str, Any] = {
            "samplerate": capture_sr,
            "channels": 1,
            "blocksize": blocksize,
            "dtype": "int16",
        }
        if dev_idx >= 0:
            kwargs["device"] = dev_idx
        return kwargs, dev_name

    def _open_input_stream(
        self,
        sd,
        audio_q: "queue.Queue[np.ndarray]",
    ) -> tuple[Any, str, int]:
        """Open InputStream with automatic WASAPI->16 kHz resampling and MME fallback."""
        kwargs, dev_name = self._stream_kwargs(sd)
        capture_sr = int(kwargs.get("samplerate", SR))

        def _make_callback(sr_in: int):
            def callback(indata, frames, time_info, status):  # noqa: ARG001
                try:
                    audio_q.put_nowait(_resample_to_16k_int16(indata[:, 0], sr_in))
                except queue.Full:
                    pass

            return callback

        try:
            stream_ctx = sd.InputStream(callback=_make_callback(capture_sr), **kwargs)
            return stream_ctx, dev_name, capture_sr
        except Exception as exc:
            self._log("MIC", f"Primary stream open failed ({exc}); falling back to default 16 kHz MME")
            fallback_kwargs = {"samplerate": SR, "channels": 1, "blocksize": BLOCK, "dtype": "int16"}
            stream_ctx = sd.InputStream(callback=_make_callback(SR), **fallback_kwargs)
            return stream_ctx, "System Default Microphone", SR

    def _record_tts_spoken(self, text: str, *, playing: bool) -> None:
        now = time.monotonic()
        clean = " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))
        with self._tts_echo_lock:
            self._tts_playing = playing
            if playing and clean:
                self._recent_tts.append((now, clean))
            if not playing:
                self._last_tts_end_mono = now

    def _is_tts_active_or_recent(self, cooldown_sec: float = 0.5) -> bool:
        now = time.monotonic()
        with self._tts_echo_lock:
            if self._tts_playing:
                return True
            if cooldown_sec > 0 and self._last_tts_end_mono > 0 and (now - self._last_tts_end_mono) < cooldown_sec:
                return True
            return False

    def _is_tts_echo(self, text: str) -> bool:
        """Return True when captured STT matches the assistant's own recently spoken TTS output."""
        if not text:
            return False
        stripped = self._strip_wake_prefix(text)
        cand_norm = " ".join(re.findall(r"[a-z0-9]+", (stripped or text).lower()))
        cand_words = set(cand_norm.split())
        if len(cand_words) < 2:
            return False
        now = time.monotonic()
        with self._tts_echo_lock:
            recent = [txt for ts, txt in self._recent_tts if (now - ts) <= 15.0]
        if not recent:
            return False
        combined_words: set[str] = set()
        for prev in recent:
            if len(cand_norm) >= 6 and (cand_norm in prev or prev in cand_norm):
                return True
            prev_words = set(prev.split())
            combined_words.update(prev_words)
            if len(cand_words) >= 3:
                if difflib.SequenceMatcher(None, cand_norm, prev).ratio() >= 0.72:
                    return True
                if len(cand_words & prev_words) / len(cand_words) >= 0.70:
                    return True
        if len(cand_words) >= 4 and (len(cand_words & combined_words) / len(cand_words)) >= 0.72:
            return True
        return False

    def _dispatch_transcript(self, text: str) -> None:
        """Deliver transcript to Brain/App and ensure state returns to idle if no TTS started."""
        if text:
            if self._is_tts_echo(text):
                self._log("VOICE", f"Suppressed speaker echo: {text!r}")
                if self.state == "thinking":
                    self._set_state("idle")
                return
            self._on_transcript(text)
        if self.state == "thinking":
            self._set_state("idle")

    def _run_ptt_once(self, sd) -> None:
        """Open microphone strictly for one push-to-talk capture, then close immediately."""
        audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=96)
        stream_ctx, dev_name, _ = self._open_input_stream(sd, audio_q)
        with stream_ctx:
            with self._diag_lock:
                self._mic_status = "ok (push-to-talk)"
                self._mic_device_name = dev_name
            text = self._capture_and_transcribe(audio_q, play_wake_chime=True, source="ptt")
        with self._diag_lock:
            self._mic_status = "closed (wake off)"
        self._dispatch_transcript(text)

    def _audio_loop(self) -> None:
        try:
            import sounddevice as sd
            import vosk
        except Exception as exc:
            self._last_error = f"Audio unavailable: {exc}"
            self._mic_status = f"error: {exc}"
            self._log("MIC", self._last_error)
            return

        rec = None
        try:
            model = self._ensure_vosk()
            grammar = json.dumps([*self._wake_phrases(), "[unk]"])
            rec = vosk.KaldiRecognizer(model, SR, grammar)
            rec.SetWords(True)
        except Exception as exc:
            self._last_error = f"Wake-word unavailable: {exc}"
            self._log("WAKE", self._last_error)

        while not self._stop_event.is_set():
            self._reopen_stream_event.clear()

            if self._muted or (not self._wake_enabled and not self._live_mode):
                self._set_level(0.0)
                if self._muted:
                    self._ptt_event.clear()
                    self._conv_window_event.clear()
                    self._followup_listen_event.clear()
                    with self._diag_lock:
                        self._mic_status = "muted (forced)"
                    if self.state != "muted":
                        self._set_state("muted")
                    self._reopen_stream_event.wait(timeout=0.35)
                    continue
                with self._diag_lock:
                    self._mic_status = "closed (wake off)"
                self._ptt_event.wait(timeout=0.35)
                if self._stop_event.is_set() or self._muted:
                    continue
                if self._ptt_event.is_set():
                    self._ptt_event.clear()
                    try:
                        self._run_ptt_once(sd)
                    except Exception as exc:
                        self._last_error = f"Microphone error: {exc}"
                        with self._diag_lock:
                            self._mic_status = f"error: {exc}"
                        self._log("MIC", self._last_error)
                        self._set_state("idle")
                continue

            audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
            pre_roll: deque[np.ndarray] = deque(maxlen=PRE_ROLL_BLOCKS)  # ~2.05 s continuous pre-wake ring buffer

            try:
                stream_ctx, dev_name, capture_sr = self._open_input_stream(sd, audio_q)
                with stream_ctx:
                    with self._diag_lock:
                        self._mic_status = "ok (listening for wake word)"
                        self._mic_device_name = dev_name
                        self._last_error = None
                    self._log("MIC", f"Opened input stream: {dev_name} ({capture_sr} Hz)")
                    level_tick = 0
                    while not self._stop_event.is_set() and not self._muted and (self._wake_enabled or self._live_mode) and not self._reopen_stream_event.is_set():
                        if self._ptt_event.is_set():
                            self._ptt_event.clear()
                            is_followup = self._followup_listen_event.is_set()
                            is_conv_window = self._conv_window_event.is_set()
                            if is_followup:
                                self._followup_listen_event.clear()
                                pre_roll.clear()
                            self._conv_window_event.clear()
                            text = self._capture_and_transcribe(
                                audio_q,
                                pre_roll=None if is_followup else pre_roll,
                                drain_initial=is_followup,
                                play_wake_chime=not is_conv_window,
                                conv_window=is_conv_window,
                                source="followup" if (is_followup or is_conv_window) else "ptt",
                            )
                            self._dispatch_transcript(text)
                            if rec is not None:
                                rec.Reset()
                            continue

                        try:
                            chunk = audio_q.get(timeout=0.2)
                        except queue.Empty:
                            continue

                        if self._is_tts_active_or_recent(cooldown_sec=0.55):
                            pre_roll.clear()
                            if rec is not None:
                                rec.Reset()
                            continue

                        pre_roll.append(chunk)
                        stt_idle_limit = self._effective_stt_idle_unload_sec()
                        if self._stt is not None and (time.time() - self._last_stt_used) > stt_idle_limit:
                            with self._stt_load_lock:
                                if self._stt is not None and (time.time() - self._last_stt_used) > stt_idle_limit:
                                    self._stt = None
                                    gc.collect()
                                    self._log("STT", f"Unloaded Whisper model after {int(stt_idle_limit)}s idle.")

                        level_tick += 1
                        if level_tick % 2 == 0:
                            f32 = chunk.astype(np.float32) / 32768.0
                            rms = float(np.sqrt(np.mean(f32 ** 2)))
                            self._set_level(min(1.0, rms * 14.0))

                        if rec is not None and self.state in ("idle", "speaking"):
                            allow_barge = self.state == "speaking"
                            if rec.AcceptWaveform(chunk.tobytes()):
                                if self._check_wake_phrase(rec.Result(), is_partial=False):
                                    if allow_barge:
                                        self.interrupt_speaking()
                                    text = self._capture_and_transcribe(
                                        audio_q,
                                        pre_roll=pre_roll,
                                        drain_initial=False,
                                        strip_wake=True,
                                        play_wake_chime=True,
                                    )
                                    rec.Reset()
                                    self._dispatch_transcript(text)
            except Exception as exc:
                self._last_error = f"Microphone stream stopped: {exc}"
                with self._diag_lock:
                    self._mic_status = f"error: {exc}"
                self._log("MIC", self._last_error)
                self._set_state("idle")
                time.sleep(0.8)
