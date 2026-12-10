"""Offline neural TTS engine: Kokoro-82M ONNX (int8) -> Piper -> pyttsx3 fallback, lazy-loaded."""

from __future__ import annotations

import gc
import os
import pathlib
import queue
import re
import threading
import time
from typing import Any, Callable

import numpy as np
import psutil


def _process_rss_mb() -> float:
    try:
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    except Exception:
        return 0.0

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|]+")
_URL_RE = re.compile(r"https?://\S+")

# Canonical short phrases cached at startup in RAM (< 4 MB total) for near-instant TTFA
CANONICAL_ACKS: tuple[str, ...] = (
    "Done.",
    "Done, sir.",
    "At your service, sir.",
    "Right away, sir.",
    "Standing by, sir.",
    "Very well, sir.",
    "All systems operational, sir.",
    "Good morning, sir.",
    "Good afternoon, sir.",
    "Good evening, sir.",
    "Good night, sir.",
    "Goodbye, sir.",
    "Ready when you are, sir.",
    "Paused playback.",
    "Resuming playback.",
    "Timer set, sir.",
    "Cancelled, sir.",
    "Already open, sir.",
    "Not running, sir.",
    "Volume raised.",
    "Volume lowered.",
    "Muted.",
    "Skipped.",
)


def rate_to_kokoro_speed(rate: int) -> float:
    """Map WPM setting (default 175) to crisp Kokoro speed multiplier."""
    return round(max(0.85, min(1.45, 1.0 + (int(rate) - 150) * 0.0072)), 3)


def rate_to_piper_length_scale(rate: int) -> float:
    """Map WPM setting (default 175) to Piper duration scaling (<1.0 speaks faster)."""
    return round(max(0.68, min(1.25, 1.0 - (int(rate) - 145) * 0.006)), 3)


def sanitize_for_speech(text: str) -> str:
    """Make text natural and brief when spoken aloud (never read file paths or URLs)."""
    s = (text or "").strip()
    if s.startswith("[Read-only file data:"):
        # Only announce the file header, not raw file dump
        first_line = s.splitlines()[0]
        fname = first_line.replace("[Read-only file data:", "").rstrip("] ").strip()
        return f"Here are the contents of {fname} on your screen."
    s = _URL_RE.sub("the link on screen", s)
    s = _WIN_PATH_RE.sub(lambda m: pathlib.Path(m.group(0)).name or "that folder", s)
    s = re.sub(r"\s+", " ", s).strip()
    sentences = [x.strip() for x in _SENTENCE_SPLIT_RE.split(s) if x.strip()]
    if len(sentences) > 2:
        s = " ".join(sentences[:2])
    return s[:280]

KOKORO_PRESET_VOICES = [
    ("kokoro:bm_george", "Kokoro — George (Calm British Male)"),
    ("kokoro:bm_daniel", "Kokoro — Daniel (British Male)"),
    ("kokoro:bm_lewis", "Kokoro — Lewis (British Male)"),
    ("kokoro:bm_fable", "Kokoro — Fable (British Male)"),
    ("kokoro:bf_emma", "Kokoro — Emma (British Female)"),
    ("kokoro:am_michael", "Kokoro — Michael (US Male)"),
    ("kokoro:af_heart", "Kokoro — Heart (US Female)"),
]

PIPER_PRESET_VOICES = [
    ("piper:en_GB-alan-medium", "Piper — Alan (British Male Fallback)"),
]


class TtsEngine:
    """Synthesizes offline speech sentence-by-sentence with lazy loading and idle unload."""

    def __init__(
        self,
        root_dir: pathlib.Path,
        cfg: dict[str, Any],
        log_fn: Callable[[str, str], None] | None = None,
    ) -> None:
        self._root = root_dir
        self._cfg = cfg
        self._log = log_fn or (lambda _tag, _msg: None)
        self._kokoro = None
        self._piper = None
        self._last_used = 0.0
        self._interrupt_event = threading.Event()
        self._active_sapi_engine = None
        self._ack_cache: dict[tuple[str, float, str], tuple[np.ndarray, int]] = {}
        self._ack_cache_bytes = 0
        self._ack_cache_lock = threading.Lock()
        self._load_lock = threading.Lock()

    def update_config(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg

    def _kokoro_paths(self) -> tuple[pathlib.Path, pathlib.Path]:
        v = self._cfg.get("voice", {})
        base = self._root / str(v.get("kokoro_dir", "models/tts/kokoro"))
        return base / "kokoro-v1.0.int8.onnx", base / "voices-v1.0.bin"

    def _piper_paths(self) -> tuple[pathlib.Path, pathlib.Path]:
        v = self._cfg.get("voice", {})
        base = self._root / str(v.get("piper_dir", "models/tts/piper"))
        return base / "en_GB-alan-medium.onnx", base / "en_GB-alan-medium.onnx.json"

    def list_voices(self) -> list[dict[str, str]]:
        """List available Kokoro, Piper, and Windows SAPI5 voices."""
        voices: list[dict[str, str]] = []
        k_model, k_voices = self._kokoro_paths()
        if k_model.is_file() and k_voices.is_file():
            for vid, label in KOKORO_PRESET_VOICES:
                voices.append({"id": vid, "name": label})

        p_model, p_cfg = self._piper_paths()
        if p_model.is_file() and p_cfg.is_file():
            for vid, label in PIPER_PRESET_VOICES:
                voices.append({"id": vid, "name": label})

        # Add Windows SAPI5 voices (requires CoInitialize if called off main thread)
        coinit = False
        try:
            import pythoncom  # type: ignore
            import pyttsx3

            pythoncom.CoInitialize()
            coinit = True
            eng = pyttsx3.init()
            for v in eng.getProperty("voices") or []:
                voices.append({"id": f"sapi:{v.id}", "name": f"SAPI5 — {v.name}"})
            eng.stop()
            del eng
        except Exception as exc:
            self._log("TTS", f"SAPI5 voice enumeration failed: {exc}")
        finally:
            if coinit:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

        if not voices:
            voices.append({"id": "sapi:", "name": "System Default SAPI5"})
        return voices

    def _ensure_kokoro(self):
        if self._kokoro is not None:
            return self._kokoro
        with self._load_lock:
            if self._kokoro is not None:
                return self._kokoro
            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            model_p, voices_p = self._kokoro_paths()
            if not model_p.is_file() or not voices_p.is_file():
                raise FileNotFoundError(f"Kokoro files missing in {model_p.parent}")
            rss_before = _process_rss_mb()
            kokoro = Kokoro(str(model_p), str(voices_p))
            # Tune ONNX CPU thread pool for Ryzen 5600H (6 physical cores); do NOT use DirectML for int8 weights
            try:
                so = ort.SessionOptions()
                so.intra_op_num_threads = min(6, os.cpu_count() or 4)
                so.inter_op_num_threads = 1
                so.log_severity_level = 3
                kokoro.sess = ort.InferenceSession(
                    str(model_p),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
            except Exception as exc:
                self._log("TTS", f"Using default Kokoro ORT session ({exc})")
            self._kokoro = kokoro
            rss_after = _process_rss_mb()
            self._log(
                "TTS",
                f"Loaded Kokoro-82M int8 ONNX model (CPU 6-thread ORT, rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f}).",
            )
            return self._kokoro

    def _synth_kokoro_phrase(self, kokoro, text: str, voice_name: str, speed: float, lang: str) -> tuple[np.ndarray, int]:
        """Synthesize one phrase or serve straight from the in-memory Ack cache."""
        key = (text.strip().lower(), round(float(speed), 3), voice_name)
        with self._ack_cache_lock:
            hit = self._ack_cache.get(key)
        if hit is not None:
            return hit
        samples, sr = kokoro.create(text, voice=voice_name, speed=speed, lang=lang)
        arr = np.asarray(samples, dtype=np.float32)
        return arr, int(sr)

    def _synth_piper_phrase(
        self,
        piper_v,
        text: str,
        length_scale: float,
        syn_cfg: Any,
        voice_key: str,
        *,
        allow_cache: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Synthesize one Piper phrase or serve an exact match from the in-memory Ack cache."""
        if allow_cache:
            key = (text.strip().lower(), round(float(length_scale), 3), voice_key)
            with self._ack_cache_lock:
                hit = self._ack_cache.get(key)
            if hit is not None:
                return hit
        chunks = list(piper_v.synthesize(text, syn_config=syn_cfg))
        if not chunks:
            return np.zeros(0, dtype=np.float32), 22050
        sr = int(chunks[0].sample_rate)
        audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32, copy=False)
        return audio, sr

    def preload_acks(
        self,
        voice_name: str = "bm_george",
        rate: int = 175,
        stop_check: Callable[[], bool] | None = None,
        max_bytes: int = 5 * 1024 * 1024,
        voice_id: str = "",
    ) -> int:
        """Pre-synthesize canonical short acknowledgements in RAM (<= 5 MB) for the active voice."""
        stop_fn = stop_check or (lambda: False)
        active = (voice_id or "").strip()
        if active.startswith("piper:"):
            from piper_tts import SynthesisConfig

            length_scale = rate_to_piper_length_scale(rate)
            syn_cfg = SynthesisConfig(length_scale=length_scale)
            piper_v = self._ensure_piper()
            voice_key = active
            added = 0
            for phrase in CANONICAL_ACKS:
                if stop_fn():
                    break
                key = (phrase.strip().lower(), round(float(length_scale), 3), voice_key)
                with self._ack_cache_lock:
                    if key in self._ack_cache:
                        continue
                    if self._ack_cache_bytes >= max_bytes:
                        break
                arr, sr = self._synth_piper_phrase(
                    piper_v, phrase, length_scale, syn_cfg, voice_key, allow_cache=False
                )
                with self._ack_cache_lock:
                    if arr.size > 0 and key not in self._ack_cache and (self._ack_cache_bytes + arr.nbytes) <= max_bytes:
                        self._ack_cache[key] = (arr, int(sr))
                        self._ack_cache_bytes += int(arr.nbytes)
                        added += 1
            if added:
                self._log("TTS", f"Cached {added} canonical {voice_key} acks ({self._ack_cache_bytes // 1024} KB).")
            return added

        target_name = active.split(":", 1)[1] if active.startswith("kokoro:") else voice_name
        target_name = target_name or "bm_george"
        speed = rate_to_kokoro_speed(rate)
        lang = "en-gb" if target_name.startswith("b") else "en-us"
        kokoro = self._ensure_kokoro()
        added = 0
        for phrase in CANONICAL_ACKS:
            if stop_fn():
                break
            key = (phrase.strip().lower(), round(float(speed), 3), target_name)
            with self._ack_cache_lock:
                if key in self._ack_cache:
                    continue
                if self._ack_cache_bytes >= max_bytes:
                    break
            samples, sr = kokoro.create(phrase, voice=target_name, speed=speed, lang=lang)
            arr = np.asarray(samples, dtype=np.float32)
            with self._ack_cache_lock:
                if key not in self._ack_cache and (self._ack_cache_bytes + arr.nbytes) <= max_bytes:
                    self._ack_cache[key] = (arr, int(sr))
                    self._ack_cache_bytes += int(arr.nbytes)
                    added += 1
        if added:
            self._log("TTS", f"Cached {added} canonical {target_name} acks ({self._ack_cache_bytes // 1024} KB).")
        return added

    def _ensure_piper(self):
        if self._piper is not None:
            return self._piper
        with self._load_lock:
            if self._piper is not None:
                return self._piper
            from piper_tts import PiperVoice

            model_p, cfg_p = self._piper_paths()
            if not model_p.is_file() or not cfg_p.is_file():
                raise FileNotFoundError(f"Piper voice files missing in {model_p.parent}")
            rss_before = _process_rss_mb()
            self._piper = PiperVoice.load(str(model_p), str(cfg_p), use_cuda=False)
            rss_after = _process_rss_mb()
            self._log(
                "TTS",
                f"Loaded Piper voice en_GB-alan-medium (rss_before_mb={rss_before:.1f} rss_after_mb={rss_after:.1f}).",
            )
            return self._piper

    def unload_if_idle(self, idle_sec: float = 900.0) -> bool:
        """Free neural TTS models from RAM after inactivity."""
        with self._load_lock:
            if (self._kokoro is not None or self._piper is not None) and (
                time.time() - self._last_used > idle_sec
            ):
                self._kokoro = None
                self._piper = None
                gc.collect()
                self._log("TTS", f"Unloaded neural TTS models after {int(idle_sec)}s idle.")
                return True
        return False

    def force_unload(self) -> None:
        with self._load_lock:
            self._kokoro = None
            self._piper = None
            gc.collect()

    def stop_now(self) -> None:
        """Immediately interrupt active audio playback for barge-in."""
        self._interrupt_event.set()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        eng = self._active_sapi_engine
        if eng is not None:
            try:
                eng.stop()
            except Exception:
                pass

    @staticmethod
    def _play_audio(samples: np.ndarray, sample_rate: int, interrupt_evt: threading.Event | None = None) -> None:
        import sounddevice as sd

        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return
        if interrupt_evt is not None and interrupt_evt.is_set():
            return
        sd.play(arr, samplerate=int(sample_rate))
        if interrupt_evt is None:
            sd.wait()
            return
        # Poll interrupt flag in 40ms slices for instant barge-in
        dur = len(arr) / float(sample_rate)
        deadline = time.perf_counter() + dur + 0.05
        while time.perf_counter() < deadline:
            if interrupt_evt.is_set():
                sd.stop()
                return
            time.sleep(0.04)
        sd.wait()

    def _play_pipelined(
        self,
        sentences: list[str],
        synth_fn: Callable[[str], tuple[np.ndarray, int]],
        t0: float,
        stop_check: Callable[[], bool],
    ) -> int:
        """Render sentence N+1 in a worker thread while sentence N plays."""
        first_word_ms = 0
        if len(sentences) <= 1:
            for sent in sentences:
                if stop_check() or self._interrupt_event.is_set():
                    break
                samples, sr = synth_fn(sent)
                if samples.size == 0:
                    continue
                first_word_ms = int((time.perf_counter() - t0) * 1000)
                self._play_audio(samples, sr, self._interrupt_event)
            return first_word_ms

        ready_q: queue.Queue[tuple[np.ndarray, int] | BaseException | None] = queue.Queue(maxsize=2)

        def _producer() -> None:
            try:
                for sent in sentences:
                    if stop_check() or self._interrupt_event.is_set():
                        break
                    samples, sr = synth_fn(sent)
                    if stop_check() or self._interrupt_event.is_set():
                        break
                    if samples.size > 0:
                        ready_q.put((samples, sr))
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                ready_q.put(None)

        prod = threading.Thread(target=_producer, name="aide-tts-pipeline", daemon=True)
        prod.start()
        idx = 0
        while True:
            item = ready_q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            if stop_check() or self._interrupt_event.is_set():
                break
            samples, sr = item
            if idx == 0:
                first_word_ms = int((time.perf_counter() - t0) * 1000)
            idx += 1
            self._play_audio(samples, sr, self._interrupt_event)
        prod.join(timeout=1.0)
        return first_word_ms

    def _speak_kokoro(
        self,
        sentences: list[str],
        voice_name: str,
        t0: float,
        stop_check: Callable[[], bool],
        rate: int = 175,
    ) -> int:
        kokoro = self._ensure_kokoro()
        speed = rate_to_kokoro_speed(rate)
        lang = "en-gb" if voice_name.startswith("b") else "en-us"
        return self._play_pipelined(
            sentences,
            lambda sent: self._synth_kokoro_phrase(kokoro, sent, voice_name, speed, lang),
            t0,
            stop_check,
        )

    def _speak_piper(
        self,
        sentences: list[str],
        t0: float,
        stop_check: Callable[[], bool],
        rate: int = 175,
    ) -> int:
        from piper_tts import SynthesisConfig

        piper_v = self._ensure_piper()
        length_scale = rate_to_piper_length_scale(rate)
        syn_cfg = SynthesisConfig(length_scale=length_scale)
        exact_single = len(sentences) == 1
        return self._play_pipelined(
            sentences,
            lambda sent: self._synth_piper_phrase(
                piper_v,
                sent,
                length_scale,
                syn_cfg,
                "piper:en_GB-alan-medium",
                allow_cache=exact_single,
            ),
            t0,
            stop_check,
        )

    def _speak_pyttsx3(self, sentences: list[str], sapi_id: str, rate: int, t0: float, stop_check: Callable[[], bool]) -> int:
        import pyttsx3

        first_word_ms = 0
        eng = pyttsx3.init()
        self._active_sapi_engine = eng
        eng.setProperty("rate", int(rate))
        if sapi_id:
            try:
                eng.setProperty("voice", sapi_id)
            except Exception as exc:
                self._log("TTS", f"Failed selecting SAPI voice {sapi_id!r}: {exc}")
        try:
            for idx, sent in enumerate(sentences):
                if stop_check() or self._interrupt_event.is_set():
                    break
                if idx == 0:
                    first_word_ms = int((time.perf_counter() - t0) * 1000)
                eng.say(sent)
                eng.runAndWait()
        finally:
            self._active_sapi_engine = None
            try:
                eng.stop()
            except Exception:
                pass
            del eng
        return first_word_ms

    def speak(
        self,
        text: str,
        voice_id: str = "",
        rate: int = 175,
        stop_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Speak text sentence-by-sentence with Piper/Kokoro -> SAPI5 fallback chain."""
        self._interrupt_event.clear()
        stop_fn = stop_check or (lambda: False)
        spoken = sanitize_for_speech(text)
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(spoken) if s.strip()]
        if not sentences:
            sentences = [spoken]

        selected = (voice_id or "").strip() or "piper:en_GB-alan-medium"
        t0 = time.perf_counter()
        self._last_used = time.time()

        # Build fallback order according to selected voice prefix.
        # For longer replies (> 14 words), route directly to tuned fast Piper to avoid CPU synth lag.
        word_count = len(spoken.split())
        attempts: list[tuple[str, str]] = []
        if selected.startswith("kokoro:") and word_count <= 14:
            attempts = [
                ("kokoro", selected.split(":", 1)[1] or "bm_george"),
                ("piper", "en_GB-alan-medium"),
                ("sapi", ""),
            ]
        elif selected.startswith("kokoro:") or selected.startswith("piper:"):
            attempts = [
                ("piper", "en_GB-alan-medium"),
                ("sapi", ""),
            ]
        else:
            sapi_target = selected.split(":", 1)[1] if selected.startswith("sapi:") else selected
            attempts = [("sapi", sapi_target)]

        last_err = ""
        for backend, target_voice in attempts:
            try:
                if backend == "kokoro":
                    fw = self._speak_kokoro(sentences, target_voice, t0, stop_fn, rate=rate)
                elif backend == "piper":
                    fw = self._speak_piper(sentences, t0, stop_fn, rate=rate)
                else:
                    fw = self._speak_pyttsx3(sentences, target_voice, rate, t0, stop_fn)
                total_ms = int((time.perf_counter() - t0) * 1000)
                self._last_used = time.time()
                return {
                    "ok": True,
                    "engine": backend,
                    "voice": target_voice or selected,
                    "first_word_ms": fw,
                    "total_ms": total_ms,
                    "sentences": len(sentences),
                    "error": "",
                }
            except Exception as exc:
                last_err = f"{backend} failed: {exc}"
                self._log("TTS", last_err)

        return {
            "ok": False,
            "engine": "none",
            "voice": selected,
            "first_word_ms": 0,
            "total_ms": int((time.perf_counter() - t0) * 1000),
            "sentences": len(sentences),
            "error": last_err or "All TTS engines failed.",
        }

