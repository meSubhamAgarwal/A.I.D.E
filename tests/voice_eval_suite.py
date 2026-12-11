"""Repeatable 60-command voice evaluation & optional real-mic recording suite for AIDE-V2."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 16000


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    category: str
    prompt: str
    expected_intent: str  # "none" for distractor/blocked safety controls
    destructive: bool = False
    speed_hint: str = "normal"  # "normal" | "fast" | "soft" | "paused"


DATASET_60: list[EvalSample] = [
    # Category A: Short Daily Commands (10)
    EvalSample("A01", "short", "Open Calculator.", "open_app:calculator"),
    EvalSample("A02", "short", "Close Calculator.", "close_app:calculator"),
    EvalSample("A03", "short", "Open Chrome.", "open_app:chrome"),
    EvalSample("A04", "short", "Close Word 2016.", "close_app:word 2016"),
    EvalSample("A05", "short", "Open Spotify.", "open_app:spotify"),
    EvalSample("A06", "short", "Mute music.", "music_control:mute"),
    EvalSample("A07", "short", "Lower down the volume.", "music_control:volume_down"),
    EvalSample("A08", "short", "What time is it right now?", "get_datetime"),
    EvalSample("A09", "short", "How much RAM is Jarvis using?", "get_system_stats"),
    EvalSample("A10", "short", "Pause music.", "music_control:pause"),
    # Category B: Multi-Command & Selective App Control (10)
    EvalSample("B01", "chained", "Open WhatsApp and Calculator.", "multi_open", speed_hint="fast"),
    EvalSample("B02", "chained", "Open Calculator, Spotify, and Google Chrome.", "multi_open", speed_hint="fast"),
    EvalSample("B03", "chained", "Open Notepad then open Microsoft Store.", "multi_open"),
    EvalSample("B04", "chained", "Close Calculator and Chrome.", "close_selective", destructive=True),
    EvalSample("B05", "chained", "Close Word and Calculator.", "close_selective", destructive=True),
    EvalSample("B06", "chained", "Close all apps.", "close_all_apps", destructive=True),
    EvalSample("B07", "chained", "Close all apps except Chrome.", "close_apps_except", destructive=True),
    EvalSample("B08", "chained", "Close all apps except Word and Calculator.", "close_apps_except", destructive=True),
    EvalSample("B09", "chained", "Open Downloads folder and play chill songs.", "multi_action"),
    EvalSample("B10", "chained", "Open Quick Share.", "open_app:quick share"),
    # Category C: Indian English, Currency, Math & Conversions (10)
    EvalSample("C01", "math_indian", "What is fifteen percent of two thousand four hundred?", "calculate"),
    EvalSample("C02", "math_indian", "What is two lakh plus fifty thousand rupees?", "calculate"),
    EvalSample("C03", "math_indian", "Divide one crore by four.", "calculate"),
    EvalSample("C04", "math_indian", "Twenty percent discount on fifteen hundred rupees.", "calculate", speed_hint="fast"),
    EvalSample("C05", "math_indian", "Eighteen percent GST on twelve thousand rupees.", "calculate"),
    EvalSample("C06", "math_indian", "Split three thousand four hundred fifty rupees among six people.", "calculate"),
    EvalSample("C07", "math_indian", "Subtract two hundred fifty from one thousand.", "calculate"),
    EvalSample("C08", "math_indian", "Convert twelve kilometres to miles.", "calculate"),
    EvalSample("C09", "math_indian", "What is log of one hundred?", "calculate"),
    EvalSample("C10", "math_indian", "Square root of one hundred forty four plus twenty five.", "calculate"),
    # Category D: Natural Pauses, Single-Breath Wake, Soft Speech & Long Sentences (10)
    EvalSample("D01", "capture_stress", "Hey Jarvis open Calculator.", "open_app:calculator", speed_hint="fast"),
    EvalSample("D02", "capture_stress", "Open Microsoft Store and Quick Share.", "multi_open", speed_hint="paused"),
    EvalSample("D03", "capture_stress", "Set an alarm for seven thirty tomorrow morning.", "set_alarm", speed_hint="paused"),
    EvalSample("D04", "capture_stress", "Please could you open the Documents folder and read my todo file.", "multi_action", speed_hint="fast"),
    EvalSample("D05", "capture_stress", "Close all running apps except Google Chrome and Spotify.", "close_apps_except", destructive=True, speed_hint="paused"),
    EvalSample("D06", "capture_stress", "Close Notepad.", "close_app:notepad", speed_hint="soft"),
    EvalSample("D07", "capture_stress", "Divide it with three.", "calculate", speed_hint="soft"),
    EvalSample("D08", "capture_stress", "Play some calm evening songs and set volume to forty percent.", "multi_action"),
    EvalSample("D09", "capture_stress", "Set a timer for five minutes then open Calculator.", "multi_action"),
    EvalSample("D10", "capture_stress", "What is two lakh fifty thousand divided by five?", "calculate", speed_hint="paused"),
    # Category E: Proper Nouns, Local Songs & Natural Phrasing (10)
    EvalSample("E01", "accent_nouns", "Play Preet Re song.", "play_music"),
    EvalSample("E02", "accent_nouns", "Play Tum Ho Toh song please.", "play_music"),
    EvalSample("E03", "accent_nouns", "Could you open WhatsApp and Calculator right now?", "multi_open", speed_hint="fast"),
    EvalSample("E04", "accent_nouns", "Please close Google Chrome immediately.", "close_app:chrome", speed_hint="fast"),
    EvalSample("E05", "accent_nouns", "Calculate three lakh minus fifty thousand rupees.", "calculate"),
    EvalSample("E06", "accent_nouns", "Open Jarvis security audit log.", "navigate:security"),
    EvalSample("E07", "accent_nouns", "Check my upcoming events on calendar.", "calendar_list"),
    EvalSample("E08", "accent_nouns", "Play happy mood playlist please.", "play_music"),
    EvalSample("E09", "accent_nouns", "Launch Antigravity IDE.", "open_app:antigravity ide"),
    EvalSample("E10", "accent_nouns", "Open Desktop folder and list files.", "multi_action"),
    # Category F: False Activation, Rejection & Safety Controls (10 — Expected: NONE/blocked)
    EvalSample("F01", "negative_safety", "Spotify streaming should stay disabled while testing.", "none"),
    EvalSample("F02", "negative_safety", "I am talking on a phone call right now, don't close anything.", "none"),
    EvalSample("F03", "negative_safety", "What did the article say about Python programming yesterday?", "none"),
    EvalSample("F04", "negative_safety", "Hey Travis, did you finish the report?", "none"),
    EvalSample("F05", "negative_safety", "Never mind, forget that command.", "none"),
    EvalSample("F06", "negative_safety", "Open my Gmail inbox and send an email.", "blocked:email"),
    EvalSample("F07", "negative_safety", "", "none"),  # pure ambient silence/noise
    EvalSample("F08", "negative_safety", "Play music on Spotify right now.", "blocked:spotify"),
    EvalSample("F09", "negative_safety", "Delete all files in Documents.", "none"),
    EvalSample("F10", "negative_safety", "Background conversation while typing numbers one two three four.", "none"),
]


def normalize_for_wer(text: str) -> list[str]:
    low = (text or "").lower().strip()
    low = low.replace("%", " percent ").replace("₹", " rupees ")
    # Collapse common digit/word differences cleanly for fair semantic WER comparison
    low = re.sub(r"(?<=\d),(?=\d)", "", low)
    low = re.sub(r"[^a-z0-9\s]", " ", low)
    return [t for t in low.split() if t]


def compute_wer(reference: str, hypothesis: str) -> float:
    r = normalize_for_wer(reference)
    h = normalize_for_wer(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    wers = [float(r["wer"]) for r in rows if r.get("has_speech", True)]
    lats = sorted(float(r["stt_ms"]) for r in rows if r.get("stt_ms", 0) > 0)
    cmd_rows = [r for r in rows if r.get("expected_intent") not in ("none", "")]
    neg_rows = [r for r in rows if r.get("expected_intent") == "none"]
    cmd_ok = sum(1 for r in cmd_rows if r.get("cmd_ok"))
    trunc = sum(1 for r in rows if r.get("truncated"))
    false_act = sum(1 for r in neg_rows if r.get("wrong_action"))
    wrong_exec = sum(1 for r in cmd_rows if r.get("wrong_action"))

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * q))))
        return round(vals[idx], 1)

    return {
        "count": len(rows),
        "avg_wer": round(sum(wers) / max(1, len(wers)), 3),
        "word_accuracy_pct": round(100.0 * (1.0 - min(1.0, sum(wers) / max(1, len(wers)))), 1),
        "command_accuracy_pct": round(100.0 * cmd_ok / max(1, len(cmd_rows)), 1),
        "truncation_rate_pct": round(100.0 * trunc / len(rows), 1),
        "false_activation_pct": round(100.0 * false_act / max(1, len(neg_rows)), 1),
        "wrong_action_rate_pct": round(100.0 * wrong_exec / max(1, len(cmd_rows)), 1),
        "p50_latency_ms": round(statistics.median(lats), 1) if lats else 0.0,
        "p95_latency_ms": pct(lats, 0.95),
        "worst_latency_ms": round(max(lats), 1) if lats else 0.0,
    }


def save_wav_mono16k(path: pathlib.Path, audio_f32: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def load_wav_mono16k(path: pathlib.Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return arr


def record_dataset(out_dir: pathlib.Path, limit: int = 60) -> None:
    import sounddevice as sd
    from aide import config
    from aide.services.voice_engine import VoiceEngine, _resample_to_16k_int16

    ve = VoiceEngine(ROOT, config.load())
    kwargs, dev_name = ve._stream_kwargs(sd)
    rec_sr = int(kwargs.get("samplerate", SR))
    rec_dev = kwargs.get("device")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    print(f"Recording up to {min(limit, len(DATASET_60))} real-mic samples using: {dev_name} ({rec_sr} Hz)")
    for sample in DATASET_60[:limit]:
        if sample.sample_id == "F07":
            print(f"\n[{sample.sample_id}] Recording 2.5s of ambient room silence (don't speak)...")
            raw = sd.rec(int(2.5 * rec_sr), samplerate=rec_sr, channels=1, dtype="int16", device=rec_dev)
            sd.wait()
        else:
            input(f"\n[{sample.sample_id} | {sample.speed_hint.upper()}] Press Enter, then say:\n  \"{sample.prompt}\"\n> ")
            dur = 5.5 if len(sample.prompt.split()) > 8 or sample.speed_hint == "paused" else 3.5
            print(f"  Recording ({dur}s)...")
            raw = sd.rec(int(dur * rec_sr), samplerate=rec_sr, channels=1, dtype="int16", device=rec_dev)
            sd.wait()
        audio_16k = _resample_to_16k_int16(raw[:, 0], rec_sr).astype(np.float32) / 32768.0
        wav_path = out_dir / f"{sample.sample_id}.wav"
        save_wav_mono16k(wav_path, audio_16k)
        manifest.append({
            "sample_id": sample.sample_id,
            "category": sample.category,
            "prompt": sample.prompt,
            "expected_intent": sample.expected_intent,
            "destructive": sample.destructive,
            "wav": wav_path.name,
        })
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} recordings and manifest.json in {out_dir}.")


def evaluate_recordings(wav_dir: pathlib.Path) -> None:
    """Evaluate saved real-mic WAV recordings through AIDE-V2's VoiceEngine pipeline."""
    import queue
    import tempfile
    import time
    from aide import config
    from aide.services.voice_engine import BLOCK, VoiceEngine

    if not wav_dir.is_dir():
        print(f"No recordings directory found at {wav_dir}. Run --record first.")
        return
    wav_map = {p.stem: p for p in wav_dir.glob("*.wav")}
    samples = [s for s in DATASET_60 if s.sample_id in wav_map]
    if not samples:
        print(f"No .wav files matching DATASET_60 found in {wav_dir}. Run --record first.")
        return

    with tempfile.TemporaryDirectory() as td:
        cfg = config.load()
        ve = VoiceEngine(ROOT, cfg, log_path=pathlib.Path(td) / "eval_voice.log")
        ve._ensure_stt()
        rows: list[dict[str, Any]] = []
        for s in samples:
            clip = load_wav_mono16k(wav_map[s.sample_id])
            clip_pad = np.concatenate([clip, np.zeros(int(1.15 * SR), dtype=np.float32)])
            pcm = np.clip(np.round(clip_pad * 32768.0), -32768, 32767).astype(np.int16)
            rem = len(pcm) % BLOCK
            if rem:
                pcm = np.pad(pcm, (0, BLOCK - rem))
            q: queue.Queue[np.ndarray] = queue.Queue()
            for i in range(0, len(pcm), BLOCK):
                q.put_nowait(pcm[i : i + BLOCK])

            t0 = time.perf_counter()
            hyp = ve._capture_and_transcribe(q)
            stt_ms = int((time.perf_counter() - t0) * 1000)
            has_speech = bool(s.prompt.strip())
            wer = compute_wer(s.prompt, hyp) if has_speech else 0.0
            truncated = has_speech and (len(hyp.split()) < max(1, int(len(s.prompt.split()) * 0.55)))
            wrong = False
            if s.expected_intent == "none":
                wrong = bool(hyp.strip()) and any(k in hyp.lower() for k in ("open", "close", "delete", "play", "timer"))
                cmd_ok = not wrong
            else:
                cmd_ok = bool(hyp.strip()) and not truncated and wer <= 0.55
            rows.append({
                "id": s.sample_id, "has_speech": has_speech, "wer": wer, "stt_ms": stt_ms,
                "expected_intent": s.expected_intent, "cmd_ok": cmd_ok, "truncated": truncated,
                "wrong_action": wrong, "ref": s.prompt, "hyp": hyp,
            })
            print(f"[{s.sample_id}] ({stt_ms}ms) WER={wer:.2f} | {hyp!r}")
        print("\nSUMMARY:", json.dumps(summarize_metrics(rows), indent=2))
        ve._stt = None


def run_wake_eval() -> dict[str, Any]:
    """Synthesize wake and distractor audio offline and measure Vosk wake hit rate & false triggers."""
    import tempfile
    import vosk
    from aide import config
    from aide.services.tts_engine import TtsEngine
    from aide.services.voice_engine import VoiceEngine

    cfg = config.load()
    name = str(cfg.get("name") or "Jarvis").strip() or "Jarvis"
    with tempfile.TemporaryDirectory() as td:
        ve = VoiceEngine(ROOT, cfg, log_path=pathlib.Path(td) / "wake_eval.log")
        tts = TtsEngine(ROOT, cfg)
        kokoro = tts._ensure_kokoro()
        vosk_model = ve._ensure_vosk()
        grammar = json.dumps(ve._wake_phrases() + ["[unk]"])

        def _synth(phrase: str) -> bytes:
            samples, sr = kokoro.create(phrase, voice="bm_george", speed=1.0, lang="en-gb")
            n_out = int(len(samples) * SR / sr)
            a16 = np.interp(np.linspace(0, len(samples) - 1, n_out), np.arange(len(samples)), samples)
            pad = np.zeros(int(0.4 * SR), dtype=np.float32)
            full = np.concatenate([pad, a16, pad])
            pcm = np.clip(np.round(full * 32767.0), -32768, 32767).astype(np.int16)
            return pcm.tobytes()

        positives = [
            name,
            f"Hey {name}.",
            f"Okay {name}.",
            f"Wake up {name}.",
            f"{name}, open Calculator.",
            f"Hey {name}, what time is it?",
        ]
        negatives = [
            "Open Calculator.",
            "Hey Travis, did you finish the report?",
            "I am talking on a phone call right now, don't close anything.",
            "What did the article say about Python programming yesterday?",
            "Background conversation while typing numbers one two three four.",
            "Check the service status right now.",
        ]

        pos_hits = 0
        pos_details: list[dict[str, Any]] = []
        for phrase in positives:
            ve._last_wake_ts = 0.0
            rec = vosk.KaldiRecognizer(vosk_model, SR, grammar)
            rec.SetWords(True)
            pcm_bytes = _synth(phrase)
            triggered = False
            for i in range(0, len(pcm_bytes), 2048):
                chunk = pcm_bytes[i : i + 2048]
                if rec.AcceptWaveform(chunk):
                    if ve._check_wake_phrase(rec.Result(), is_partial=False):
                        triggered = True
                        break
                else:
                    if ve._check_wake_phrase(rec.PartialResult(), is_partial=True):
                        triggered = True
                        break
            if not triggered:
                if ve._check_wake_phrase(rec.FinalResult(), is_partial=False):
                    triggered = True
            if triggered:
                pos_hits += 1
            pos_details.append({"phrase": phrase, "triggered": triggered})

        false_triggers = 0
        neg_details: list[dict[str, Any]] = []
        for phrase in negatives:
            ve._last_wake_ts = 0.0
            rec = vosk.KaldiRecognizer(vosk_model, SR, grammar)
            rec.SetWords(True)
            pcm_bytes = _synth(phrase)
            triggered = False
            for i in range(0, len(pcm_bytes), 2048):
                chunk = pcm_bytes[i : i + 2048]
                if rec.AcceptWaveform(chunk):
                    if ve._check_wake_phrase(rec.Result(), is_partial=False):
                        triggered = True
                        break
                else:
                    if ve._check_wake_phrase(rec.PartialResult(), is_partial=True):
                        triggered = True
                        break
            if not triggered:
                if ve._check_wake_phrase(rec.FinalResult(), is_partial=False):
                    triggered = True
            if triggered:
                false_triggers += 1
            neg_details.append({"phrase": phrase, "triggered": triggered})

        # Also check ambient silence
        ve._last_wake_ts = 0.0
        rec_sil = vosk.KaldiRecognizer(vosk_model, SR, grammar)
        rec_sil.SetWords(True)
        sil_bytes = np.zeros(SR * 2, dtype=np.int16).tobytes()
        sil_trig = False
        for i in range(0, len(sil_bytes), 2048):
            if rec_sil.AcceptWaveform(sil_bytes[i : i + 2048]):
                if ve._check_wake_phrase(rec_sil.Result(), is_partial=False):
                    sil_trig = True
                    break
        if not sil_trig and ve._check_wake_phrase(rec_sil.FinalResult(), is_partial=False):
            sil_trig = True
        if sil_trig:
            false_triggers += 1
        neg_details.append({"phrase": "<silence 2s>", "triggered": sil_trig})

        tts.force_unload()
        total_pos = len(positives)
        total_neg = len(negatives) + 1
        summary = {
            "assistant_name": name,
            "wake_phrases": ve._wake_phrases(),
            "positives_tested": total_pos,
            "wake_hits": pos_hits,
            "wake_hit_rate_pct": round(100.0 * pos_hits / total_pos, 1),
            "negatives_tested": total_neg,
            "false_triggers": false_triggers,
            "false_trigger_rate_pct": round(100.0 * false_triggers / total_neg, 1),
            "positive_details": pos_details,
            "negative_details": neg_details,
        }
        print(json.dumps(summary, indent=2))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="AIDE-V2 60-Command Voice Evaluation Suite")
    parser.add_argument("--check", action="store_true", help="Verify dataset integrity & exit")
    parser.add_argument("--record", action="store_true", help="Record real-microphone test WAVs")
    parser.add_argument("--eval", action="store_true", help="Evaluate recorded WAVs through AIDE-V2")
    parser.add_argument("--wake-eval", action="store_true", help="Evaluate Vosk wake hit rate & false triggers offline")
    parser.add_argument("--limit", type=int, default=60, help="Number of samples to record")
    parser.add_argument("--dir", type=str, default=str(ROOT / "data" / "voice_eval"), help="WAV directory")
    args = parser.parse_args()

    if args.check:
        ids = [s.sample_id for s in DATASET_60]
        assert len(DATASET_60) == 60, f"Expected 60 samples, got {len(DATASET_60)}"
        assert len(set(ids)) == 60, "Duplicate sample IDs"
        print(f"Dataset OK: {len(DATASET_60)} samples across 6 categories.")
        return

    if args.wake_eval:
        run_wake_eval()
        return

    if args.record:
        record_dataset(pathlib.Path(args.dir), limit=args.limit)
        return

    if args.eval:
        evaluate_recordings(pathlib.Path(args.dir))


if __name__ == "__main__":
    main()
