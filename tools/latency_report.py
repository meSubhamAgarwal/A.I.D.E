"""Parse AIDE/ORA voice.log (and rotated backups) and print stage latency stats.

Usage:
    python tools/latency_report.py
    python tools/latency_report.py --log data/voice.log
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import re
import statistics
import sys
from typing import Any

_LOG_LINE_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3}|\d{2}:\d{2}:\d{2})\]\s+\[(\w+)\]\s+(.*)$")


def _parse_ts_ms(ts_str: str) -> int | None:
    try:
        if len(ts_str) > 10:
            dt = datetime.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
            return int(dt.timestamp() * 1000)
        h, m, s = map(int, ts_str.split(":"))
        return (h * 3600 + m * 60 + s) * 1000
    except Exception:
        return None


def _kv_map(msg: str) -> dict[str, str]:
    return {k: v for k, v in re.findall(r"\b([a-z_]+)=([^\s]+)", msg)}


def _calc_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "median": None, "p90": None, "max": None}
    sv = sorted(vals)
    p90_idx = min(len(sv) - 1, int(0.9 * (len(sv) - 1)))
    return {
        "count": len(sv),
        "median": round(statistics.median(sv), 1),
        "p90": round(sv[p90_idx], 1),
        "max": round(sv[-1], 1),
    }


def load_log_lines(log_path: pathlib.Path) -> list[str]:
    paths: list[pathlib.Path] = []
    for i in range(3, 0, -1):
        p = pathlib.Path(f"{log_path}.{i}")
        if p.is_file():
            paths.append(p)
    if log_path.is_file():
        paths.append(log_path)
    lines: list[str] = []
    for p in paths:
        lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines())
    return lines


def analyze_voice_log(lines: list[str]) -> dict[str, Any]:
    stages: dict[str, list[float]] = {
        "capture_speech_ms": [],
        "capture_trailing_silence_ms": [],
        "capture_total_ms": [],
        "stt_model_load_ms": [],
        "stt_cold_ms": [],
        "stt_warm_ms": [],
        "stt_audio_ms": [],
        "brain_handled_ms": [],
        "brain_reply_words": [],
        "tts_enqueue_depth": [],
        "tts_queue_wait_ms": [],
        "tts_first_audio_ms": [],
        "tts_total_ms": [],
        "e2e_capture_end_to_first_audio_ms": [],
        "e2e_capture_start_to_first_audio_ms": [],
    }
    by_tts_engine: dict[str, list[float]] = {}
    sources: dict[str, int] = {}

    cap_start_ts: int | None = None
    cap_end_ts: int | None = None
    stt_is_cold = True
    has_new_stt = any("transcribe_end" in x for x in lines)

    for ln in lines:
        m = _LOG_LINE_RE.match(ln)
        if not m:
            continue
        ts_str, tag, msg = m.groups()
        ts_ms = _parse_ts_ms(ts_str)
        kv = _kv_map(msg)

        if tag == "CAPTURE":
            if msg.startswith("start"):
                src = kv.get("source", "unknown")
                sources[src] = sources.get(src, 0) + 1
                cap_start_ts = ts_ms
                cap_end_ts = None
            elif msg.startswith("end"):
                if "status=timeout" not in msg:
                    cap_end_ts = ts_ms
                if "speech_ms" in kv:
                    stages["capture_speech_ms"].append(float(kv["speech_ms"]))
                if "trailing_silence_ms" in kv:
                    stages["capture_trailing_silence_ms"].append(float(kv["trailing_silence_ms"]))
                if "total_ms" in kv:
                    stages["capture_total_ms"].append(float(kv["total_ms"]))

        elif tag == "STT":
            if msg.startswith("model_load") and "load_ms" in kv:
                stages["stt_model_load_ms"].append(float(kv["load_ms"]))
                stt_is_cold = True
            elif "Loaded faster-whisper" in msg:
                lm = re.search(r"in (\d+)ms", msg)
                if lm:
                    stages["stt_model_load_ms"].append(float(lm.group(1)))
                stt_is_cold = True
            elif "Unloaded Whisper" in msg:
                stt_is_cold = True
            elif msg.startswith("transcribe_end") and "elapsed_ms" in kv:
                el = float(kv["elapsed_ms"])
                is_c = kv.get("cold") == "1"
                (stages["stt_cold_ms"] if is_c else stages["stt_warm_ms"]).append(el)
                stt_is_cold = False
                if "audio_ms" in kv:
                    stages["stt_audio_ms"].append(float(kv["audio_ms"]))
            elif msg.startswith("Transcribed") and not has_new_stt:
                # Legacy format fallback when transcribe_end wasn't logged
                mm = re.search(r"in (\d+)ms:", msg)
                if mm:
                    (stages["stt_cold_ms"] if stt_is_cold else stages["stt_warm_ms"]).append(float(mm.group(1)))
                    stt_is_cold = False

        elif tag == "BRAIN":
            if "handled_ms" in kv:
                stages["brain_handled_ms"].append(float(kv["handled_ms"]))
            if "reply_words" in kv:
                stages["brain_reply_words"].append(float(kv["reply_words"]))

        elif tag == "TTS":
            if msg.startswith("enqueue") and "q_depth" in kv:
                stages["tts_enqueue_depth"].append(float(kv["q_depth"]))
            elif msg.startswith("synth_start") and "queue_wait_ms" in kv:
                stages["tts_queue_wait_ms"].append(float(kv["queue_wait_ms"]))
            elif msg.startswith("first_audio"):
                eng = kv.get("engine", "unknown")
                if "first_audio_ms" in kv:
                    fw = float(kv["first_audio_ms"])
                    stages["tts_first_audio_ms"].append(fw)
                    by_tts_engine.setdefault(eng, []).append(fw)
                    if ts_ms is not None and cap_end_ts is not None:
                        # first_audio log is emitted after utterance playback ends; estimate first_audio wall time via synth_start + fw
                        pass
                if "total_ms" in kv:
                    stages["tts_total_ms"].append(float(kv["total_ms"]))
                if ts_ms is not None and "total_ms" in kv and "first_audio_ms" in kv:
                    playback_ms = max(0.0, float(kv["total_ms"]) - float(kv["first_audio_ms"]))
                    first_audio_wall_ts = ts_ms - playback_ms
                    if cap_end_ts is not None and 0 <= (first_audio_wall_ts - cap_end_ts) <= 60_000:
                        stages["e2e_capture_end_to_first_audio_ms"].append(round(first_audio_wall_ts - cap_end_ts, 1))
                    if cap_start_ts is not None and 0 <= (first_audio_wall_ts - cap_start_ts) <= 90_000:
                        stages["e2e_capture_start_to_first_audio_ms"].append(round(first_audio_wall_ts - cap_start_ts, 1))
                cap_start_ts = None
                cap_end_ts = None

    return {
        "sources": sources,
        "stages": {k: _calc_stats(v) for k, v in stages.items()},
        "tts_first_audio_by_engine": {k: _calc_stats(v) for k, v in sorted(by_tts_engine.items())},
    }


def print_report(summary: dict[str, Any]) -> None:
    if summary["sources"]:
        print("Capture sources:", summary["sources"])
    print(f"\n{'Stage':<38} | {'Count':>5} | {'Median':>9} | {'p90':>9} | {'Max':>9}")
    print("-" * 80)
    for name, st in summary["stages"].items():
        if st["count"] == 0:
            continue
        print(f"{name:<38} | {st['count']:>5} | {st['median']:>9} | {st['p90']:>9} | {st['max']:>9}")
    if summary["tts_first_audio_by_engine"]:
        print(f"\n{'TTS Engine (first_audio_ms)':<38} | {'Count':>5} | {'Median':>9} | {'p90':>9} | {'Max':>9}")
        print("-" * 80)
        for eng, st in summary["tts_first_audio_by_engine"].items():
            print(f"{eng:<38} | {st['count']:>5} | {st['median']:>9} | {st['p90']:>9} | {st['max']:>9}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze AIDE voice.log stage latencies.")
    parser.add_argument(
        "--log",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1] / "data" / "voice.log",
        help="Path to voice.log",
    )
    args = parser.parse_args()
    if not args.log.is_file():
        print(f"Log file not found: {args.log}", file=sys.stderr)
        return 1
    lines = load_log_lines(args.log)
    summary = analyze_voice_log(lines)
    print_report(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
