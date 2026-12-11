# AIDE / Jarvis Architecture Guide

This document provides a complete technical map of the **AIDE / Jarvis** codebase (`aide/`, `tests/`, `tools/`, `_audit/`) so engineers and AI reviewers can understand the full design without guessing. Assistive branding is configured in one place (`name = "Jarvis"` in `config.toml`).

---

## 1. High-Level System Overview

AIDE runs as a single local desktop process (`python -m aide` -> `aide/__main__.py` -> `aide/app.py`):
- **Frontend UI:** Local `pywebview` (Edge WebView2) window served from an in-process loopback HTTP server (`127.0.0.1:<ephemeral_port>`) with a strict Content-Security-Policy (`default-src 'self'`).
- **IPC Bridge:** `AideBridge` (`aide/app.py`) exposes validated methods to `aide/ui/app.js`, serialized cleanly with a re-entrant Brain lock and background worker threads.
- **Persistence:**
  - **Explicit Precedence:** `data/settings.json` > `config.toml` (+ `config.yaml` paths) > built-in `DEFAULTS` (`aide/config.py`), exposed read-only via `AideBridge.get_effective_config()`.
  - Static defaults: `config.toml` (`cloud.model = "gemini-3.8-flash"`, blank falls back to `DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"`); personal folder/model paths: `config.yaml` (gitignored; template in `config.example.yaml`)
  - Runtime UI toggles: `data/settings.json`
  - SQLite database (`data/aide.db`): audit log (`audit_events`), alarms/timers, calendar events, and daily Cloud Brain quota counter.
  - Sensitive API keys & credentials: `.env` (`GEMINI_API_KEY`, `GROQ_API_KEY`, `AIDE_EMAIL_ADDRESS`, `AIDE_EMAIL_PASSWORD`; template in `.env.example`) with Windows Credential Manager fallback (`aide/security/secrets.py`)

---

## 2. Hybrid 3-Tier Request Routing (`aide/brain.py`)

Every typed or spoken user utterance flows through `Brain.handle_text(text)` under a single re-entrant lock:

1. **Pre-processing & Context Resolution**
   - `ContextMemory` (`aide/services/context_memory.py`) stores the last 8 turns and active entity slots (`last_app`, `last_folder`, `last_file`, `last_saved_path`, `last_track`, `last_math_value`) in RAM only.
   - Resolves pronouns (`"open it"`, `"close that app"`, `"rename that file"`) and handles pending confirmation state (`confirm_open_google_calendar`, etc.).
   - Handles **Live Mode** toggles (`"start live mode"`, `"stop live mode"`, `"exit live mode"`).
2. **Tier 0 — Deterministic Local NLU & Actions**
   - Compound task chains (e.g. `"open calculator and notepad"`) are split safely and routed per segment.
   - `NLU` (`aide/services/nlu.py`) + `ToolRegistry` (`aide/services/tool_registry.py`) dispatch directly to local handlers:
     - **Apps:** `AppIndex` + `AppControl` (Start Menu `.lnk` shortcuts + safe built-ins, `shell=False`).
     - **Files & Documents:** `SystemActions` + `PathGuard` (`open_folder`, `list_files`, `read_file`, `save_document`, `rename_file`, including saving the latest Cloud Brain draft/plan directly to Desktop/Documents).
     - **Alarms, Timers & Calendar:** `SchedulerService` (with tray notifications/chimes) and `CalendarStore` (SQLite + `.ics` import/export).
     - **Local Music:** `MusicLibrary` (`~/Music` mood folders, loopback HTTP range streaming).
     - **Math & Status:** `MathSkill` (safe AST evaluator) and `stats.py` (CPU/RAM/battery/disk).
3. **Tier 1 — Instant Local Conversational Replies & Optional Ollama**
   - `CommsEngine` (`aide/services/comms.py`) handles greetings, wake calls, presence checks, thanks, farewells, and concise `"sir"`-register formatting with zero LLM latency.
   - Optional local Ollama client (`http://localhost:11434`, `llama3.2:3b`) runs when `[llm] enabled = true` (off by default to keep RAM low on 6 GB hosts).
4. **Tier 2 — Async Cloud Brain v1 (`aide/services/cloud_brain.py`)**
   - Triggered when Tier 0/1 does not handle the query and `[cloud] enabled = true` + `offline_mode = false` + API key present.
   - **Non-blocking execution:** Submits work to a background thread (`CloudBrainCoordinator.submit`) with a unique request ID and cancellation event so new user input cancels stale requests cleanly.
   - **Opt-in Live Data (`aide/services/live_data.py`):** If `[cloud] live_web_enabled = true` and the utterance matches weather, trending music charts, or public web lookup patterns, fetches compact read-only snippets from `LIVE_DATA_HOSTS` via `NetworkGuard.allow_request_host(...)` before calling the LLM.
   - **Persona & Structured Output:** Uses `build_system_prompt_from_cfg` (`aide/services/persona.py`) and enforces JSON output (`{"spoken": "...", "blocks": [...]}`) validated + repaired once if needed via `generate_validated_cloud_response` (`aide/services/cloud_schema.py`).
   - **Auto-Save & Results UI:** If the request included an explicit save destination (e.g. `"plan a trip and save it to desktop"`), `AideBridge._on_cloud_result` formats `blocks` via `format_cloud_result_as_document` and writes safely via `PathGuard.write_document_safe`. Structured blocks render in the Home Results drawer and **Results** view (`aide/ui/results.js`).

---

## 3. Voice & Audio Pipeline (`aide/services/voice_engine.py`, `aide/services/tts_engine.py`)

- **Wake Word Detection:** Continuous `sounddevice.InputStream` (resampled from native device rate to 16 kHz) feeding Vosk (`vosk-model-small-en-us-0.15`) with a constrained wake phrase grammar (configured in `config.toml`) and an `onset_ring` pre-roll buffer so words spoken immediately after the wake phrase are not clipped.
- **Echo Suppression:** Suppresses wake false triggers while TTS audio is playing on speakers.
- **STT (`faster-whisper`):** Lazy-loaded under a serialization lock; defaults to `small` with `stt_device = "auto"` (uses GTX 1650 CUDA `int8_float16` when available via bundled `nvidia-*-cu12` DLLs, falling back to CPU `int8`), and auto-unloads after idle timeout (`stt_idle_unload_sec`).
- **TTS (`TTSEngine`):** Kokoro-82M ONNX (`kokoro:bm_george`) with startup RAM-cached `CANONICAL_ACKS` (`< 4 MB`) -> sentence-pipelined Piper TTS -> `pyttsx3` fallback, bounded queue (16), and idle unload.
- **Jarvis Live Mode:** When enabled (`set_live_mode(True)`), keeps a continuous turn-by-turn conversation loop open after each reply with calmer mid-sentence pause tolerance (`live_mode_silence_sec = 2.2s`, `live_mode_max_sec = 45s`, `live_mode_wait_sec = 25s`) until the user says `"stop live mode"` or `"goodbye"`.

---

## 4. Security & Isolation Architecture (`aide/security/`)

- `network_guard.py`: Monkey-patches Python `socket` (`connect`, `connect_ex`, `create_connection`, `getaddrinfo`). Blocks all external traffic by default; opens temporary per-request `allow_request_host(host)` scopes on port `443` only while an authorized Cloud Brain or `LIVE_DATA_HOSTS` request is in flight (plus Map tiles when Map view + tiles toggle + online are all active).
- `path_safety.py`: Enforces `allowed_roots` (configured in `config.yaml`), rejects `..`, UNC, ADS (`:`), null bytes, sensitive system/dot folders, and NTFS junctions/symlinks (`lstat` reparse-point walk on every path component). Supports bounded reads (64 KB) and bounded writes/renames (`256 KB`, `{.txt, .md, .html, .csv, .ics}`).
- `secrets.py`: Reads `.env` / environment variables first with Windows Credential Manager (`keyring`) fallback.
- `audit.py`: Thread-safe SQLite logger for every command, file access, tool call, Cloud quota event, and network allow/block decision.

---

## 5. UI Architecture (`aide/ui/`)

- `index.html` + `styles.css`: Dark glass layout with sidebar views (`Home`, `Tasks`, `Calendar`, `Alarms`, `Music`, `Map`, `Files`, `Voice Test`, `Security`, `Settings`).
- `brain_canvas.js`: 30 fps HTML5 Canvas 2D neural orb animation driven by live voice/thinking state.
- `results.js`: Reusable block renderer registry (`text`, `table`, `chart`) building DOM + inline SVG bar/line/pie charts strictly with `createElement`/`createElementNS`/`textContent`.
- `app.js`: Polls/subscribes to `AideBridge` state, renders chat turns, Results drawer, modals, Voice Diagnostics, Security Audit filter, and Settings controls.
- `vendor/leaflet/`: Local Leaflet 1.9.4 assets (no external CDN dependencies).

---

## 6. Testing & Diagnostics (`tests/`, `tools/`, `_audit/`)

- **Automated Tests (`pytest`):** 116 tests across `tests/test_phase_*.py`, `tests/test_security_phase_d.py`, `tests/test_comms_engine.py`, `tests/test_voice_v2.py`, `tests/test_perf_fixes.py`, and `tests/test_cloud_brain.py`.
- **Voice Benchmarking & Profiling:** `tools/latency_report.py` parses `data/voice.log` millisecond stage timings; `tests/voice_eval_suite.py` evaluates wake/STT/NLU accuracy.
- **Audit Reports (`_audit/`):** `system_report.md` (host hardware/CUDA), `code_report.md` (static architecture), and `audit_v2.md` (latency & usability findings).
