# AIDE / ORA Codebase Architecture Audit (`_audit/code_report.md`)

**Audit Date:** 2026-12-05 (read-only code audit on branch `main` at commit `26e2abc`)  
**Scope:** Complete static & architectural audit for designing a local LLM brain replacement/tier-2 router. Zero files altered.

---

## 1. Project Tree (Excluding `.venv`, `__pycache__`, `.git`, `data`, and Model Weight Binaries)

- `.gitignore` — Excludes `.venv/`, `data/`, `models/`, secrets, caches, and temp artifacts.
- `README.md` — Project setup, architecture overview, and usage instructions.
- `SECURITY.md` — Security threat model, offline kill switch, PathGuard, NetworkGuard, and audit guarantees.
- `config.toml` — Default application, security, offline LLM, allowed roots, map, voice (`ORA` / `small` / `kokoro:bm_george`), music, and disabled email config.
- `requirements.txt` — Pinned dependencies (`pywebview`, `faster-whisper`, `nvidia-*-cu12`, `kokoro-onnx`, `piper-tts`, `vosk`, `rapidfuzz`, `pytest`, `pip-audit`, etc.).
- `aide/__init__.py` — Empty package marker.
- `aide/__main__.py` — Console/windowed entrypoint wrapper binding safe stdout/stderr (`data/runtime.log` when launched via `pythonw`) and calling `aide.app.main()`.
- `aide/app.py` — Desktop orchestrator: single-instance Windows mutex, strict-CSP local HTTP server, `AideBridge` pywebview API, system tray (`pystray`), global hotkey hook, and service wiring.
- `aide/brain.py` — Deterministic command router (`Brain`), task-chain splitter, pronoun/context wiring, clarification state machine, NLU dispatch, and disabled-by-default Ollama chat fallback.
- `aide/config.py` — Loads `config.toml` and deep-merges runtime overrides from `data/settings.json`.
- `aide/mail.py` — Legacy disabled Gmail IMAP helper (read/draft via `AIDE_EMAIL_PASSWORD`); unimported in runtime and enforced unimported by security tests.
- `aide/music.py` — Legacy disabled Spotify URI/browser opener; unimported in runtime and enforced unimported by security tests.
- `aide/security/__init__.py` — Security package exports.
- `aide/security/audit.py` — Thread-safe SQLite logger (`data/aide.db`, table `audit_events` in WAL mode) for actions and socket events.
- `aide/security/network_guard.py` — Process-wide `socket` / `getaddrinfo` monkeypatch enforcing offline mode, internal loopback ports, gated Ollama port, and 3-way gated OpenStreetMap tile access.
- `aide/security/path_safety.py` — `PathGuard`: `allowed_roots` containment, Windows reparse point/junction/symlink walk checks, UNC/ADS checks, sensitive folder denylist, read-only extension allowlist, and `.ics` export validation.
- `aide/security/secrets.py` — Windows Credential Manager (`keyring`, service `"AIDE"`) wrapper; currently unused at runtime.
- `aide/services/__init__.py` — Services package marker.
- `aide/services/app_control.py` — Safe Windows process & HWND inspector (`psutil` + `ctypes` Win32 `EnumWindows` / `PostMessageW(WM_CLOSE)`), `PROTECTED_PROCESS_NAMES`, batch graceful close, and confirmation-gated `terminate()`.
- `aide/services/app_index.py` — Start Menu `.lnk` (`WScript.Shell`), Windows built-ins, `[apps]`, and UWP `Get-StartApps` indexer + `rapidfuzz` matcher + `shell=False` launcher.
- `aide/services/calendar_store.py` — Local SQLite `calendar_events` CRUD + pure-Python RFC 5545 `.ics` import/export.
- `aide/services/comms.py` — LLM-independent `CommsEngine` formatting responses across `COMMAND`, `CONVERSATIONAL`, `TECHNICAL`, and `PRIORITY` modes with refined British-English `sir` phrasing.
- `aide/services/context_memory.py` — RAM-only capped (`maxlen=8`) turn history & slot memory (`last_app`, `last_folder`, `last_file`, `last_track`, `last_math_value`, `last_entity_kind`) with pronoun rewriting.
- `aide/services/hotkey.py` — Native Win32 `RegisterHotKey` message-pump daemon listener (`GlobalHotkeyListener`, default `ctrl+f1`).
- `aide/services/math_skill.py` — Safe `ast.parse` evaluator (`operator` + `math` whitelist, zero `eval`/`exec`), Indian numbers (`lakh`/`crore`/`₹`), unit conversions, GST/discount helpers, and self-correction clause recovery.
- `aide/services/music_library.py` — `PathGuard`-scoped local audio scanner (`~/Music` + 1-level mood subfolders) with fuzzy track/mood matching and MIME resolution.
- `aide/services/nlu.py` — Tier 1 regex/token normalizer & slot extractor (`ParsedUtterance`, time/duration parsers).
- `aide/services/scheduler.py` — Persistent SQLite `alarms` & `timers` service polling every `0.5 s` with `winsound` chimes.
- `aide/services/stats.py` — `psutil` CPU, RAM, and AIDE/WebView2 child RSS aggregator.
- `aide/services/system_actions.py` — Safe local file reading, folder listing/opening (`explorer.exe`), datetime formatting, and fuzzy folder/file search.
- `aide/services/tool_registry.py` — Allowlisted `ToolRegistry` (`ToolSpec`, `"safe"` vs `"confirm"` risk gate, schema export `describe_for_llm()`).
- `aide/services/tts_engine.py` — Offline TTS chain (`Kokoro-82M` CPU 6-thread ONNX with RAM ack cache & pipelining → tuned `Piper` fallback → COM-safe `pyttsx3` SAPI5) + speech sanitizer.
- `aide/services/voice_engine.py` — Mic capture (WASAPI `48 kHz -> 16 kHz` decimation + MME fallback), `2.05 s` ring buffer, `Vosk` wake listener, `Silero VAD v6`, `80 Hz` HPF/AGC, `faster-whisper` (`small` CUDA `int8_float16` → CPU `int8` fallback), `5s`/`8s` timers, synthesized chimes, and TTS worker queue.
- `aide/ui/index.html` — Strict-CSP dark HUD markup (Home, Tasks, Calendar, Alarms, Music, Map, Files, Voice Diagnostics, Security, Settings).
- `aide/ui/styles.css` — Dark monochrome layout & widget styles.
- `aide/ui/brain_canvas.js` — `30 fps` 2D Canvas rotating wireframe icosahedron reacting to `idle`/`listening`/`thinking`/`speaking` (pauses when hidden).
- `aide/ui/app.js` — Vanilla JS controller polling `pywebview.api.poll_live_state()` every `220 ms`, music `<audio>` player + ducking, gauges, Leaflet map controls (no `eval`).
- `aide/ui/vendor/leaflet/*` — Self-hosted Leaflet JS, CSS, and PNG marker assets (zero CDN requests).
- `models/` — Local model weights directory (`vosk-model-small-en-us-0.15/`, `whisper/` containing `tiny.en`, `base.en`, `small`, `tts/kokoro/`, `tts/piper/`).
- `tests/test_phase_a.py` .. `tests/test_voice_v2.py`, `tests/test_comms_engine.py`, `tests/test_security_phase_d.py`, `tests/voice_eval_suite.py` — Unit/integration/security tests and 60-command voice evaluation harness (`71` collected pytest tests).

---

## 2. Entry Points, Launch Command & Step-by-Step Startup Sequence

- **Entry Points:** `aide/__main__.py` (invoked via module execution) calling `aide.app.main()`.
- **Exact Launch Command:**
  ```powershell
  .\.venv\Scripts\python.exe -m aide
  ```
  *(Or `.\.venv\Scripts\pythonw.exe -m aide`, in which case `aide/__main__.py` redirects `None` `stdout`/`stderr` to `data/runtime.log`.)*
- **Startup Sequence (`aide/app.py:887-985` `main()` & `AideBridge.__init__` lines `239-315`):**
  1. `_acquire_instance_lock()` creates Win32 named mutex `Local\AIDE_SingleInstance_Mutex`. If already held, `_notify_existing_instance()` reads `data/instance.json`, POSTs `X-Aide-Token` to `http://127.0.0.1:<port>/internal/show`, and exits.
  2. `AideBridge.__init__()` loads `config.load()` (`config.toml` + `data/settings.json`), opens `AuditLogger(data/aide.db)`.
  3. Installs `NetworkGuard.install()` process-wide socket hooks before any service initializes.
  4. Initializes `PathGuard`, `AppIndex` (scans Start Menu `.lnk` + `Get-StartApps`), `AppController`, `SystemActions`, `SchedulerService`, `CalendarStore`, `MusicLibrary`, `Brain`, `VoiceEngine`, and `GlobalHotkeyListener` (`ctrl+f1`).
  5. Starts `_LocalUIServer` on `127.0.0.1:0` (ephemeral loopback port), registers port with `NetworkGuard`, and writes `data/instance.json`.
  6. Starts `scheduler.start()`, `voice.start()` (spawns TTS thread, audio wake loop, and background model warmup `_prewarm_models`), and `hotkey.start()`.
  7. Opens `pywebview.create_window(..., gui="edgechromium")` + `pystray` tray icon; blocks UI event loop in `webview.start()`.
  8. On quit, `finally:` unregisters hotkey, stops `VoiceEngine`, stops `SchedulerService`, closes SQLite connections, shuts HTTP server, and deletes `data/instance.json`.

---

## 3. Architecture, Threading & IPC Flow

- **Processes:** Main Python process + WebView2 Chromium child renderer (`msedgewebview2.exe`). App index (`_scan_start_apps`) briefly spawns short-lived `powershell -NoProfile` at startup/rebuild; launched apps spawn detached via `os.startfile` or `subprocess.Popen(..., shell=False)`.
- **No `asyncio` loop:** Completely synchronous/multi-threaded Python architecture using `threading.Thread`, `queue.Queue`, `threading.Lock`, and `threading.Event`.
- **Threads in Runtime:**
  1. **Main UI Thread:** Runs `webview.start(gui="edgechromium")` (STA GUI thread).
  2. **`aide-ui-http` (+ `ThreadingMixIn` request threads):** Serves static UI HTML/JS/CSS, range-streamed local audio `/music/<id>`, `/tiles/{z}/{x}/{y}.png`, and `/internal/show`.
  3. **`aide-scheduler`:** Polls SQLite due alarms/timers every `0.5 s` (`SchedulerService._run_loop`).
  4. **`aide-voice-loop`:** Runs continuous mic `sd.InputStream` callback → `audio_q` → `Vosk` wake detector → `_capture_and_transcribe` → `_dispatch_transcript` → `Brain.handle` → updates `AideBridge`.
  5. **`aide-voice-warmup`:** One-shot daemon loading Whisper (`_ensure_stt`) and pre-caching `22` `Kokoro` acks (`preload_acks`).
  6. **`aide-tts-worker` (with `CoInitialize`) + transient `aide-tts-pipeline`:** Consumes `_tts_queue`, synthesizes speech via Kokoro/Piper/pyttsx3, triggers post-reply `_followup_listen_event` / `_conv_window_event`.
  7. **`ora-hotkey`:** Win32 `GetMessageW` loop waiting on `MOD_CONTROL | VK_F1`.
  8. **`aide-tray`:** `pystray` Windows tray message loop.

```
  [Mic WASAPI 48kHz] ──(sounddevice callback -> 16kHz int16)──> audio_q + 2.05s pre_roll
                                                                     │
  [Ctrl+F1 Hotkey] ──(_ptt_event)──────────────────────┐             ▼
                                                       └──> [Vosk Wake "ora" -> Silero VAD -> faster-whisper CUDA]
                                                                     │ (transcript text)
                                                                     ▼
  [WebView2 UI (app.js)] ──(send_command / poll 220ms)──> [AideBridge] ──> [Brain.handle(text)]
        ▲                                                      │                 │
        │  (music_command JSON via poll_live_state)            │                 ├─> ToolRegistry (13 tools)
        └──────────────────────────────────────────────────────┤                 └─> Services / SQLite / OS
                                                               │
                                                (last_should_speak / expects_followup)
                                                               │
                                                               ▼
                                                    [_tts_queue -> Kokoro/Piper/pyttsx3 -> Speakers]
                                                    (or silent open_followup_window 8s)
```

---

## 4. Command Handling Pipeline & Why Word Order Matters Today

### Current End-to-End Trace
1. **Ingress:** Typed (`AideBridge.send_command` `aide/app.py:501`) or Voice (`_dispatch_transcript` -> `AideBridge._on_voice_transcript` `aide/app.py:366`) calls `self.brain.handle(text)` (`aide/brain.py:833`).
2. **Pre-processing (`aide/brain.py:815-869`):**
   - `_strip_leading_vocative()` removes `"Okay ORA,"` / `"Hey ORA,"` when followed by command text.
   - `_split_task_chain()` splits compound strings on `and`, `then`, `,`, `;`, or sentence periods `.` (`aide/brain.py:705-805`).
3. **Clarification / Context (`aide/brain.py:876-884`):**
   - If `_pending_clarification` is set (force-close yes/no, missing timer/alarm time, disambiguation option `1/2/3`), `_resolve_clarification()` consumes input first.
   - Otherwise `ContextMemory.resolve_pronouns()` rewrites `"it"` / `"that"` / `"that app"` (`aide/services/context_memory.py:50-79`).
4. **Tier 1 NLU (`aide/services/nlu.py:206-246` `parse_utterance`):**
   - `normalize_text()` lowercases, strips `'s`, runs regex `_PHRASE_REPLACEMENTS`, removes punctuation.
   - Splits into whitespace `raw_tokens` and sorts each token independently into `actions` (`_ACTION_SYNONYMS`), `domains` (`_DOMAIN_WORDS`), or `target_tokens` (dropping `_FILLER_WORDS`).
5. **Fixed Waterfall Router (`Brain._handle_inner`, `aide/brain.py:871-1208`):** Evaluates top-down across 14 numbered `if` branches:
   1. Help & exact conversational phrases (`norm_conv in {...}`)
   2. Blocked Email domain (`"Email is disabled."`)
   3. Safe Math (`try_evaluate_math` in `aide/services/math_skill.py:569`)
   4. Close Apps (`close all except`, `close all`, selective multi-close, single close)
   5. Blocked Spotify streaming
   6. External Google Calendar confirmation gate
   7. UI Tab navigation shortcuts
   8. Local Calendar regex + list
   9. Alarms & Timers (`scheduler`)
   10. Music Controls & Local Library (`pause`, `forward`, `shuffle`, `random`, `volume`, `play`)
   11. Date/Time & System Resource Stats
   12. Files & Folders (`list`, `read`, `folder`)
   13. Open/Launch Apps or Folders (`AppIndex` / `SystemActions` `rapidfuzz`)
   14. Disabled Ollama fallback (`_ask_ollama`) → fallback `"Didn't catch that."`

### Why Word Order Matters Today (Exact Code Causes)
While `parse_utterance()` (`nlu.py:206`) itself is order-independent (`"open downloads folder"` and `"downloads directory open"` both yield `actions=["open"]`, `domains={"folder"}`, `target_text="downloads"` — verified note: `"open download folders"` **actually works today** via `_SINGULAR_MAP["folders"] = "folder"` + `rapidfuzz`), **several downstream steps in `brain.py`, `math_skill.py`, and `nlu.py` ARE strictly order-sensitive**:
1. **`_PHRASE_REPLACEMENTS` regexes (`nlu.py:10-27`):** Require exact adjacent order (e.g., `"shut down"`, `"put on"`), missing splits like `"shut it down"`.
2. **Compound task-chain Case 2 (`brain.py:776-803`):** Assumes `[leading_verb] [target_1] and [target_2]`. Putting the verb at the end (`"Calculator and Notepad open"`) leaves item 0 without `lead_actions` and fails Case 2 splitting.
3. **Selective close & `except` regexes (`brain.py:942-971`):** Expect `<verb> <apps>` or `keep <X> close all` / `close ... except <Y>`. Unlisted phrasing like `"Except Chrome close the rest"` fails because `except` precedes `close`.
4. **Calendar `add event` (`brain.py:901-903`):** Uses one rigid positional regex `^(?:add|schedule|create) ... <title> (?:on <date>)? at <time>$` (`"At 5pm schedule dentist tomorrow"` completely fails to match).
5. **Math prefix & verb patterns (`math_skill.py:363, 494-540`):** Only strips math prefixes (`what is`, `calculate`) at the start (`^`), and patterns like `divide A by B`, `X% discount on Y`, `A to B` assume rigid token order (`"200 dollars, what is 10 percent off"` or `"from 1000 subtract 200"` fail).
6. **File path & target stripping (`brain.py` / `math_skill.py`):** `_FILLER_WORDS` (`nlu.py:30-74`) drops words like `"app"`, `"in"`, `"of"`, `"up"`, `"right"`, `"now"` globally; apps or tracks containing those common words (`"What's Up"`, `"Right Now"`, `"Notes App"`) lose part of their title before fuzzy matching.

---

## 5. Complete Capability & Function Inventory

### A. Registered `ToolRegistry` Tools (`aide/brain.py:76-188`)
All 13 tools execute via `ToolRegistry.execute(name, args, confirmed)` (`tool_registry.py:57`):

| Tool Name | Implementing Function (`file`) | Parameters (`args_schema`) | Return Value | Risk / Failure & Side Effects |
|---|---|---|---|---|
| `get_datetime` | `SystemActions.tell_datetime()` (`system_actions.py:46`) | `{}` | Spoken local time/date string | Safe, logs audit event; read-only clock |
| `get_system_stats` | `Brain._tool_stats()` → `stats.get_system_stats()` (`brain.py:199`) | `{}` | Spoken CPU %, RAM GB, ORA MB | Safe, logs audit; `psutil.cpu_percent(interval=None)` can read `0.0` on first call |
| `calculate` | `Brain._tool_calculate()` → `math_skill.try_evaluate_math()` (`brain.py:207`) | `{"expression": "string"}` | Formatted spoken result | Safe; updates `ContextMemory` + UI math card; raises/catches `SafeMathError` |
| `open_app` | `Brain._tool_open_app()` → `AppIndex.launch()` / `open_folder()` (`brain.py:224`) | `{"app_name": "string"}` | Status string (`Opening ...` / `... is already open.`) | Spawns external OS process (`explorer.exe`, `os.startfile`, `Popen`); fuzzy match may pick wrong app if ambiguous |
| `close_app` | `Brain._tool_close_app()` → `AppController.close_graceful()` (`brain.py:249`) | `{"app_name": "string"}` | Status or force-close prompt | Sends Win32 `WM_CLOSE` (2s wait); sets `_pending_clarification` if still open |
| `force_close_app` | `Brain._tool_force_close()` → `AppController.force_close()` (`brain.py:287`) | `{"app_name": "string", "pids": "list"}` | Termination summary | **`risk_level="confirm"`** — calls `psutil.Process.terminate()` (can lose unsaved work; skips `PROTECTED_PROCESS_NAMES`) |
| `close_all_apps` | `Brain._tool_close_all()` → `AppController.close_all_graceful()` (`brain.py:290`) | `{}` | Batch closed / prompt summary | Closes all non-protected visible/foreground apps via `WM_CLOSE`; prompts for stubborn apps |
| `close_apps_except` | `Brain._tool_close_except()` → `AppController.close_all_graceful()` (`brain.py:361`) | `{"except_apps": "string"}` | Batch closed `(kept ...)` | Same side effects excluding named apps |
| `open_folder` | `Brain._tool_open_folder()` → `SystemActions.open_folder()` (`brain.py:237`) | `{"folder_name": "string"}` | Status or `Blocked:` | Opens `explorer.exe` gated by `PathGuard.allowed_roots`; fails outside sandbox or junctions |
| `list_files` | `SystemActions.list_files_text()` (`system_actions.py:244`) | `{"folder_name": "string"}` | Comma-listed top 15 entries or `Blocked:` | Read-only, `PathGuard` scoped |
| `read_file` | `Brain._tool_read_file()` → `SystemActions.read_file_by_query()` (`brain.py:241`) | `{"file_name": "string"}` | `[Read-only file data: ...]\n...` | Strictly read-only, capped at `65536 B`, extension allowlist (`READABLE_TEXT_EXTENSIONS`) |
| `set_timer` | `Brain._tool_set_timer()` → `SchedulerService.add_timer()` (`brain.py:404`) | `{"seconds": "int", "label": "string"}` | Confirmation string | Writes SQLite `timers` (`1–86400 s`); fires chime + alert later |
| `set_alarm` | `Brain._tool_set_alarm()` → `SchedulerService.add_alarm()` (`brain.py:411`) | `{"time_hm": "string", "label": "string"}` | Confirmation string | Writes SQLite `alarms` (`HH:MM` 24h); fires chime + alert |
| `play_music` | `Brain._tool_play_music()` → `MusicLibrary` (`brain.py:418`) | `{"query": "string"}` | Spoken track/queue status | Scans `~/Music` (`PathGuard`), updates UI player queue; fails if folder empty/unmatched |
| `music_control` | `Brain._tool_music_control()` (`brain.py:459`) | `{"action": "string"}` | Short silent ack string | Emits `pause`/`resume`/`stop`/`next`/`prev`/`forward`/`rewind`/`shuffle`/`volume_up`/`volume_down`; sets `last_should_speak=False` |
| `navigate_view` | `Brain._tool_navigate()` (`brain.py:480`) | `{"view": "string"}` | `Opening <View>.` | Switches active WebView UI tab |

*(Note: selective multi-app closing `Brain._tool_close_selective`, `calendar` add/list, `mute`/`volume_set`, `timer cancel/list`, `alarm list`, and `comms` greetings/farewells execute directly inside `_handle_inner` without separate `ToolSpec` wrappers!)*

### B. Direct UI / Bridge Endpoints (`AideBridge` in `aide/app.py`)
Used by `app.js` (not registered as Brain tools): `poll_live_state()`, `send_command(text)`, `push_to_talk()`, `get_voice_diagnostics(include_devices)`, `test_voice_tts(text)`, `reset_voice_peak()`, `dismiss_alert()`, `resolve_confirmation(confirm_id, approved)`, `list_apps(force_rebuild)`, `launch_app(app_id)`, `list_folder(path)`, `read_file(path)`, `list_alarms_timers()`, `add_alarm`, `toggle_alarm`, `delete_alarm`, `add_timer`, `cancel_timer`, `list_calendar_events()`, `add_calendar_event`, `delete_calendar_event`, `import_ics_dialog()`, `request_export_ics_dialog()`, `request_open_google_calendar()`, `list_music`, `report_music_state`, `set_map_view_active`, `fetch_map_tile`, `get_audit`, `set_setting`, `shutdown`.

---

## 6. Wake Word System (`aide/services/voice_engine.py`)

- **Engine & Model:** `vosk` (`0.3.45`) with `models/vosk-model-small-en-us-0.15` running offline on CPU.
- **Grammar (`_audio_loop` lines `970-973`):** Uses constrained Kaldi JSON grammar `[*self._wake_phrases(), "[unk]"]` (`ora`, `hey ora`, `aura`, `hey aura`, `hey aide`, `hey aid`), reducing vocabulary overhead vs full LVCSR (`SetWords(True)`).
- **Audio Ingestion & CPU Load:** Captures via `sounddevice.InputStream` in `64 ms` chunks (`BLOCK = 1024` @ `16 kHz`; native WASAPI opens Realtek array at `48 kHz`, `blocksize=3072`, downsampling by 3-sample boxcar average in callback). Runs continuously on `aide-voice-loop` thread when `wake_word_enabled=true` and state is `idle` or `speaking`. Precise CPU % is **UNKNOWN** from static inspection (no profiler/CPU benchmark run), though `vosk-model-small` constrained grammar typically takes minimal single-core load.
- **Confidence & Barge-in Guard (`_check_wake_phrase`, `lines 660-700`):** Uses word-boundary match `\b<phrase>\b`, word confidence check `avg_conf >= max(0.25, 1.08 - sensitivity)` (defaults `wake_sensitivity = 0.68`, `min_conf = 0.40`), `1.8 s` cooldown (`_last_wake_ts`), and prevents partial-result triggers during TTS playback (`not allow_barge`).
- **Handoff to STT (`_capture_and_transcribe`):** Maintains continuous `32`-block (`~2.05 s`) `pre_roll` ring buffer without draining `audio_q` post-wake. Prepends `24` pre-roll blocks (`~1.54 s`) if speech follows within `<= 4` silent blocks (`~0.25 s`) or `4` blocks if user pauses after wake word, then strips leading wake text via `_strip_wake_prefix`.

---

## 7. Speech-to-Text (`aide/services/voice_engine.py`)

- **Engine & Model:** `faster-whisper` (`1.2.1` via `ctranslate2 4.9.1`), offline-only (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`, `download_root="models/whisper"`).
- **Model & Compute Config:** Configured `stt_model = "small"`, `stt_device = "auto"`:
  - Loads `"small"` on GTX 1650 (`device="cuda"`, `compute_type="int8_float16"`, `beam_size=2`) after adding `.venv\Lib\site-packages\nvidia\*\bin` to DLL search paths.
  - Automatic CPU fallback (`device="cpu"`, `compute_type="int8"`, `beam_size=1`, preferring cached `base.en` when `stt_device="auto"`).
  - Unloads `_stt` after `300.0 s` idle (`line 1126`).
- **Language Policy:** Explicitly hardcoded `language="en"`, `task="transcribe"` (no auto language detection). Passes `initial_prompt` built dynamically from Start Menu app names, allowed folders, music moods/song titles, plus `"ORA, Quick Share, Word 2016, lakh, crore, rupees, GST, percent."`.
- **Audio Capture, VAD & Endpointing (`_capture_and_transcribe`, `lines 742-880`):**
  - **Capture limits:** `max_blocks` = `15.0 s`, `listen_timeout_sec = 5.0 s` (or `follow_up_window_sec = 8.0 s` during passive follow-up), trailing silence cutoff = `1.05 s` when active speech `< 3.0 s` or `0.85 s` when `>= 3.0 s`. Requires `active_speech_blocks >= 2` to enter STT.
  - **VAD:** Stateful streaming `_SileroStreamVAD` wrapping bundled `faster_whisper.vad.get_vad_model()` (`silero_vad_v6.onnx`) processing two `512`-sample frames per `64 ms` block (`vad_p >= 0.44` wake onset, `0.48` conv window, `0.32` continuation). Secondary Whisper Silero pass only triggers on audio `> 4.5 s`.
  - **Preprocessing (`_preprocess_utterance`):** DC mean subtraction, `80 Hz` zero-phase FFT high-pass filter, soft RMS AGC toward `0.11` RMS (`max_gain=8.0`), `tanh` soft limiter at `0.92` peak.
  - **Hallucination Guard (`_filter_confident_segments`):** Drops segments with `no_speech_prob > 0.80`, `compression_ratio > 2.4`, `avg_logprob < -1.65`, or `(avg_logprob < -1.15 and no_speech_prob > 0.50)`.
- **Known Latency (from code comments/logs):** Code does not hardcode STT latency numbers (model unload idle comments `300 s`, pause endpointing `0.85 s–1.05 s`, pre-roll `2.05 s`). Observed live `data/voice.log` entries on this machine show `667–906 ms` warm CUDA `small` transcription (cold/first-after-reload `2388–3156 ms`).

---

## 8. Text-to-Speech (`aide/services/tts_engine.py`, `aide/services/voice_engine.py`)

- **Engines & Fallback Chain (`TtsEngine.speak`, `lines 395-455`):**
  1. `kokoro:bm_george` (`kokoro-onnx 0.6.1`, `kokoro-v1.0.int8.onnx` forced to `CPUExecutionProvider` with `intra_op_num_threads=min(6, cpu_count)`, `inter_op_num_threads=1`, `speed` mapped from `tts_rate = 175 -> 1.18`): used for replies `<= 14` words, backed by `22` pre-cached RAM `CANONICAL_ACKS` (`preload_acks` capped `< 10 MB`) and producer-consumer sentence pipelining for multi-sentence replies.
  2. `piper:en_GB-alan-medium` (`piper-tts 1.9.0`, `SynthesisConfig(length_scale=0.82)` at rate `175`): used automatically for replies `> 14` words or if Kokoro errors.
  3. Windows SAPI5 (`pyttsx3 2.99`, COM-initialized in worker thread) final fallback.
- **Note on Runtime Override:** `data/settings.json` currently overrides `config.toml`'s `tts_voice = "kokoro:bm_george"` back to `"piper:en_GB-alan-medium"`.
- **Main Thread Blocking:** **Does NOT block the main UI thread.** `VoiceEngine.say()` puts requests onto `_tts_queue` consumed asynchronously on dedicated daemon thread `aide-tts-worker` (`pythoncom.CoInitialize()`), and `_play_audio()` uses `sd.play` with `0.04 s` interrupt-polling sleep inside that worker thread. (`VoiceEngine.test_tts()` does block its HTTP/API caller up to `15 s` via `done.wait`.) Unloads `_kokoro`/`_piper` after `180 s` idle (`unload_if_idle(180.0)`).

---

## 9. Existing LLM Hook & Integration Surface

- **Configuration (`config.toml:9-13`):**
  ```toml
  [llm]
  enabled = false
  model = "llama3.2:3b"
  host = "http://localhost:11434"
  ```
- **Network Allowlist (`aide/security/network_guard.py:155-156`):** `NetworkGuard.check_target` explicitly allows loopback connection to `self._ollama_port` (`11434`) **only when `ollama_enabled == True`**, toggled at runtime via UI setting `llm_enabled` (`app.py:870`).
- **Schema Export (`aide/services/tool_registry.py:45-55`):** `ToolRegistry.describe_for_llm()` is already written and outputs sanitized schemas (`name`, `description`, `args`, `risk`) containing **zero user data, secrets, or filenames**.
- **Current Plug-in Point (`aide/brain.py:484-522` `_ask_ollama` & `1202-1208` Step 14):**
  - Currently sits **at the very bottom** of `_handle_inner` (only triggered when ALL 13 Tier 1 rules fail to match).
  - Makes a blocking `urllib.request.urlopen(f"{host}/api/chat", timeout=45)` call (`stream: False`) with a **chat-only system prompt** (`"You cannot execute commands or access files."`) and returns raw text polished through `CommsEngine.polish()`.
  - To turn it into a **Tool-Calling Tier 2 Brain**, `Brain._handle_inner` can invoke an LLM planner either before fallback (Tier 2 after Tier 1 misses, or handling multi-intent/free-form commands) passing `self.registry.describe_for_llm()` + safe sanitized slot context from `ContextMemory` (never raw file bytes or full paths unless user asked) and executing the returned tool JSON through `ToolRegistry.execute(..., confirmed=False)`.

---

## 10. Configuration, Environment Variables & Key Constants

- **Config Files:**
  - `config.toml`: defaults `[security]` (`offline_mode=true`, `max_read_bytes=65536`, `cloud_fallback_enabled=false`, `confirm_external_links=true`), `[llm]`, `[files]` (`allowed_roots=["~/Documents","~/Downloads","~/Desktop"]`), `[apps]`, `[map]`, `[voice]`, `[email]`, `[music]`, `[moods]`.
  - `data/settings.json`: JSON overrides merged over `config.toml` via `config.save_override()` (`map.tiles_enabled=true`, `llm.enabled=false`, `security.offline_mode=false`, `voice.input_device=-1`, `voice.tts_voice="piper:en_GB-alan-medium"`).
- **Environment Variables:**
  - Set at startup (`app.py:23-26`, `voice_engine.py:19-22`): `HF_HUB_OFFLINE="1"`, `TRANSFORMERS_OFFLINE="1"`, `HF_HUB_DISABLE_TELEMETRY="1"`, `HF_HUB_DISABLE_SYMLINKS_WARNING="1"`, plus `.venv\...\nvidia\*\bin` prepended to `PATH`.
  - Read: `ProgramData`, `APPDATA` (`app_index.py`), `AIDE_EMAIL_PASSWORD` (legacy `aide/mail.py` only).
- **Hardcoded Constants Affecting Behavior:**
  - Audio/Voice (`voice_engine.py`): `SR=16000`, `BLOCK=1024`, `PRE_ROLL_BLOCKS=32`, VAD thresholds `0.44`/`0.48`/`0.32`, pause limits `1.05 s`/`0.85 s`, `15.0 s` max utterance, `1.8 s` wake cooldown, `_stt` idle unload `300 s`, `_tts` idle unload `180 s`, `test_tts` timeout `15 s`.
  - Comms/TTS (`tts_engine.py`): `sanitize_for_speech` cap = `2` sentences / `280` chars; `> 14` words routes Kokoro → Piper; `preload_acks` cap `10 MB`; `say()` text cap `700` chars.
  - Brain/App (`brain.py`, `app.py`, `path_safety.py`, `app_control.py`): `ContextMemory(max_turns=8)`, `_transcript` UI ring `deque(maxlen=40)`, `poll_live_state` every `220 ms`, stats cache `1.2 s`, tile cache `128` PNGs (max `512 KB` each), `_ask_ollama` `45 s` timeout, `close_graceful` wait `2.0 s` / `close_all_graceful` wait `1.5 s`, `PathGuard` `READABLE_TEXT_EXTENSIONS` & `SENSITIVE_DIR_NAMES`, hotkey `MOD_CONTROL | MOD_NOREPEAT | VK_F1`.

---

## 11. On-Disk Data & State Storage

| Path | Format | Contents & Purpose |
|---|---|---|
| `data/settings.json` | JSON | Persistent UI setting toggles & selected audio devices/voice (`config.py`) |
| `data/aide.db` (+ `-wal`, `-shm`) | SQLite (WAL) | 3 tables: `audit_events` (`AuditLogger`), `alarms` & `timers` (`SchedulerService`), `calendar_events` (`CalendarStore`). *(Conversation transcript & `ContextMemory` are RAM-only — never written to DB.)* |
| `data/instance.json` | JSON | Active loopback port & random 48-hex `token` (`X-Aide-Token`) for single-instance wake; unlinked on clean shutdown |
| `data/voice.log` | Plaintext lines | Timestamped `[INIT]/[MIC]/[WAKE]/[STT]/[TTS]/[VOICE]/[HOTKEY]` runtime diagnostics |
| `data/runtime.log` | Plaintext | Captured stdout/stderr when running via `pythonw.exe` (`__main__.py`) |
| `data/voice_eval/` | Dir (currently empty) | Target output folder for `tests/voice_eval_suite.py --record` WAVs & `manifest.json` |

---

## 12. Dependencies: Imported in Code vs Listed in `requirements.txt`

- **Imported in `aide/` AND present in `requirements.txt`:** `pywebview`, `pystray`, `Pillow` (`PIL`), `psutil`, `pywin32` (`win32api`, `win32com`, `win32event`, `winerror`, `pythoncom`), `keyring`, `vosk`, `faster-whisper`, `sounddevice`, `numpy`, `pyttsx3`, `kokoro-onnx`, `piper-tts`, `rapidfuzz`, `nvidia-cublas-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cudnn-cu12` *(DLLs loaded via `PATH`/`os.add_dll_directory`)*.
- **Direct transitive imports in `aide/` NOT pinned directly in `requirements.txt`:**
  - `onnxruntime` (imported in `aide/services/tts_engine.py:165`; installed as dep of `kokoro-onnx` / `piper-tts` — should be pinned if Kokoro ORT tuning relies on it).
  - `ctranslate2` (imported in `aide/services/voice_engine.py:464`; installed as dep of `faster-whisper`).
- **Listed in `requirements.txt` / `.venv` NOT imported in `aide/` runtime:**
  - `pytest`, `pip-audit` (dev/security tooling).
  - `requests` (installed in `.venv`, NOT listed in `requirements.txt` and NOT imported in `aide/` — code uses stdlib `urllib.request`).

---

## 13. Error Handling & Logging

- **Unrecognized Command:** `Brain._handle_inner` returns `"Didn't catch that."` (`keep_conversation_open=False`), logged only as a turn in RAM transcript UI; `_audit` logs explicit blocks/actions, not unmatched chat fallbacks.
- **Low-Confidence STT / Noise:** `_filter_confident_segments` rejects low `avg_logprob` / high `no_speech_prob` / high `compression_ratio` Whisper segments cleanly returning `""`, logging `[STT] Rejected low-confidence segment ...` to `data/voice.log`.
- **Microphone Failure / Disconnect:** `_audio_loop` catches stream exceptions (`voice_engine.py:1148`), records `_last_error` & `_mic_status = "error: ..."`, logs `[MIC] ...` to `data/voice.log`, resets state to `"idle"`, sleeps `0.8 s`, and retries opening (`_open_input_stream` also auto-falls back from WASAPI to `16 kHz` MME default).
- **App Not Found / Blocked Path / Network Blocked:** `AppIndex.launch` logs `"blocked"` in `audit_events` and returns `"I couldn't find '<query>' in your indexed Start Menu apps."`; `SystemActions.open_app` falls back to `PathGuard`-scoped folder search; `PathAccessError` and `NetworkBlockedError` log `"blocked"` events in SQLite `audit_events` and return user-safe `"Blocked: ..."` strings.

---

## 14. Detected Issues, Bugs, Race Conditions & Security Risks

1. **Blocking HTTP Call on Voice Worker (`_ask_ollama` `45 s`):** `Brain._handle_inner` calls `urllib.request.urlopen(..., timeout=45)` synchronously on the `aide-voice-loop` thread (`voice_engine.py`), freezing wake/PTT voice listening for up to `45 s` if Ollama stalls or hangs before timeout!
2. **Thread-Safety & Non-Atomic State in `AideBridge` & `Brain`:**
   - `AideBridge.cfg` is mutated on UI API threads (`set_setting`), while `Brain` (`self._cfg`), `Brain._pending_clarification`, and `Brain.memory` are accessed both from WebView UI threads (`send_command`, `resolve_confirmation`) and `aide-voice-loop` (`_on_voice_transcript`) **without a shared lock** — concurrent typing + voice triggers can race on `_pending_clarification`, `last_should_speak`, `keep_conversation_open`, and `_cfg`.
3. **Unintended App Match When Missing + Word Overlap (`_clean_app_query`):** Prefix-only verb stripping + `rapidfuzz` threshold `68.0` can still match unrelated apps/files on conversational sentences containing words like `"close"` or `"open"` (e.g., `tests` previously revealed conversational sentences turning into app-not-running checks if routed past NLU).
4. **Wake Stream Delay & Single Blocking `_capture_and_transcribe` Inside `_audio_loop`:** While transcribing (`~0.5–3 s`), `_audio_loop` stops popping `audio_q` (`maxsize=128`), which works during active capture but means `300 s` STT unload check only runs in idle wake loop. Also `VoiceEngine._tts_queue` stores TTS replies unencrypted in RAM; fine offline, zero disk persistence.
5. **Security Scan Notes:**
   - **No `eval`, `exec`, `shell=True`, or `evaluate_js`:** Verified statically (`test_security_phase_d.py`) and by reading `app.py`, `math_skill.py`, `app_index.py`, `system_actions.py`.
   - **Process launcher & UWP exposure (`app_index.py:317-325`):** Uses `os.startfile(lnk_path)` / `explorer.exe shell:AppsFolder\...` strictly on pre-indexed Start Menu targets with `_BLOCKED_EXECUTABLES` filtering out `cmd.exe`, `powershell.exe`, `pwsh.exe`, `wscript.exe`, `cscript.exe`, `mshta.exe`, `rundll32.exe`, `regsvr32.exe`.
   - **`open_folder` Side Effect:** Uses `subprocess.Popen(["explorer.exe", str(folder)], shell=False)` strictly post-`PathGuard.validate()`.
   - **Runtime `data/settings.json` has `offline_mode = false`:** Overridden by local testing toggle, permitting OSM tiles when Map view + tiles toggle are enabled (security audit logged).
   - **Unprotected HTTP Endpoints Check:** Local UI HTTP server binds strictly to `127.0.0.1` ephemeral port; `/internal/show` requires `X-Aide-Token` (`hmac.compare_digest`), pywebview bridge exposes methods directly (no arbitrary file read outside `PathGuard`). Note: `GET` routes `/music/<id>` and `/tiles/{z}/{x}/{y}.png` do not verify `X-Aide-Token` (any local browser tab could hit localhost ephemeral port if guessed, mitigated by ephemeral port + strict `PathGuard`/`NetworkGuard` scoping).
   - **Legacy Unimported Modules (`aide/mail.py`, `aide/music.py`):** Still sit in `aide/` dead-code; `mail.py` uses `os.environ.get("AIDE_EMAIL_PASSWORD")` rather than `secrets.py`, though security tests assert neither is imported at runtime.

---

## 15. Existing Test Coverage (`tests/` — `71` collected tests)

- `tests/test_phase_a.py` (4) — `NetworkGuard`, `PathGuard`, `AppIndex`, offline voice model load under network block.
- `tests/test_phase_b.py` (3) — `SchedulerService` alarms/timers, `CalendarStore` `.ics` roundtrip, Google Calendar confirm/offline gate.
- `tests/test_phase_c.py` (4) — Bundled Leaflet zero-CDN audit, 3-way OSM tile gate, tile proxy validation, map intent.
- `tests/test_phase_e.py` (3) — `MusicLibrary` mood folders & junction blocks, blocked Spotify intent, local HTTP Range `206` audio streaming.
- `tests/test_phase_f1.py` (4) — Wake tuning diagnostics, TTS worker & devices, bridge setting validation, single-instance mutex & `/internal/show`.
- `tests/test_phase_f2.py` (16) — `nlu.parse_utterance`, 13 parameterized natural phrases, fuzzy typos/synonyms, clarification option flow.
- `tests/test_phase_f3.py` (3) — Kokoro/Piper offline fallback & idle unload, real speech roundtrip (`Kokoro -> base.en`), sanitization/barge-in/track matching.
- `tests/test_phase_g1.py` (20) — `math_skill`, `ToolRegistry`, `ContextMemory`, `AppController` protected/graceful/force-kill/selective/except closing, UWP/Office, task chaining, follow-up auto-listen, `>40` turn seq advance.
- `tests/test_security_phase_d.py` (4) — Path traversal/junction escapes, blocked external hosts/DNS, zero file leakage in outbound sockets, AST scan banning `shell=True`/`eval`/`exec`/`evaluate_js` and ensuring `aide.mail` / `aide.music` stay unimported.
- `tests/test_comms_engine.py` (2) — `CommsEngine` modes, cliché stripping, `'sir'` tone, greetings/farewells, math hesitation, selective/batch consolidation, silent micro-music flags.
- `tests/test_voice_v2.py` (8) — WASAPI `48 kHz -> 16 kHz` decimation, `80 Hz` HPF + AGC, pause/soft speech capture, low-confidence/boundary guards, TTS rate/cache/pipelining, CUDA `small` + CPU fallback, silent dispatch state reset, ORA wake/chimes/timeout/Ctrl+F1 hotkey.
- `tests/voice_eval_suite.py` — Standalone 60-command evaluation dataset + live recording (`--record`) / scoring (`--eval`) CLI harness.

---

## OBSERVATIONS FOR AN LLM-BASED ROUTER

1. **Tool Design Advantage Already Exists:** `ToolRegistry` (`tool_registry.py`) already separates safe vs `confirm`-gated tools and implements `describe_for_llm()` outputting leak-free schemas. An LLM router should return **only** structured `{tool, args}` JSON or a short chat response, routed **100% through `Brain.registry.execute(..., confirmed=False)`** (plus wrapping currently unwrapped handlers like `close_app_selective`, `calendar_add`, `calendar_list`, `volume_set`, `timer_cancel`, `seek/shuffle_music` into `ToolSpec`s so every capability is uniformly callable).
2. **Tiered Hybrid Architecture Fits Best on `5.86 GiB` RAM / `4 GB` VRAM:** Keep Tier 1 deterministic `Brain` fast-path (<`1 ms`) for high-frequency, low-ambiguity commands (`open X`, `pause`, `volume`, arithmetic, `time`), and hand off **only misses / complex multi-step / natural phrasing** (or conversational Q&A) to a small quantized local LLM (`1.5B–3B Q4_K_M`, GPU-offloaded on the GTX 1650). Never drop Tier 1 latency into `500–2000 ms` LLM inference on simple `"pause music"` or `"open Chrome"` commands.
3. **Easiest Tools to Expose Immediately (`safe`, zero/low side effects):**
   - `get_datetime`, `get_system_stats`, `calculate`, `navigate_view`, `list_files`, `read_file` (already sandboxed & capped by `PathGuard`), `set_timer`, `set_alarm`, `cancel_timers`, `calendar_list`, `calendar_add`, `play_music`, `music_control`.
4. **Risky Tools Requiring Tight Guardrails or Human Confirmation:**
   - `force_close_app` (`risk_level="confirm"` — terminates PIDs; **never** let an LLM auto-pass `confirmed=True` or batch-confirm).
   - `close_app`, `close_all_apps`, `close_apps_except` (if an LLM misunderstands casual conversation like *"don't close anything"* or *"I finished my Word essay"* as `close_app("Word")`, unsaved work prompt / accidental close could happen — keep visible confirmation or confidence threshold!).
   - `open_app` / `open_folder` (if LLM hallucinates arguments or matches partial names, launches unintended apps; keep strict `AppIndex` + `_BLOCKED_EXECUTABLES` + `PathGuard` validation inside the handler, never pass LLM strings to shell/Popen directly).
5. **What Would Break If Commands Became Free-Form Without Careful Integration:**
   - **`_split_task_chain` (`brain.py:705`):** Currently relies on explicit `,` / `and` / `then` connectors to split utterances *before* `_handle_inner`. Natural free-form sentences (*"Open Notepad so I can jot down what Chrome says and check the time"*) would get mangled by naive `,`/`and` splitting unless the LLM plans tool calls on the full utterance **before** splitting.
   - **Direct regex branches in `_handle_inner` (`brain.py:900-960`):** Rigid regexes (`calendar add`, `close all except`, `timer <duration>`) miss free-form paraphrases (*"remind me about dentist at 5 tomorrow evening"*); extracting structured ISO timestamps, integers, and app slugs via LLM JSON schema eliminates these fragile regexes cleanly.
   - **Follow-Up Timing & Locks (`VoiceEngine` / `Brain`):** Free-form LLM generation takes `0.5–5 s` on a GTX 1650 / Ryzen 5600H. Running it synchronously on `aide-voice-loop` freezes `Ctrl+F1` / chime response / audio queue draining, and races UI `send_command()` calls on `ContextMemory` and `_pending_clarification` unless `Brain.handle()` is protected by a lock and slow LLM calls run asynchronously (or stream/yield nicely while updating UI state `"thinking"`).
   - **Hallucinated Side Effects & File Privacy:** Sending `ContextMemory` turns or `[Read-only file data: ...]` directly into a large LLM context window bloats `4 GB` VRAM KV-cache and risks echoing private file text aloud via TTS. Keep LLM prompt context strictly minimal (`recent 2–4 short turns` + tool schemas, excluding raw file contents).
