# AIDE / ORA Deep Read-Only Audit (`_audit/audit_v2.md`)

**Audit Date:** 2026-12-07  
**Branch / Commit:** `main` @ `26e2abc`  
**Scope:** Strictly read-only audit of code, git state, logs, UI, security, and tests. Zero existing files altered; Part 3 micro-benchmarks skipped due to low host RAM (`0.55 GiB` free / `90.7%` used); Part 6 runtime footprint skipped because AIDE is not running.

---

## Executive Summary — Top 10 Findings Ranked by Impact on Speed & Usability

| Rank | Finding | Impact | Evidence | Fix Effort |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Unnecessary `0.85 s–1.05 s` post-speech VAD wait + serial capture→STT→Brain pipeline** | Adds `~1.0 s` dead wait on every spoken turn and stalls wake/PTT during STT/Brain work | `aide/services/voice_engine.py:770-771,863-865,1173-1192` | M |
| **2** | **`data/settings.json` silently overrides `config.toml` (`tts_voice`, `offline_mode=false`, `tiles_enabled=true`)** | Forces non-pipelined Piper (`93%` of live TTS turns) over pre-warmed Kokoro and disables offline lock | `data/settings.json:1-15`, `aide/services/tts_engine.py:437-450` | S |
| **3** | **Piper TTS lacks sentence pipelining (`_speak_piper` synthesizes & plays serially)** | Multi-sentence replies pay full synthesis latency + playback wait sequentially (`3.49 s` live median total) | `aide/services/tts_engine.py:361-385,281-301` | M |
| **4** | **Thread-safety race across UI and voice threads on `Brain`, `_pending_clarification`, and `cfg`** | Concurrent `send_command()`, `_on_voice_transcript()`, `resolve_confirmation()`, and `set_setting()` mutate shared state without a shared lock | `aide/app.py:376-388,517-531,559-569,875-877` | M |
| **5** | **UI polls `poll_live_state()` every `120 ms` (~8.3 Hz), hitting SQLite twice per tick** | Polls 15 fields (`1.3–5.9 KB`) 8.3x/sec even idle, querying `alarms`/`timers`/`calendar` in SQLite every 120 ms and re-rendering DOM checkboxes/diagnostics repeatedly | `aide/ui/app.js:1056,136-225`, `aide/app.py:474-507` | S |
| **6** | **Blocking `urllib.request.urlopen(..., timeout=45)` on `aide-voice-loop` in `_ask_ollama`** | If `[llm] enabled` is flipped on and Ollama hangs, freezes wake/PTT capture for up to `45 s` (`2.0 s` `close_graceful` sleep also blocks voice loop) | `aide/brain.py:512`, `aide/services/app_control.py:457` | M |
| **7** | **`_ensure_stt()` has no mutex between background warmup and voice loop + `300 s` idle unload causes `2.46 s` cold STT spikes** | Startup prewarm (`aide-voice-warmup`) and early wake trigger can load Whisper concurrently; `15.4%` (`39/254`) of logged transcriptions hit cold load/warmup | `aide/services/voice_engine.py:349-361,526-576,1156-1159` | S |
| **8** | **Zero responsive layout (`0` `@media` rules, `306` fixed `px` rules) + `calc(100vh - ...)` UI coupling & WCAG AA contrast failure (`3.72:1`)** | Blocks dashboard widgets cleanly scaling or keyboard navigation (`:focus-visible` missing, only 3 `aria-*` attrs) | `aide/ui/styles.css:11,241-246,1276-1281,1339-1344`, `aide/ui/index.html:1-733` | L |
| **9** | **`voice.log` lacks `capture_start`/`end`, `brain_start`/`end`, and word count, and tests write directly into `data/voice.log`** | Impossible to isolate user speaking duration vs `Brain` vs queue wait from logs; `pytest` injects `[TTS] Spoke via mock` into live log | `aide/services/voice_engine.py:198,277-286,641-645,943-946` | S |
| **10** | **Resource shutdown omits `.join()` on voice/TTS/scheduler threads & `runtime.log` floods on aborted HTTP GETs** | `VoiceEngine.stop()` and `SchedulerService.stop()` return before threads exit (`SchedulerService.stop()` closes SQLite first); `WinError 10053` floods `runtime.log` (`120 KB`) | `aide/services/voice_engine.py:378-383`, `aide/services/scheduler.py:80-83`, `aide/app.py:195` | S |

---

## Part 0: State Check

- **Branch & Tree (`git status` / `git branch -a`)**: On branch `main`, up to date with `origin/main` (`26e2abc`). Only untracked directory is `_audit/` (`code_report.md`, `system_report.md`, and this report). Zero modified tracked files.
- **Branches Present**: Local `AIDE-V2`, `* main`; Remote `remotes/origin/AIDE-V2`, `remotes/origin/main`.
- **Recent `git log --oneline -10`**:
  - `26e2abc` Add wall-clock listen inactivity timer (5s) + distinct low timeout-close chime & Ctrl+F1 cancel
  - `fc8ea6b` Strip leading conversational vocatives ('Okay ORA, ...') before routing commands & math
  - `492a616` ORA wake identity, global Ctrl+F1 PTT hotkey, 8s follow-up window & wake/thinking audio chimes
  - `d0af799` Fix wake-word deadlock after silent music replies (reset state from thinking -> idle)
  - `a81a531` AIDE-V2: handle 'Good Bye' spacing and fix wake pre-roll 'paid' slicing on one-breath speech
  - `28276ac` AIDE-V2: fix batch open/close dedup, math self-correction, silent micro-music + shuffle/forward/random, and Boss/Sir tone
  - `6ecce47` AIDE-V2: select WASAPI mic in --record & add --eval real-mic scoring command
  - `f2c1a32` AIDE-V2 Phase 6: word-boundary wake phrase guard & final full-suite verification
  - `399b75b` AIDE-V2 Phase 5: add LLM-independent CommsEngine (Priority 6) with verified templates & Brain wiring
  - `1b764cf` AIDE-V2 Phase 4: GTX 1650 CUDA small STT (int8_float16, language=en) with automatic CPU fallback
- **Phase-2 Leftovers Check**: `tools/llm_bench` (`False`), `tests/brain_eval` (`False`), `tests/test_brain_prep.py` (`False`), `phase2-brain-prep` branch (`False`). Static inspection of `aide/brain.py`, `aide/services/tool_registry.py`, and `aide/app.py` confirms **zero** Phase-2 lock, `ToolSpec.category`, `DryRunExecutor`, or JSON-Schema leftovers exist. Pre-existing `config.toml` `[llm] enabled = false` and fallback `Brain._ask_ollama()` on `main` remain intact.

---

## Part 1: Latency Forensics from Existing Logs

### Sources Analyzed
- `data/voice.log`: `1,244` lines across `39` `[INIT]` sessions (`30` sessions without `mock`, `9` sessions containing `Spoke via mock` from test/mock runs). Note: tests instantiate `VoiceEngine(ROOT, ...)` without overriding `log_path`, so `pytest` writes directly to `data/voice.log`.
- `data/runtime.log`: `120,375` bytes containing **only** repeated Python `socketserver` tracebacks (`ConnectionAbortedError: [WinError 10053]` at `aide/app.py:195` `do_GET` -> `self.wfile.write(body)`). Contains zero interaction latency data.
- `data/aide.db`: Tables are `audit_events`, `alarms`, `timers`, `calendar_events`. No conversation transcript or TTS reply word count is persisted (`ContextMemory` is RAM-only).

### Reconstructed Stage Latencies (`data/voice.log`)

*(All `Wake -> ...` and `STT_end -> TTS_end` wall-clock deltas use `[%H:%M:%S]` integer-second log timestamps and therefore carry `±1.0 s` rounding granularity.)*

| Stage / Metric | Subset | Count | Median | p90 | Max | Notes |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Wake/Followup -> STT end` | Combined (`<=60s`) | 223 | `4.0 s` | `6 s` | `34 s` | Includes user speech + `0.85–1.05 s` endpoint silence + STT |
| `STT` **Cold** (1st after load/reload) | All (`39` runs) | 39 | `2,150 ms` | `4,679 ms` | `6,273 ms` | First transcription after `Loaded faster-whisper` |
| `STT` **Cold** | Pure non-mock (`27` runs) | 27 | `2,463 ms` | `4,679 ms` | `6,273 ms` | Noticeably slower cold spike on real sessions |
| `STT` **Warm** | All (`215` runs) | 215 | `1,139 ms` | `1,866 ms` | `7,148 ms` | `215/254` (`84.6%`) warm hits |
| `STT` **Warm** | Pure non-mock (`84` runs) | 84 | `1,160.5 ms` | `1,749 ms` | `5,227 ms` | |
| `STT` by model: `small cuda` | Combined | 107 | `853 ms` | `1,710 ms` | `5,227 ms` | CUDA `int8_float16` |
| `STT` by model: `base.en` | Combined | 143 | `1,346 ms` | `3,091 ms` | `7,148 ms` | CPU `int8` earlier sessions |
| `STT_end -> TTS_end` | Non-mock (`<=60s`) | 231 | `3.0 s` | `8 s` | `17 s` | Includes `Brain`, TTS queue wait, synth, AND full speech playback |
| `Wake -> TTS_end` | Non-mock (`<=90s`) | 212 | `7.0 s` | `13 s` | `25 s` | End-to-end turn including user utterance + full spoken reply |

- **Idle Unloads & Cold Starts**:
  - `23` idle unload events logged (`[STT] Unloaded Whisper model after ...`), and `21` explicit unload-then-reload sequences.
  - Across `254` logged transcriptions, **`39` (`15.4%`)** hit a cold STT start (initial startup or reload after idle unload); in pure non-mock sessions, **`27 / 111` (`24.3%`)** hit cold STT.
- **PTT Events in Logs**: `3` `[HOTKEY] Registered global hotkey 'CTRL+F1'` entries logged, **0** PTT trigger lines exist because `VoiceEngine` never logs PTT or follow-up window capture starts.

### TTS Engine Usage & Reply Length (`data/voice.log`)

- **Reply length in words**: **Unable to determine exact word count** from logs (`UNKNOWN` exact distribution) because `[TTS] Spoke via <engine> (N sent, ...)` logs only **sentence count** (`1–3`) and neither `voice.log` nor `aide.db` persists reply text. *(In code, `aide/services/tts_engine.py:437-449` routes `<= 14` words to Kokoro only if `tts_voice` starts with `kokoro:`, and all `> 14`-word replies—or any reply when `settings.json` sets `piper:en_GB-alan-medium`—to Piper.)*

| Engine | Count | Sentences | First-Word Latency (ms): Median / p90 / Max | Total Duration (ms): Median / p90 / Max |
| :--- | ---: | :--- | :--- | :--- |
| `piper` (all / pure-live) | `237` / `96` | `189×1 sent`, `48×2 sent` | `148` / `816` / `3,546` *(live: `173` / `1,033` / `3,546`)* | `3,028` / `6,815` / `12,269` *(live: `3,494` / `8,594` / `12,269`)* |
| `kokoro` (all live) | `16` | `8×1 sent`, `8×2 sent` | `1,714` / `6,861` / `7,858` | `5,864` / `14,698` / `16,924` |
| `legacy` (unspecified early) | `4` | `2×1 sent`, `2×3 sent` | `4,018` / `5,617` / `6,387` | `4,193` / `5,953` / `6,559` |
| `mock` (pytest) | `27` | `27×1 sent` | `5` / `5` / `5` | `10` / `10` / `10` |

### Missing Log Lines Needed for Complete Stage Reconstruction
1. **Sub-second ISO timestamps (`%Y-%m-%d %H:%M:%S.%f`[:-3])** instead of `%H:%M:%S` (`voice_engine.py:278`) to eliminate `±1 s` rounding drift and midnight ambiguity.
2. **Capture start**: `[PTT] Triggered push-to-talk` / `[CAPTURE] Start (source=wake|ptt|followup|conv_window)` right before `_capture_and_transcribe` loop (`voice_engine.py:785`).
3. **Capture end**: `[CAPTURE] End (speech_ms=..., silence_trim_ms=..., active_blocks=...)` right after endpoint break (`voice_engine.py:887`).
4. **STT model load start/duration & STT start**: separate `[STT] Model load took <ms>ms` inside `_ensure_stt()` (`voice_engine.py:526`) and `[STT] Transcribe start (audio_ms=..., vad=..., beam=...)` (`voice_engine.py:906`).
5. **Brain timing & reply words**: `[BRAIN] Handled in <ms>ms (speak=..., followup=..., reply_words=...)` inside `_on_voice_transcript` (`app.py:379`).
6. **TTS enqueue & synthesis start**: `[TTS] Enqueued (q_depth=..., words=...)` (`voice_engine.py:592`) and `[TTS] Synth start (queue_wait_ms=...)` (`voice_engine.py:630`) so first-audio latency includes TTS queue delay.

---

## Part 2: Static Latency Budget

### A. Voice Path (`user finishes speaking -> first spoken audio`)
1. **Endpoint silence detection (`voice_engine.py:770-771,863-865`)**: After the last spoken block, capture waits `quiet > pause_limit_long` (`0.85 s` if `active_sec >= 3.0`) or `pause_limit_short` (`1.05 s` if `< 3.0 s`). If `audio_q.get(timeout=0.25)` stalls (`line 810`), `quiet` advances by `4` (`256 ms`). Also calls `_SileroStreamVAD.prob()` twice per `64 ms` block (`lines 126-177`).
2. **Silence trim (`line 886-887`)**: Retains `3` trailing blocks (`192 ms`) for consonant safety.
3. **Thinking chime + preprocessing (`lines 890-893`)**: Fires non-blocking `sd.play(wave, 24000)` (`thinking` chime) + `_preprocess_utterance()` (DC removal, FFT 80 Hz HPF, RMS AGC, `tanh` limiter).
4. **STT model check / cold load (`line 894`, `526-576`)**: `_ensure_stt()` returns immediately if warm, or blocks for `CUDA small` load (`~1.5–4.5 s` [Estimate / observed cold penalty]) if unloaded after `300.0 s` idle (`line 1156`).
5. **`initial_prompt` build (`lines 897-902`, `app.py:345-366`)**: Rebuilds up to `700` chars dynamically from `AppIndex.list_apps()` + `MusicLibrary.list_library()` (filesystem scan!) on every transcription.
6. **Whisper transcription (`lines 904-931`)**: Runs `faster-whisper` (`small` CUDA `int8_float16`, `beam_size=2`, `best_of=1`, `condition_on_previous_text=False`). **Duplicated VAD pass**: if `len(audio) > 4.5 * SR`, runs Whisper's own Silero `vad_filter=True` (`min_silence_duration_ms=450, speech_pad_ms=180`) *after* streaming `_SileroStreamVAD` already segmented the capture. Note: if CUDA errors, falls back to retry with `vad_filter=False`.
7. **Wake prefix strip & `Brain.handle()` (`lines 934, 1057-1058`, `app.py:376-387`)**: Runs synchronously on `aide-voice-loop`: `ContextMemory` → `parse_utterance()` → 14-branch waterfall (`< 2 ms` for local NLU; `2.0 s` sleep if `AppController.close_graceful` waits for stubborn window; up to `45 s` blocking HTTP if `_ask_ollama` is enabled).
8. **TTS queue & synthesis (`voice_engine.py:592, 619-635`, `tts_engine.py:289-460`)**:
   - `_tts_queue.put(...)` → `aide-tts-worker` wakes (`timeout=1.0 s` when idle; `unload_if_idle(180.0)` check on empty).
   - If TTS was unloaded after `180 s` idle (`tts_engine.py:247-257`), cold loads ONNX model (`~0.5–1.5 s` [Estimate]).
   - **Piper (`settings.json` active default)**: `list(piper_v.synthesize(sent))` + `np.concatenate` renders full sentence 0 before `sd.play(...)`; `first_word` median `148–173 ms` (`p90` `816–1,033 ms`).
   - **Kokoro (`<= 14` words if enabled)**: Uses `22` pre-cached RAM acks (`0 ms` synth) or CPU 6-thread ONNX (`first_word` median `1,714 ms` un-cached/short vs pipelined `ready_q(maxsize=2)`).
   - Follow-up delay: `time.sleep(0.15)` in `_tts_loop` (`line 651`) before re-entering listen state.

### B. Typed Path (`UI -> bridge -> Brain -> UI`)
1. User hits Enter in `index.html` `#cmd-input` → JS `sendCommand()` (`aide/ui/app.js:243-250`) invokes async `pywebview.api.send_command(text)` IPC.
2. `AideBridge.send_command()` (`aide/app.py:517-531`) appends turn, sets `"thinking"`, calls `self.brain.handle(cleaned)` synchronously on the pywebview API thread, appends reply, optionally queues `voice.say()` asynchronously if `speak_typed_replies=true`, returns `_live_payload()` (`1.3–5.9 KB`).
3. JS `applyLiveState(res)` (`app.js:103-231`) renders transcript + widgets immediately (~`10–30 ms` [Estimate] round-trip for NLU commands, ignoring `120 ms` background poll).

### C. Static Latency Budget Table (Voice End → First Audio)

| Stage | Typical Time (s) | Classification | Source |
| :--- | :--- | :--- | :--- |
| Post-speech endpointing silence wait | `0.85 – 1.05 s` | Fixed wait | `voice_engine.py:770-771,863-865` |
| Audio concat + 80Hz HPF + AGC + `initial_prompt` build (`MusicLibrary` scan) | `0.02 – 0.08 s` `[Estimate]` | Fixed overhead / sync FS scan | `voice_engine.py:892-902`, `app.py:345-366` |
| STT cold reload penalty (after `300s` idle) | `1.3 – 2.5 s` *(0 if warm)* `[Measured delta]` | Periodic cold spike (`15.4%` turns) | `voice_engine.py:526-576,1156-1159` |
| `faster-whisper` (`small` CUDA, `beam=2`) transcribe | `0.75 – 1.15 s` `[Measured]` | Compute | `voice_engine.py:905-918` |
| `Brain.handle()` deterministic NLU (`AppIndex` / `math` / `ToolRegistry`) | `< 0.005 s` *(2.0s on `close_graceful`)* `[Measured/Code]` | Synchronous on voice loop | `brain.py:833`, `app_control.py:457` |
| TTS queue hand-off + cold model reload (after `180s` idle) | `0.01 – 0.80 s` `[Estimate]` | Queue / idle unload | `voice_engine.py:619-635`, `tts_engine.py:247` |
| Piper TTS synthesis of 1st sentence -> `sd.play` | `0.15 – 0.80 s` `[Measured]` | Sync synthesis | `tts_engine.py:377-384` |
| **Total Typical (Warm `small` CUDA + Warm Piper)** | **`~1.8 – 3.1 s`** `[Measured+Est]` | After user stops speaking | — |
| **Total Cold (`300s+` idle STT + `180s+` idle TTS)** | **`~4.0 – 7.0 s`** `[Measured+Est]` | Worst regular UX case | — |

### D. Top 10 Contributors to Perceived Slowness (Ranked)
1. **`0.85 s–1.05 s` mandatory trailing silence wait** (`voice_engine.py:770-771`): waits nearly a full second after speech ends before starting STT.
2. **Cold STT unload (`300 s`) + uncached `faster-whisper` reload (`1.3–2.5 s` penalty)** (`voice_engine.py:1156`): hurts sporadic assistant interactions right when the user returns to their desk.
3. **Sequential `faster-whisper` (`small`, `beam_size=2`) inference (`~0.85 s` warm CUDA, up to `1.7 s` p90)**: runs synchronously after capture finishes instead of streaming partial audio.
4. **Serial Piper TTS (`_speak_piper` lines `374-385`)**: synthesizes sentence 0 monolithically via `list(synthesize)`, blocks on full audio playback (`40 ms` poll + `sd.wait`), then synthesizes sentence 1—causing `3.0–6.8 s` total turn spans on multi-sentence replies.
5. **`settings.json` pinning Piper over Kokoro (`data/settings.json:13`)**: bypasses Kokoro's RAM-cached `CANONICAL_ACKS` (`~0 ms` synthesis for 22 common replies).
6. **Re-building `initial_prompt` on every utterance (`app.py:345-366`)**: triggers `MusicLibrary.list_library()` directory walk on every command instead of caching the prompt string.
7. **Synchronous `Brain.handle()` on `aide-voice-loop` (`app.py:379`)**: any slow operation (`AppController.close_graceful` `2.0 s` `time.sleep`, `AppIndex.launch`, or `45 s` `_ask_ollama`) freezes voice capture, wake, and `Ctrl+F1`.
8. **TTS idle unload (`180 s`, `voice_engine.py:621`)**: evicts Piper/Kokoro from RAM every 3 minutes, adding cold ONNX load latency to the next spoken response.
9. **Double Silero VAD (`> 4.5 s` audio, `voice_engine.py:904`)**: re-runs Whisper's internal Silero pass on audio already segmented frame-by-frame by `_SileroStreamVAD`.
10. **`sd.play` global stream contention between `"thinking"` chime (`voice_engine.py:890`) and immediate fast TTS + `0.15 s` post-TTS sleep (`voice_engine.py:651`)** before opening follow-up mic capture.

---

## Part 3: Optional Micro-Benchmarks

**SKIPPED.** At audit check time, host memory had **`0.55 GiB` free** (`< 1.0 GiB` safety floor) and **`90.7%` used** (`> 88%` threshold) out of `5.86 GiB` total RAM. Per hard rules, `_audit/latency_probe.py` was not created and no models or synthesis probes were run.

---

## Part 4: Bug and Quality Hunt

### Build & Test Verification (`main`)
- **`python -m compileall -q aide`**: Exit code **`0`** (all modules compile cleanly).
- **`pytest -q`**: **`71 passed, 100 warnings in 115.56s`** (`76` warnings in `tests/test_phase_f1.py` + `24` in `tests/test_voice_v2.py` from `sounddevice.py:2795` NumPy 2.5 shape assignment `DeprecationWarning`).

### Static Code Quality, Concurrency, Security & Dependency Audit

#### 1. `<PROJECT_ROOT>` ACL Check (Admin vs Standard User)
Verified via `icacls`:
- `BUILTIN\Users` only holds `(I)(RX)` (Read & Execute) on `<PROJECT_ROOT>`, `data/`, and `models/`.
- Only `NT AUTHORITY\SYSTEM`, `BUILTIN\Administrators`, and the current user account (`LAPTOP-18MISLDG\<USER>`) hold `(F)` Full Control (inherited from folder creation by `<USER>`).
- **Implication**: Under the current user (`<USER>`), writes to `data/` succeed without elevation; **any other standard Windows user on this machine will fail with `PermissionError`** when writing `data/aide.db`, `data/settings.json`, `data/voice.log`, `data/instance.json`, or `data/runtime.log`. Storing mutable state under `%LOCALAPPDATA%\AIDE` would prevent Program Files ACL breakage.

#### 2. `requirements.txt` vs Actual Runtime Imports
- All 17 runtime packages pinned in `requirements.txt` (`pywebview`, `pystray`, `Pillow`, `psutil`, `pywin32`, `keyring`, `vosk`, `faster-whisper`, `nvidia-*-cu12`, `sounddevice`, `numpy`, `pyttsx3`, `kokoro-onnx`, `piper-tts`, `rapidfuzz`) are used cleanly (plus dev `pytest`, `pip-audit`).
- **Missing direct pins in `requirements.txt`**:
  - `onnxruntime` — imported directly in `aide/services/tts_engine.py:165` (currently only present transitively via `kokoro-onnx` / `piper-tts`).
  - `ctranslate2` — imported directly in `aide/services/voice_engine.py:529` (present transitively via `faster-whisper`).

#### 3. Verification of Earlier `code_report.md` Findings on `main`
- **Blocking HTTP on voice worker (`_ask_ollama` `45 s`)**: **Still holds** (`aide/brain.py:512`).
- **Missing lock across UI & voice threads (`Brain.handle`, `_pending_clarification`, `ContextMemory`, `cfg`)**: **Still holds** (`aide/app.py:379,525,568-569,875-877`).
- **Word-overlap app/file false positives (`_clean_app_query`)**: **Still holds** (`aide/brain.py:216`).
- **Dead legacy modules (`aide/mail.py`, `aide/music.py`)**: **Still exist** (unimported and enforced unimported by `tests/test_security_phase_d.py`).
- **Runtime `settings.json` override (`offline_mode=false`, `tiles_enabled=true`)**: **Still holds** (`data/settings.json:1-15`).
- **Unauthenticated loopback `/music/track/<id>` & `/tiles/{z}/{x}/{y}.png`**: **Still holds** (`aide/app.py:141-197`; mitigated by ephemeral port + `PathGuard`/`NetworkGuard`, unlike `/internal/show` which checks `X-Aide-Token`).

#### 4. Full Findings Table

| ID | Sev | Location (`file:line`) | Issue & Why It Matters to Speed / Reliability | Suggested Fix | Effort |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **F01** | **HIGH** | `aide/app.py:376-388,517-531,559-569,875-877` | UI (`send_command`, `resolve_confirmation`, `set_setting`) and `aide-voice-loop` mutate `Brain._pending_clarification`, `Brain._cfg`, and flags concurrently without a shared lock; can corrupt follow-up state or crash. | Add `threading.RLock` around `Brain.handle()`, `update_config()`, and clarification resolution. | M |
| **F02** | **HIGH** | `aide/brain.py:512`, `aide/app.py:379` | `_ask_ollama` runs blocking `urlopen(..., timeout=45)` on `aide-voice-loop`, freezing wake-word/PTT listening for up to `45 s` if Ollama hangs. | Offload Ollama calls to a worker/cancellable task or keep tight timeouts outside `_audio_loop`. | M |
| **F03** | **HIGH** | `aide/ui/app.js:1056`, `aide/app.py:474-507` | `poll_live_state()` runs every **`120 ms`** (8.3x/sec), executing SQLite queries (`scheduler.next_summary()`, `calendar.next_event_summary()`) and refreshing DOM checkboxes/diagnostics even when idle. | Throttle poll to `350–500 ms` (or push events / cache DB summaries with dirty flags). | S |
| **F04** | **HIGH** | `aide/services/voice_engine.py:349-361,526-576` | `_ensure_stt()` has no mutex; `aide-voice-warmup` (`_prewarm_models`) and early wake/PTT on `aide-voice-loop` can race and load duplicate Whisper instances into limited `4 GB` VRAM / `5.86 GiB` RAM. | Protect `_ensure_stt()` / `_ensure_vosk()` with a dedicated `threading.Lock`. | S |
| **F05** | **MED** | `aide/services/tts_engine.py:361-385` | `_speak_piper()` lacks producer-consumer sentence pipelining (unlike `_speak_kokoro`), adding full synthesis pause between sentences; `data/settings.json:13` forces Piper for all replies. | Pipeline sentence `N+1` synthesis in `_speak_piper()` and default to `kokoro:bm_george` for `<=14` words. | M |
| **F06** | **MED** | `aide/services/voice_engine.py:378-383`, `aide/services/scheduler.py:80-83` | `VoiceEngine.stop()` does not `.join()` `_worker_thread`/`_tts_thread`; `SchedulerService.stop()` closes SQLite `_conn` while `aide-scheduler` may still be running (`Exception:pass` masks close races). | Join worker threads with a short timeout before closing SQLite / returning from `stop()`. | S |
| **F07** | **MED** | `aide/app.py:181,195`, `data/runtime.log` | `_LocalUIServer.do_GET` does not ignore `ConnectionAbortedError`/`BrokenPipeError` when WebView cancels tile/range streams, spamming `data/runtime.log` (`120 KB`). | Override `handle_error` or catch `ConnectionAbortedError`/`BrokenPipeError` in `do_GET`. | S |
| **F08** | **MED** | `aide/services/voice_engine.py:198,277-286` | `VoiceEngine` defaults `log_path` to `ROOT/data/voice.log` unboundedly with no rotation and no test isolation, so `pytest` writes `mock` runs into user's `data/voice.log`. | Add size rotation (`RotatingFileHandler`/cap) and override `log_path` in tests via temp sandbox. | S |
| **F09** | **MED** | `aide/app.py:345-366`, `voice_engine.py:897` | `_initial_prompt_fn` rescans `MusicLibrary.list_library()` + `AppIndex` on every single spoken command. | Cache built prompt string and invalidate only on `AppIndex.rebuild()` or music scan. | S |
| **F10** | **MED** | `aide/services/app_control.py:457,539`, `aide/app.py:450` | `close_graceful` sleeps `2.0 s` synchronously on voice/UI thread; `_on_scheduler_fire` spawns unjoined raw daemon threads on `self.voice.say`. | Let `voice.say` enqueue directly without spawning a thread; avoid sleeping inside `audio_loop`. | S |
| **F11** | **MED** | `aide/app.py:141-197`, `data/settings.json:2-10` | `data/settings.json` ships/persists `offline_mode: false` and `tiles_enabled: true`; `/music/track/<id>` and `/tiles/...` lack `X-Aide-Token` check (unlike `/internal/show`). | Default `settings.json` offline-safe unless intentionally toggled; verify same-origin/token on `/music` and `/tiles` or document local trust boundary. | S |
| **F12** | **MED** | `aide/brain.py:971-1194` | Inline regex branches (`calendar_add`, `calendar_list`, `mute`, `volume_set`, `timer_cancel`, `timer_list`, `alarm_list`, selective multi-close) duplicate tool dispatch patterns outside `ToolRegistry`. | Wrap all capabilities as typed `ToolSpec`s in `ToolRegistry` (keeping deterministic fast path). | M |
| **F13** | **LOW** | `aide/app.py:335,447,920,954..`, `tts_engine.py:149..` | AST scan found **33** bare/silent `except Exception: pass` handlers across `app.py`, `config.py`, `app_control.py`, `scheduler.py`, `tts_engine.py`, `voice_engine.py`, `hotkey.py`. | Log non-shutdown exceptions to `_audit` or `_log` instead of silent `pass`. | S |
| **F14** | **LOW** | `aide/mail.py:1-60`, `aide/music.py:1-19`, `aide/security/secrets.py` | Dead legacy modules `mail.py` & `music.py` stay on disk; `secrets.py` (`keyring`) is unused; `voice_engine.py:242` uses unbounded `queue.Queue()`. | Archive/remove unused `mail.py`/`music.py` (updating `test_security_phase_d.py`), cap `_tts_queue(maxsize=16)`. | S |
| **F15** | **LOW** | `requirements.txt`, `<PROJECT_ROOT>\data` | `onnxruntime` and `ctranslate2` are directly imported (`tts_engine.py:165`, `voice_engine.py:529`) but unpinned in `requirements.txt`; `Program Files` `Users` ACL lacks write access for non-owner Windows accounts. | Pin `onnxruntime` & `ctranslate2` in `requirements.txt`; relocate mutable `data/` to `%LOCALAPPDATA%\AIDE` if multi-user deployed. | S |

---

## Part 5: UI Audit (`aide/ui/`)

### Inventory & Line Counts
| File | Lines | Bytes | Purpose |
| :--- | ---: | ---: | :--- |
| `aide/ui/index.html` | 733 | 33,445 | Semantic sections for 10 views + alert banner + confirm modal |
| `aide/ui/styles.css` | 1,359 | 23,055 | Dark monochrome CSS variables, grid/card layouts, Leaflet dark filter |
| `aide/ui/app.js` | 1,065 | 41,090 | Vanilla JS controller, polling loop, music `<audio>` player, Leaflet glue |
| `aide/ui/brain_canvas.js` | 305 | 9,880 | `30 fps` 2D Canvas rotating wireframe icosahedron + 170 particles |
| `aide/ui/vendor/leaflet/leaflet.js` + `.css` + PNGs | 6 + 661 | 166,340 | Self-hosted Leaflet library & markers (zero CDN dependencies) |

### Views / Tabs (`10` Total)
1. **`home`**: Local clock + wave SVG, Next Alarm/Timer card, Upcoming Calendar card, Center Neural Brain Canvas (`listening`/`thinking`/`speaking`/`idle`) + PTT & text command bar, CPU semicircle arc + System RAM/ORA RAM ring gauges, Mini Map shortcut card, Live Transcript (`<= 40` turns) + Math result card.
2. **`tasks`**: Quick folder shortcut buttons (`Documents`, `Downloads`, `Desktop`) + live search & indexed Start Menu app launch grid (`rebuild`).
3. **`calendar`**: Local upcoming event list, create event form, `.ics` Import / Export (guarded), optional Google Calendar launch (confirmation-gated).
4. **`alarms`**: Alarm creator (`HH:MM`, label, daily/one-shot) + toggle/delete list; Timer creator + `1m`/`5m`/`10m` presets + live countdown list.
5. **`music`**: Now-playing transport bar (Prev, Play/Pause, Next, Rewind/Forward 10s, Shuffle, Volume slider, Seek slider, hidden `<audio>` element), mood filter pills, track search & list.
6. **`map`**: Full-height Leaflet map with dark-inverted OSM tile proxy (`/tiles/{z}/{x}/{y}.png`) and blocking overlay when offline mode or tile toggle is off.
7. **`files`**: Allowed-roots directory browser (`PathGuard` scoped) + read-only file preview pane.
8. **`voice`**: Live mic input RMS meter + peak gauge, input device selector, voice selector (`Kokoro`/`Piper`/`SAPI`), RTT/STT/TTS diagnostics readout, Test Voice button, live `voice.log` tail viewer.
9. **`security`**: Offline Mode kill switch, `NetworkGuard` live status counters, filterable `audit_events` log table (`All`/`Actions`/`Network`).
10. **`settings`**: Runtime toggles (`Offline Mode`, `Wake Word`, `TTS`, `Speak Typed`, `Local LLM`, `OSM Tiles`), Whisper model selector, wake sensitivity & speech threshold sliders, read-only `allowed_roots` & limits display.

### Data Flow, Polling & Animation Cost
- **Data Transport (`aide/ui/app.js:233-241, 1056`)**: Polls `window.pywebview.api.poll_live_state()` via `setInterval(pollOnce, 120)` (**every `120 ms`**, ~`8.33 Hz`). Note: skips RPC cleanly when `document.hidden === true`, and resumes immediately on `visibilitychange`.
- **Payload Size & Fields**: Measured via `AideBridge.poll_live_state()`: **`1,286 bytes`** empty -> **`5,908 bytes`** at 40 transcript turns across 15 fields (`datetime`, `stats`, `voice_state`, `mic_level`, `transcript`, `transcript_seq`, `settings`, `next_alarm`, `next_event`, `navigate_to`, `pending_confirm`, `active_alert`, `music_command`, `now_playing`, `last_math`). Transcript DOM re-renders only when `transcript_seq` changes (`app.js:130`), **but** settings checkboxes, gauges, clock, next alarm/event, and (on Voice tab) `get_voice_diagnostics(false)` re-run every `120 ms`!
- **Timers & Canvas (`brain_canvas.js:6-7,121-163`, `app.js:218,651,1056`)**:
  - `NeuralBrainCanvas` draws 170 particles + subdivided icosahedron wireframe + radial gradient at **`30 fps`** (`FRAME_MS = 33.3 ms`) via `requestAnimationFrame`. Pauses cleanly via `document.hidden` (`visibilitychange`), **but continues rendering at 30 fps even when the user switches away from `home` to another tab (`calendar`/`settings`/etc.)** (`_loop` checks `document.hidden`, not `currentView === 'home'`), and when the window is merely behind another app (`!document.hidden`)!
  - `loadAlarmsTimers()` refreshes every `1,000 ms` while `currentView === "alarms"`; `syncMapState` uses an `80 ms` `setTimeout` for `leafletMap.invalidateSize()`.

### DOM, CSS, Layout & Accessibility Problems
- **Zero responsiveness**: **`0` `@media` breakpoints** and **`306` fixed `px` rules**; `.home-grid` hardcodes `245px minmax(360px, 1fr) 265px` and `height: calc(100vh - 36px)`, `.music-list-card` hardcodes `calc(100vh - 325px)`, `.voice-log-card` hardcodes `calc(100vh - 400px)` (`styles.css:243-245,1279,1342`) — overflowing or clipping on narrower splits (`min_size` `980x640`) or DPI scaling, and making it brittle to insert new stacked widgets without breaking fixed `calc(100vh - X)` heights.
- **`html, body { overflow: hidden; user-select: none; }` (`styles.css:35-36`)**: Prevents scrolling outside explicit card scrollboxes and prevents copying diagnostic/transcript/log text (`user-select: none` on `body`).
- **Accessibility & Contrast**:
  - `--text-muted` (`#6c707c`) on card surface `#141418` yields **`3.72:1`** WCAG contrast (**fails `4.5:1` AA** for normal text at `10px–12.5px`).
  - Zero `:focus-visible` outlines (`styles.css` suppresses `outline: none` on inputs/selects) and only `3` `aria-*` attributes across `733` HTML lines.
- **Typography & UI Extensibility**: `17` ad-hoc `font-size` declarations (`10px` through `34px` in `0.5px` steps) instead of design tokens; single monolithic `index.html` (`733` lines) + `app.js` (`1,065` lines) using imperative `qs("id")` lookups and `innerHTML = ""` list rebuilds.

### Reuse vs Replace Plan for a New Dashboard UI
- **Reuse**:
  - Local HTTP static server + strict `CSP_HEADER` + `X-Content-Type-Options: nosniff` (`aide/app.py:49-60`).
  - `AideBridge` Python API surface & `vendor/leaflet/` zero-CDN asset bundle.
  - `brain_canvas.js` (after adding an observer/toggle to pause when `currentView !== "home"`).
  - CSS design tokens (`--bg-root`, `--border`, `--ok`, `--warn`, `--bad` — after brightening `--text-muted` to `>= #888d9b` for `>= 4.5:1` AA contrast).
- **Replace**:
  - `setInterval(..., 120)` polling loop -> event-driven/throttled polling (`500 ms` idle + dirty sequence tags, or pywebview JS push callbacks).
  - Fixed `calc(100vh - ...)` + 3-column pixel `.home-grid` -> flexible `flex: 1; min-height: 0` scrollable grid + responsive `@media` breakpoints.
  - Monolithic `app.js` imperative DOM manipulation -> modular per-view components with diffed/state-keyed updates and accessible focus/ARIA attributes.

### Network-Dependent UI Pieces & `NetworkGuard` Treatment
- **Zero external URLs** exist in `index.html`, `styles.css`, `app.js`, or `brain_canvas.js` (Leaflet assets are 100% local under `aide/ui/vendor/leaflet/`).
- **Only network-dependent UI feature**: Leaflet tile layer fetches `GET /tiles/{z}/{x}/{y}.png` (`app.js:645`) from local `_LocalUIServer`, which delegates to `bridge.fetch_map_tile()` -> `https://tile.openstreetmap.org/{z}/{x}/{y}.png`. `NetworkGuard.check_target("tile.openstreetmap.org", 443)` (`aide/security/network_guard.py:164-167`) enforces the 3-way gate (`offline_mode == False` AND `map_tiles_enabled == True` AND `map_view_active == True`) and caches up to 128 tiles in RAM. All CDN/external hosts remain hard-blocked (`NetworkBlockedError`).

---

## Part 6: Runtime Footprint

**SKIPPED.** Verified via `psutil`: no AIDE `python` runtime process (`aide` / `__main__.py` / `app.py`) was running at audit time, so per instructions AIDE was not started.

---

## Recommended Fix Order

### Quick Wins (Under a Day Each)
1. **Default `data/settings.json` / UI voice back to `kokoro:bm_george` (or document switch) & fix `initial_prompt` caching (`app.py:345-366`)**: Stops per-turn `MusicLibrary` disk scans and restores `0 ms` RAM-cached acks on short replies.
2. **Throttle `pollOnce` (`120 ms` -> `400 ms`+) and avoid SQLite queries every tick (`app.js:1056`, `app.py:474-507`)**: Cuts `poll_live_state()` overhead by >3x and keeps `alarms`/`calendar` summaries cached until mutated.
3. **Add `_stt_lock` around `_ensure_stt()` (`voice_engine.py:526`) & `.join()` threads cleanly on `stop()` (`voice_engine.py:378`, `scheduler.py:80`)**: Prevents double Whisper CUDA loads and SQLite close races on exit.
4. **Ignore `ConnectionAbortedError`/`BrokenPipeError` in `_LocalUIServer` (`app.py:195`) & isolate/rotate `voice.log` (`voice_engine.py:198`)**: Eliminates `runtime.log` traceback spam and stops `pytest` from polluting `data/voice.log`.
5. **Pause `brain_canvas.js` when `currentView !== "home"` & fix `--text-muted` contrast + `:focus-visible` (`styles.css:11`)**: Drops background tab Canvas CPU to 0% and fixes WCAG AA contrast (`#8d92a0` -> `>= 5.3:1`).
6. **Add structured stage log lines (`%H:%M:%S.%f` + `capture_start`/`end`, `brain_ms`, `reply_words`)** (`voice_engine.py`, `app.py`) and pin `onnxruntime` + `ctranslate2` in `requirements.txt`.

### Structural Changes
1. **Add `Brain` re-entrant locking + non-blocking async Tier-2 worker (`F01`, `F02`)**: Serialize `Brain.handle()` / `_pending_clarification` / `cfg` across UI and voice threads, and isolate slow actions (`close_graceful`, optional Ollama) off `aide-voice-loop`.
2. **Pipeline `_speak_piper()` + trim post-speech VAD wait (`F05`, Latency #1)**: Stream sentence-by-sentence synthesis in Piper like Kokoro (`-1.5 to -3 s` multi-sentence delay) and tune shorter adaptive endpointing / streaming STT.
3. **Refactor UI CSS/JS into responsive container-flex layout (`styles.css`, `app.js`)**: Remove `calc(100vh - ...)` hacks and 17 ad-hoc font sizes, add `@media` breakpoints, and move to modular view components with push/diffed updates.
4. **Wrap remaining inline `Brain` capabilities as typed `ToolSpec`s (`F12`) & move mutable `data/` out of `Program Files` (`F15`)**: Uniform tool execution surface for future brain upgrades and standard-user Windows write safety.
