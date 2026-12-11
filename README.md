# AIDE / Jarvis — Local-First Personal Desktop Assistant (Windows)

**Jarvis** (built on the `aide` Python package) is a local-first, security-hardened personal desktop assistant for Windows (`pywebview` + Python 3.12). Its display name and wake phrases are driven from a single source of truth (`name = "Jarvis"` in [config.toml](config.toml)). It combines deterministic offline desktop control, a low-latency local voice pipeline (Vosk wake word + `faster-whisper` STT + Kokoro/Piper neural TTS + continuous **Live Mode**), a 30 fps Canvas 2D neural brain UI, and an optional opt-in **Cloud Brain v1** tier (Gemini) with structured **Results** blocks, inline SVG charts, and safe local document saving.

> **For deep architectural study:** see [ARCHITECTURE.md](ARCHITECTURE.md), [SECURITY.md](SECURITY.md), and the audit reports in [`_audit/`](_audit/).

---

## Key Features

- **Hybrid 3-Tier Brain (`aide/brain.py`)**:
  - **Tier 0 (Offline Deterministic):** Fast regex + fuzzy NLU (`aide/services/nlu.py`), pronoun/context resolution (`ContextMemory`), compound task chains, math (`MathSkill`), Start Menu app launch/close, safe file browsing/saving/renaming, alarms/timers, calendar, and local music.
  - **Tier 1 (Local Instant & Optional Local LLM):** Instant composed British-English responses via `CommsEngine` (`aide/services/comms.py`), plus optional local Ollama chat (`llama3.2:3b`, off by default).
  - **Tier 2 (Opt-In Cloud Brain v1 — off by default):** Non-blocking async Gemini worker (`CloudBrainCoordinator`) with configurable assistant persona (`aide/services/persona.py`, reading `name` from `config.toml`), strict JSON schema validation & single-retry repair (`cloud_schema.py`), daily SQLite quota cap, and optional read-only public live data lookups (`live_data.py`).
- **Offline Voice Pipeline & Live Mode (`aide/services/voice_engine.py`, `aide/services/tts_engine.py`)**:
  - **Wake Word:** Continuous offline Vosk grammar (`"jarvis"`, `"hey jarvis"`, `"okay jarvis"`, `"wake up jarvis"` in `config.toml`) with pre-roll audio capture and TTS speaker echo suppression.
  - **Speech-to-Text:** `faster-whisper` (`small` default, `stt_device = "auto"` with GTX 1650 CUDA `int8_float16` -> CPU `int8` fallback, `HF_HUB_OFFLINE=1`).
  - **Text-to-Speech:** Kokoro-82M ONNX (`kokoro:bm_george`) with pre-cached canonical acknowledgements + pipelined Piper TTS + `pyttsx3` fallback.
  - **Push-to-Talk & Live Mode:** Global `ctrl+f1` PTT hotkey plus continuous turn-by-turn **Live Mode** (`live_mode_enabled`) with calm mid-sentence pause tolerance.
- **Visual Results Panel & Document Export (`aide/ui/results.js`, `aide/services/system_actions.py`)**:
  - Renders structured Cloud Brain `blocks` (`text` markdown-lite, `table` with verdict/note, and inline SVG `bar`/`line`/`pie` `chart`s) on the Home Results drawer and dedicated Results view.
  - Saves plans, tables, charts, and notes cleanly to `.txt`, `.md`, `.html`, or `.csv` inside `allowed_roots` (`PathGuard.write_document_safe`), and safely renames documents (`rename_document_safe`).
- **Apps, Alarms, Calendar, Music & Dark Map**:
  - Indexes Start Menu `.lnk` shortcuts and safe Windows built-ins (`calc.exe`, `notepad.exe`, `mspaint.exe`, `snippingtool.exe`) with zero `shell=True`.
  - Local SQLite scheduler (`aide/services/scheduler.py`) persists in the Windows System Tray on window close (`X`).
  - Private SQLite calendar (`aide/services/calendar_store.py`) with `.ics` import/export and confirmed Google Calendar link opening.
  - Local owned music library (`~/Music`, mood sub-folders) streamed strictly over loopback `127.0.0.1`.
  - Locally bundled Leaflet 1.9.4 dark map (`aide/ui/vendor/leaflet/`) with OpenStreetMap tiles disabled by default.
- **Security Dashboard & Guards (`aide/security/`)**:
  - Process-wide `NetworkGuard` (`socket` + DNS hook), strict `PathGuard` (traversal/UNC/ADS/symlink/NTFS-junction blocking), Windows Credential Manager secret storage (`keyring`), and SQLite audit log (`data/aide.db`).

*(Legacy v0.1 modules `aide/mail.py` and `aide/music.py` remain unimported and disabled.)*

---

## Repository Map

| Path | Purpose |
| :--- | :--- |
| [aide/app.py](aide/app.py) | `pywebview` window host, CSP-hardened UI loopback server, `AideBridge`, system tray |
| [aide/brain.py](aide/brain.py) | Tier-0/1/2 command router, compound chain splitter, confirmation state, `ToolRegistry` |
| [aide/config.py](aide/config.py) | `config.toml` + `data/settings.json` loader and validation |
| [aide/security/](aide/security/) | `network_guard.py`, `path_safety.py`, `secrets.py`, `audit.py` |
| [aide/services/](aide/services/) | Voice (`voice_engine.py`, `tts_engine.py`), NLU/Comms/Memory, Cloud Brain (`cloud_brain.py`, `cloud_llm.py`, `cloud_schema.py`, `persona.py`, `live_data.py`), Apps/Actions/Calendar/Scheduler/Music/Stats |
| [aide/ui/](aide/ui/) | Dark glass SPA (`index.html`, `app.js`, `styles.css`, `brain_canvas.js`, `results.js`, bundled `vendor/leaflet/`) |
| [tests/](tests/) | 116-test `pytest` suite covering security, voice, comms, performance, phases A–G1, and Cloud Brain |
| [tools/latency_report.py](tools/latency_report.py) | Voice pipeline millisecond latency breakdown reporter |
| [_audit/](_audit/) | Hardware, codebase, and performance audit reports (`system_report.md`, `code_report.md`, `audit_v2.md`) |

---

## Setup (Windows)

1. **Python 3.12+** (with Edge WebView2 Runtime, built into Windows 10/11).
2. Create a virtual environment and install pinned dependencies:
   ```powershell
   cd "<path-to-AIDE>"
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   Copy `config.example.yaml` to `config.yaml` and `.env.example` to `.env`, then fill in your local folder paths in `config.yaml`.
3. **One-time offline speech model setup** (only needed if `models/` is not already present):
   - Vosk small English model -> `models/vosk-model-small-en-us-0.15`
   - `faster-whisper` model (`small` default) -> `models/whisper`
   - Neural TTS voices (Kokoro ONNX / Piper) -> `models/tts/kokoro` and `models/tts/piper`
4. **Optional local AI chat (Ollama)**:
   - Install Ollama for Windows and run `ollama pull llama3.2:3b`.
   - Toggle **Local Ollama Chat** in AIDE **Settings** (off by default to conserve RAM).
5. **Optional Cloud Brain v1 (Gemini Free Tier — off by default)**:
   - Sign in to Google AI Studio and create a Gemini API key.
   - Set `GEMINI_API_KEY` in `.env` (or open AIDE **Settings -> Gemini Cloud API Key**, paste your key, and click **Save**). Default model: `gemini-3.8-flash`.
   - Toggling Cloud Brain ON clears **Offline Mode Kill Switch**; both can be toggled back anytime from **Settings** or **Security**.
   - **Privacy notice:** Google AI Studio's free tier may log submitted prompts/outputs. Never share personal, confidential, credential, or private file contents with Cloud Brain. AIDE keeps local apps/files/actions on Tier 0 and sends only the current utterance plus short Cloud-only history turns over port `443` while in-flight.

---

## Running AIDE

```powershell
cd "<path-to-AIDE>"
.\.venv\Scripts\python.exe -m aide
```

- Closing the window (`X`) minimizes AIDE to the **System Tray** so alarms and timers keep running.
- Right-click the tray icon and choose **Quit AIDE** to exit completely.

---

## Example Voice & Typed Commands
- `what time is it` / `what's today's date` / `what's 15% of 2400`
- `open calculator` / `open chrome` / `close notepad`
- `open folder downloads` / `list files in documents` / `read file notes`
- `save this plan to desktop` / `rename file notes.txt to project_plan.txt`
- `set timer for 5 minutes` / `set alarm for 7:30 am called morning`
- `show my calendar` / `add event Dentist tomorrow at 3 pm` / `open google calendar`
- `open music` / `play chill music` / `pause music` / `next song`
- `open map` / `start live mode` / `stop live mode`

---

## Configuration, Security & Tests
- **Configuration Precedence:** `data/settings.json` > `config.toml` (+ `config.yaml` local paths) > built-in `DEFAULTS` (see [aide/config.py](aide/config.py); visible read-only under **Settings -> Active Configuration**).
- Defaults live in [config.toml](config.toml) (`cloud.model = "gemini-3.8-flash"`, empty falls back to `DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"`); personal paths live in `config.yaml` (see [config.example.yaml](config.example.yaml)); secrets/API keys live in `.env` (see [.env.example](.env.example)); UI toggles persist in `data/settings.json`; audit logs, alarms, timers, and calendar events live in `data/aide.db`.
- Full security design and threat model: [SECURITY.md](SECURITY.md).
- Full module-by-module architecture guide: [ARCHITECTURE.md](ARCHITECTURE.md).

Run the test suite and dependency audit:
```powershell
cd "<path-to-AIDE>"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pip_audit
```

---

## Git Checkpoints & Recovery

Milestones are committed and tagged on `main` (and mirrored on GitHub `origin/main` and `origin/cloud-brain-v1`):

```powershell
cd "<path-to-AIDE>"
git tag -l
git log --oneline -n 20
```
