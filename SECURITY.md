# AIDE Security Architecture & Verification

This document explains how AIDE / Jarvis protects your files, voice audio, credentials, and network privacy—and honestly describes what an in-app security layer **cannot** guarantee on its own.

---

## 1. Security Controls Implemented

1. **Local-Only by Default & Scoped App-Level Network Guard** (`aide/security/network_guard.py`)
   - Installs process-wide hooks on Python's `socket.socket.connect`, `socket.socket.connect_ex`, `socket.create_connection`, and `socket.getaddrinfo`.
   - All outbound connections and external DNS lookups fail with `NetworkBlockedError` unless explicitly allowed:
     - **AIDE UI & Music loopback server** (`127.0.0.1` ephemeral port).
     - **Local Ollama** (`localhost:11434`), **only** when `[llm] enabled = true`.
     - **OpenStreetMap tiles** (`tile.openstreetmap.org:443`), **only** when **all three** are true:
       1. `offline_mode` kill switch is **OFF**,
       2. `map_tiles_enabled` toggle is **ON**, and
       3. the **Map** view is currently open and visible.
     - **Cloud Brain v1** (`generativelanguage.googleapis.com:443` or `api.groq.com:443`), **only** when `offline_mode` is **OFF**, `[cloud] enabled = true`, and an actual request context (`allow_request_host(...)`) is actively in flight.
     - **Opt-In Public Live Data** (`LIVE_DATA_HOSTS`: `geocoding-api.open-meteo.com`, `api.open-meteo.com`, `rss.marketingtools.apple.com`, `en.wikipedia.org`, `api.duckduckgo.com`), **only** when `offline_mode` is **OFF**, `[cloud] enabled = true`, `[cloud] live_web_enabled = true`, and scoped per-request on port `443`.
   - **Strict UI Content-Security-Policy** (`aide/app.py`):
     `default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none';`
   - All UI assets (including Leaflet 1.9.4 in `aide/ui/vendor/leaflet/`) are bundled locally. There are no CDN calls or remote fonts.
   - Offline model enforcement (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `local_files_only=True`) prevents Hugging Face / Whisper from phoning home after initial model setup.

2. **Private Files Never Leave Your Device**
   - `[security] cloud_fallback_enabled` stays `false` and `[cloud] enabled` defaults to `false`; legacy v0.1 `aide/mail.py` and `aide/music.py` remain unimported and disabled.
   - Local Music (`aide/services/music_library.py`) only indexes owned audio files inside `[music] library_root` (`~/Music` by default) via a dedicated `PathGuard` and streams strictly over `127.0.0.1` (`media-src 'self'`); it never downloads or rips audio.
   - Local file contents, file listings, calendar entries, and audit logs are never included in Cloud Brain (`CloudBrainCoordinator`), Ollama, or map requests (verified by `tests/test_cloud_brain.py` and `tests/test_security_phase_d.py`).
   - Cloud Brain maintains a separate short Cloud-only turn history (`MAX_HISTORY_TURNS = 10`, `MAX_TURN_CHARS = 800`), isolated from local file reads and system logs.

3. **Strict Path Safety (Read, Write & Rename)** (`aide/security/path_safety.py`)
   - Only folders listed in `[files] allowed_roots` in `config.toml` (`~/Documents`, `~/Downloads`, `~/Desktop` by default) can be opened, listed, read, written, or renamed.
   - Blocks `..` traversal, UNC/device paths (`\\...`), Windows Alternate Data Streams (`file:stream`), and null bytes.
   - Resolves `os.path.realpath` and inspects every path component via `os.lstat` (`FILE_ATTRIBUTE_REPARSE_POINT`) to **block symlinks and Windows NTFS junctions (`mklink /J`)** escaping outside `allowed_roots`.
   - Blocks sensitive paths even if mistakenly added: `AppData`, `Windows`, `Program Files`, `Program Files (x86)`, `ProgramData`, `.ssh`, `.gnupg`, `.aws`, `.azure`, `.kube`, browser user profile directories, password manager folders, and AIDE's own `data/` and `models/` directories.
   - **Reads:** 64 KB read cap, allowlisted text extensions + `.ics`.
   - **Document Writes & Renames (`write_document_safe`, `rename_document_safe`):** Restricted to `allowed_roots`, allowlisted document extensions (`WRITABLE_DOC_EXTENSIONS = {".txt", ".md", ".html", ".csv"}`; `.ics` via `write_ics_safe`), capped at `MAX_WRITE_BYTES = 262144` (256 KB), prevents overwriting existing files on rename, and blocks reparse points/symlinks.

4. **No Unsafe Execution & Schema-Validated Cloud Output**
   - Zero `shell=True` calls anywhere in active code.
   - App launching (`aide/services/app_index.py`, `aide/services/app_control.py`) resolves Start Menu `.lnk` shortcuts and safe Windows built-ins (`calc.exe`, `notepad.exe`, `mspaint.exe`, `snippingtool.exe`), skipping uninstallers and raw shell binaries (`cmd.exe`, `powershell.exe`, `pwsh.exe`, `wscript.exe`, etc.).
   - `ToolRegistry` (`aide/services/tool_registry.py`) enforces allowlisted tool names, typed/bounded argument sanitization, and `risk_level = "confirm"` gating.
   - Cloud Brain (`aide/services/cloud_schema.py`) validates every model response against a strict JSON schema (`spoken` + up to 4 `text`/`table`/`chart` blocks), strips `<script>`/`<style>`/`<iframe>` and `javascript:`/`data:` URIs, enforces finite chart numbers, and caps daily requests via `data/aide.db`.
   - External browser actions (like **Open Google Calendar**) are blocked when `offline_mode = true` and require explicit UI confirmation when `offline_mode = false`.

5. **DOM / Prompt Injection Defense**
   - All file contents, chat messages, and Cloud Brain `Results` blocks/SVG charts (`aide/ui/results.js`, `aide/ui/app.js`) are rendered via `document.createElement`, `createElementNS`, and `textContent` (never `innerHTML`, `eval()`, or `window.evaluate_js()`).
   - File contents are tagged as `[Read-only file data: ...]` in `Brain` and are never parsed as commands or forwarded to an LLM.

6. **Credentials & Secrets** (`aide/security/secrets.py`)
   - Uses environment variables from `.env` (see `.env.example`, e.g. `GEMINI_API_KEY`, `GROQ_API_KEY`, `AIDE_EMAIL_ADDRESS`, `AIDE_EMAIL_PASSWORD`) with Windows Credential Manager fallback via `keyring` (`SERVICE_NAME = "AIDE"`). Secrets are scrubbed from error messages (`_scrub_secret`), and never written to `config.toml`, `config.yaml`, `data/settings.json`, or `data/aide.db`.

7. **Minimal UI Bridge & Local Audit Log** (`aide/app.py`, `aide/security/audit.py`)
   - Exposes a validated `AideBridge` object to `pywebview` with strict type/bounds checks.
   - Logs every action, file access, tool call, Cloud Brain request, and network attempt to `data/aide.db` (`audit_events` table), viewable and filterable on the **Security** tab alongside the master **Offline Mode Kill Switch**.

8. **Pinned Dependencies & Vulnerability Audit** (`requirements.txt`)
   - Top-level packages (including `onnxruntime` and `ctranslate2`) are pinned to exact versions and checked with `pip-audit`.

---

## 2. Layer 2: Windows Firewall Outbound Rule (Recommended for Strict Offline Use)

Because `NetworkGuard` operates inside Python, adding an OS-level Windows Defender Firewall rule gives you a strong second layer when running strictly offline.

**Important Windows detail:** A Python `.venv` launcher (`AIDE\.venv\Scripts\python.exe` or `pythonw.exe`) delegates execution to your base Python interpreter (`python.exe` / `pythonw.exe`). To block Python at the OS firewall level, create rules for both executables (note that blocking `python.exe` also affects `pip install` or other Python scripts until you temporarily disable the rule).

### Option A: PowerShell (Run PowerShell **as Administrator**)

```powershell
New-NetFirewallRule `
  -DisplayName "AIDE Block Python Outbound" `
  -Direction Outbound `
  -Program "C:\Users\<YOUR_USERNAME>\AppData\Local\Programs\Python\Python312\python.exe" `
  -Action Block `
  -Profile Any

New-NetFirewallRule `
  -DisplayName "AIDE Block Pythonw Outbound" `
  -Direction Outbound `
  -Program "C:\Users\<YOUR_USERNAME>\AppData\Local\Programs\Python\Python312\pythonw.exe" `
  -Action Block `
  -Profile Any
```

To temporarily allow `pip install`, Cloud Brain, or OpenStreetMap tiles:

```powershell
Disable-NetFirewallRule -DisplayName "AIDE Block Python Outbound"
Enable-NetFirewallRule -DisplayName "AIDE Block Python Outbound"
```

### Option B: Windows Defender Firewall GUI
1. Press `Win + R`, type `wf.msc`, press **Enter**.
2. Click **Outbound Rules** -> **New Rule...** -> **Program**.
3. Browse to `python.exe`, choose **Block the connection**, apply to Domain/Private/Public, and name it `AIDE Block Python Outbound`.

---

## 3. Honest Limitations (What Cannot Be Guaranteed)

- **Native C/C++ libraries & Edge WebView2 internals**: Python's `NetworkGuard` hooks Python's `socket` module. It cannot intercept raw Win32/Winsock calls made directly inside native C/C++ DLLs or inside Microsoft's `msedgewebview2.exe` process. The strict CSP (`default-src 'self'`) prevents AIDE's UI pages from loading remote assets, and a Windows Firewall rule blocks `python.exe` at the OS level, though `msedgewebview2.exe` is a shared Windows component.
- **External apps you launch**: Once AIDE launches an application (e.g., Chrome) or opens Google Calendar in your external browser after confirmation, that external app runs outside AIDE's sandbox.
- **Microphone while Wake Word is ON**: To detect configured wake phrases (`"jarvis"`, `"hey jarvis"`, `"okay jarvis"`, `"wake up jarvis"`), the microphone stream stays open in memory feeding Vosk's constrained grammar. No audio is written to disk or sent over the network, and turning Wake Word **OFF** closes the microphone stream completely except during Push-to-Talk.
- **Local machine trust**: AIDE assumes your Windows user account itself is not already compromised by malware or an admin attacker.
