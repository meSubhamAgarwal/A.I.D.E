# Machine Hardware, OS & Runtime Environment Audit (`_audit/system_report.md`)

**Audit Date:** 2026-12-05 (read-only inspection; zero packages installed, zero benchmarks or downloads run)  
**Project Root:** `<PROJECT_ROOT>`

---

## Executive Hardware & Environment Summary Table

| # | Category | Measured / Observed Value | Notes |
|---|---|---|---|
| 1 | **OS** | Microsoft Windows 11 Home Single Language, Version `10.0.26300`, Build `26300`, **64-bit** (`AMD64`) | Reported by `Win32_OperatingSystem` and `platform.platform()` |
| 2 | **CPU** | AMD Ryzen 5 5600H with Radeon Graphics — **6 cores**, **12 logical threads**, Base/Max clock **`3301 MHz`** (`3.30 GHz`) | `Win32_Processor` |
| 3 | **System RAM** | Total physical/usable: **`6,287,331,328 bytes` (`5.86 GiB` / `6.29 GB`)**; Observed during audit: **`5.22 GiB` used (`89.1%`), `0.64 GiB` (`655.7 MiB`) free**. Pure idle baseline (nothing extra open): **UNKNOWN** | Pure idle baseline cannot be measured during an active audit session while Antigravity IDE and OS background apps are running; total host RAM (`5.86 GiB`) is the primary constraint for hosting a local LLM alongside IDE/browser/UI. |
| 4 | **GPU & CUDA** | **Discrete:** `NVIDIA GeForce GTX 1650`, **`4096 MiB`** VRAM total (`3590 MiB` free, `349 MiB` used at probe time), Driver **`572.70`** (Windows version `32.0.15.7270`), CUDA Driver API `12.8`. **Integrated:** `AMD Radeon(TM) Graphics` (Driver `31.0.21921.13001`, `AdapterRAM` ~`2.00 GiB` shared). **CUDA Available to Project:** **Yes** (`ctranslate2` detects `1` CUDA device supporting `['float16', 'float32', 'int8', 'int8_float16', 'int8_float32']` after adding bundled `nvidia/*/bin` DLL directories). | Laptop uses dual hybrid graphics (AMD Radeon iGPU + NVIDIA GTX 1650 dGPU). |
| 5 | **Disk Free Space** | Drive `C:\` (project drive): **`277.14 GiB` free** (`197.58 GiB` used / `474.72 GiB` total) | Project lives on `<PROJECT_ROOT>` |
| 6 | **Python Versions** | System Python `3.12`: `C:\Users\<USER>\AppData\Local\Programs\Python\Python312\python.exe`<br>Windows Store alias `3.11`: `...\WindowsApps\PythonSoftwareFoundation.Python.3.11_...`<br>**Project Active Version:** Python **`3.12.4`** (64-bit, `MSC v.1940 AMD64`)<br>**Project Venv:** `<PROJECT_ROOT>\.venv` (`<PROJECT_ROOT>\.venv\Scripts\python.exe`) | Isolated per-project virtual environment |
| 7 | **Key Installed Packages** | See full package table below | Project venv has CUDA 12 runtime wheels (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cuda-nvrtc-cu12`), `faster-whisper`, `ctranslate2`, `onnxruntime`, `kokoro-onnx`, `piper-tts`, `vosk`, `pyttsx3`, `sounddevice`, `numpy`, `RapidFuzz`, `requests`. **`torch`, `transformers`, `ollama`, `llama-cpp-python` are NOT installed.** |
| 8 | **External Tools / Toolchains** | **Git:** `git version 2.44.0.windows.1`<br>**Node.js:** `v26.13.0`<br>**Ollama:** **not installed** (absent from PATH and `%LOCALAPPDATA%\Programs\Ollama`)<br>**ffmpeg:** **not installed**<br>**CUDA Toolkit (`nvcc`):** **not installed** (only pip runtime DLL packages are inside `.venv`)<br>**Visual C++ Build Tools / MSVC (`cl.exe` / Visual Studio):** **not installed** | Absence of MSVC/CUDA toolkit matters if considering building `llama-cpp-python` from source (pre-built wheels or standalone binaries like `llama.cpp` server / Ollama installer would be needed). |
| 9 | **Audio I/O Devices** | Default MME pair `[1, 4]`: **In Dev 1** `Microphone Array (Realtek(R) Au` (`44100 Hz`, 2 ch MME), **Out Dev 4** `Headphones (Nirvana Eutopia 2 A` (`44100 Hz`, 2 ch MME). Preferred WASAPI devices: **In Dev 15** `Microphone Array (Realtek(R) Audio)` (`48000 Hz`, 2 ch WASAPI), **Out Dev 12/13** `Speakers (Realtek(R) Audio)` / `Headphones (Nirvana Eutopia 2 ANC)` (`48000 Hz`, 2 ch WASAPI). Bluetooth HFP/WDM-KS headsets (`Nirvana Eutopia 2 ANC`, `boAt Rockerz 400`, `realme Buds Air7 Pro`, `SoundDrum P`) also enumerated at `8–16 kHz`. | Full 37-device list below |
| 10 | **Power Plan & AC State** | Active Power Scheme: **`Balanced`** (`GUID: 381b4222-f694-41f0-9685-ff5bb260df2e`), **Plugged In (`power_plugged=True`)**, Battery at `60%`. | Laptop is plugged into AC power on Balanced profile. |

---

## Detailed Python Package Inventory (`.venv` `pip list`)

### Highlighted Voice / AI / HTTP / Matching Libraries

| Requested Group | Package in `.venv` | Installed Version | Notes |
|---|---|---|---|
| `vosk` | `vosk` | `0.3.45` | Offline wake-word detection |
| `whisper` / `faster-whisper` | `faster-whisper` / `ctranslate2` | `1.2.1` / `4.9.1` | Plus `av 19.0.2`, `huggingface_hub 2.5.0`, `tokenizers 0.23.3` |
| CUDA runtime DLLs (pip wheels) | `nvidia-cublas-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cudnn-cu12` | `12.9.2.10`, `12.9.86`, `9.29.0.40` | Provides `cublas64_12.dll` / `cudnn*.dll` locally inside `.venv\Lib\site-packages\nvidia\` |
| `torch` | — | **Not installed** | — |
| `onnxruntime` | `onnxruntime` | `1.32.0` | CPU EP used by Kokoro-82M & Silero VAD; `onnxruntime-directml` is NOT installed |
| `pyttsx3` | `pyttsx3` / `piper-tts` / `kokoro-onnx` | `2.99` / `1.9.0` / `0.6.1` | Offline TTS stack (`phonemizer 3.6.0`, `espeakng-loader 0.2.4`) |
| `sounddevice` / `pyaudio` | `sounddevice` (`pyaudio` absent) | `0.5.6` | PortAudio wrapper (`cffi 2.1.1`) |
| `transformers` | — | **Not installed** | — |
| `ollama` | — | **Not installed** | Code uses stdlib `urllib.request` to `localhost:11434` if enabled |
| `llama-cpp` | — | **Not installed** | — |
| `requests` | `requests` | `2.34.2` | Installed as transitive dep (`urllib3 2.8.0`, `certifi 2026.11.20`), not imported in `aide/` |
| `numpy` | `numpy` | `2.5.5` | — |
| `rapidfuzz` | `RapidFuzz` | `3.14.7` | Fuzzy app/file/folder/track/music matching |

### Complete `pip list` Output (`88` packages)
`anyio 4.16.0`, `attrs 26.1.0`, `av 19.0.2`, `boolean.py 5.0`, `bottle 0.13.5`, `CacheControl 0.15.0`, `certifi 2026.11.20`, `cffi 2.1.1`, `charset-normalizer 3.5.3`, `click 8.5.1`, `cloudpickle 3.1.3`, `clr_loader 0.3.1`, `colorama 0.4.6`, `comtypes 1.5.0`, `ctranslate2 4.9.1`, `cyclonedx-python-lib 11.14.0`, `defusedxml 0.7.1`, `dlinfo 2.0.0`, `espeakng-loader 0.2.4`, `faster-whisper 1.2.1`, `filelock 4.3.2`, `flatbuffers 25.12.19`, `fsspec 2026.9.0`, `h11 0.16.0`, `hf-xet 1.8.0`, `httpcore2 2.17.1`, `httpx2 2.17.1`, `huggingface_hub 2.5.0`, `idna 3.21`, `iniconfig 2.3.1`, `jaraco.classes 3.4.0`, `jaraco.context 6.1.2`, `jaraco.functools 4.6.0`, `joblib 1.6.0`, `keyring 25.7.0`, `kokoro-onnx 0.6.1`, `license-expression 30.4.4`, `markdown-it-py 4.3.0`, `mdurl 0.1.2`, `more-itertools 11.2.1`, `msgpack 1.2.4`, `numpy 2.5.5`, `nvidia-cublas-cu12 12.9.2.10`, `nvidia-cuda-nvrtc-cu12 12.9.86`, `nvidia-cudnn-cu12 9.29.0.40`, `onnxruntime 1.32.0`, `packageurl-python 0.17.6`, `packaging 26.4`, `pathvalidate 3.3.1`, `phonemizer 3.6.0`, `pillow 13.0.0`, `pip 26.3`, `pip_api 0.0.35`, `pip_audit 2.10.1`, `pip-requirements-parser 32.0.1`, `piper-tts 1.9.0`, `platformdirs 4.14.9`, `pluggy 1.7.0`, `protobuf 7.36.2`, `proxy_tools 0.1.0`, `psutil 7.2.2`, `py-serializable 2.2.0`, `pycparser 3.12`, `Pygments 2.21.0`, `pyparsing 3.3.3`, `pypiwin32 223`, `pystray 0.19.5`, `pytest 9.2.0`, `pythonnet 3.2.1`, `pyttsx3 2.99`, `pywebview 6.2.1`, `pywin32 312`, `pywin32-ctypes 0.2.3`, `PyYAML 6.0.4`, `RapidFuzz 3.14.7`, `requests 2.34.2`, `rich 15.0.0`, `six 1.17.0`, `sortedcontainers 2.4.0`, `sounddevice 0.5.6`, `srt 3.5.3`, `tokenizers 0.23.3`, `tomli 2.5.0`, `tomli_w 1.2.0`, `tqdm 4.70.1`, `truststore 0.10.5`, `typing_extensions 4.16.0`, `urllib3 2.8.0`, `vosk 0.3.45`, `websockets 17.4`.

---

## Enumerated Windows Audio Devices (`sounddevice`)

Host APIs: `0: MME`, `1: Windows DirectSound`, `2: Windows WASAPI`, `3: Windows WDM-KS`.  
System default pair: `[1, 4]`.

| Index | Device Name | Host API | In Ch | Out Ch | Default SR (Hz) |
|---:|---|---|---:|---:|---:|
| 0 | `Microsoft Sound Mapper - Input` | MME | 2 | 0 | 44100.0 |
| 1 | `Microphone Array (Realtek(R) Au` *(Default In)* | MME | 2 | 0 | 44100.0 |
| 2 | `Headset (Nirvana Eutopia 2 ANC)` | MME | 1 | 0 | 44100.0 |
| 3 | `Microsoft Sound Mapper - Output` | MME | 0 | 2 | 44100.0 |
| 4 | `Headphones (Nirvana Eutopia 2 A` *(Default Out)* | MME | 0 | 2 | 44100.0 |
| 5 | `Speakers (Realtek(R) Audio)` | MME | 0 | 2 | 44100.0 |
| 6 | `Primary Sound Capture Driver` | Windows DirectSound | 2 | 0 | 44100.0 |
| 7 | `Microphone Array (Realtek(R) Audio)` | Windows DirectSound | 2 | 0 | 44100.0 |
| 8 | `Headset (Nirvana Eutopia 2 ANC)` | Windows DirectSound | 1 | 0 | 44100.0 |
| 9 | `Primary Sound Driver` | Windows DirectSound | 0 | 2 | 44100.0 |
| 10 | `Headphones (Nirvana Eutopia 2 ANC)` | Windows DirectSound | 0 | 2 | 44100.0 |
| 11 | `Speakers (Realtek(R) Audio)` | Windows DirectSound | 0 | 2 | 44100.0 |
| 12 | `Speakers (Realtek(R) Audio)` | Windows WASAPI | 0 | 2 | 48000.0 |
| 13 | `Headphones (Nirvana Eutopia 2 ANC)` | Windows WASAPI | 0 | 2 | 48000.0 |
| 14 | `Headset (Nirvana Eutopia 2 ANC)` | Windows WASAPI | 1 | 0 | 16000.0 |
| 15 | `Microphone Array (Realtek(R) Audio)` | Windows WASAPI | 2 | 0 | 48000.0 |
| 16–23 | Realtek HD Audio speakers / mic array / stereo mix / 2nd out | Windows WDM-KS | varies | varies | 44100–48000 |
| 24–27 | Bluetooth Hands-Free (`boAt Rockerz 400`, `Nirvana Eutopia 2 ANC`) | Windows WDM-KS | 0–1 | 0–1 | 8000 / 16000 |
| 28, 33, 36 | `Headphones ()` | Windows WDM-KS | 0 | 2 | 44100–48000 |
| 29–30 | Bluetooth Hands-Free (`realme Buds Air7 Pro`) | Windows WDM-KS | 0–1 | 0–1 | 16000.0 |
| 31–32 | Bluetooth Hands-Free (`SoundDrum P`) | Windows WDM-KS | 0–1 | 0–1 | 8000.0 |
| 34–35 | Nahimic virtual speakers (`Easy Surround`, `mirroring Wave Speaker`) | Windows WDM-KS | 0 | 8 / 2 | 44100–48000 |

---

## Hardware Implications for Designing a Local LLM Brain
1. **Strict Host RAM Ceiling (`5.86 GiB` total usable; `~0.64 GiB` free with IDE open):** Running a quantized LLM inside CPU RAM simultaneously alongside Windows 11 + WebView2 UI (`msedgewebview2.exe`) + `faster-whisper small` + `Kokoro-82M` + browser/IDE will trigger heavy paging unless either host apps are closed or the LLM fits cleanly in **GTX 1650 VRAM**.
2. **GTX 1650 `4096 MiB` VRAM Headroom (`~3590 MiB` currently free):** `faster-whisper small` (`int8_float16`) uses ~`305–349 MiB` VRAM (leaving **~`3.2–3.5 GiB` VRAM** free if Whisper stays loaded, or ~`3.5+ GiB` when Whisper unloads after `300 s` idle). A `1.5B–3B` 4-bit quantized (`Q4_K_M`) GGUF model (~`1.1–2.1 GiB` VRAM) can reside in VRAM **without overloading the `5.86 GiB` host RAM**, provided `CUDA` build of `llama-cpp-python` or `Ollama` / `llama-server` uses GPU offload (`n_gpu_layers=-1`).
3. **No MSVC / CUDA Compiler Installed:** Building C++ extensions like `llama-cpp-python` from source on this machine will fail without Build Tools + CUDA Toolkit; use either **Ollama standalone installer** (over existing localhost HTTP hook) or a **pre-built CUDA Windows wheel**.
