"""Configuration loader, explicit precedence tracking, .env/YAML loaders, and runtime log."""

from __future__ import annotations

import copy
import datetime
import json
import os
import pathlib
import threading
import tomllib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SETTINGS_PATH = DATA_DIR / "settings.json"
AUDIT_DB_PATH = DATA_DIR / "aide.db"
VOICE_LOG_PATH = DATA_DIR / "voice.log"
RUNTIME_LOG_PATH = DATA_DIR / "runtime.log"
ENV_PATH = ROOT / ".env"
YAML_CONFIG_PATH = ROOT / "config.yaml"

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_ROUTER_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_STRONG_GEMINI_MODEL = "gemini-3.6-flash"
CONFIG_PRECEDENCE = "settings.json > config.toml > defaults"
RUNTIME_LOG_MAX_BYTES = 1_048_576
RUNTIME_LOG_BACKUPS = 3
_RUNTIME_LOG_LOCK = threading.Lock()

# Explicit built-in fallback defaults (lowest precedence: settings.json > config.toml > defaults)
DEFAULTS: dict[str, Any] = {
    "name": "Jarvis",
    "security": {
        "offline_mode": True,
        "max_read_bytes": 65536,
        "cloud_fallback_enabled": False,
        "confirm_external_links": True,
    },
    "llm": {
        "enabled": False,
        "model": "llama3.2:3b",
        "host": "http://localhost:11434",
    },
    "cloud": {
        "enabled": False,
        "provider": "gemini",
        "model": "",
        "router_model": DEFAULT_ROUTER_GEMINI_MODEL,
        "strong_model": DEFAULT_STRONG_GEMINI_MODEL,
        "cache_ttl_sec": 120,
        "timeout_sec": 20,
        "strong_timeout_sec": 30,
        "probe_timeout_sec": 4,
        "daily_request_cap": 200,
        "max_output_tokens": 2048,
        "user_title": "sir",
        "humor": "dry",
        "show_results_panel": True,
        "live_web_enabled": True,
    },
    "files": {
        "allowed_roots": [],
        "default_save_folder": "Desktop",
        "default_list_folder": "documents",
    },
    "apps": {},
    "map": {
        "tiles_enabled": False,
        "place_search_enabled": False,
    },
    "voice": {
        "enabled": True,
        "wake_word_enabled": True,
        "wake_phrases": ["jarvis", "hey jarvis", "okay jarvis", "wake up jarvis"],
        "wake_sensitivity": 0.68,
        "ptt_hotkey": "ctrl+f1",
        "listen_timeout_sec": 5.0,
        "follow_up_window_sec": 8.0,
        "endpoint_silence_short_sec": 1.05,
        "endpoint_silence_long_sec": 0.85,
        "live_mode_enabled": False,
        "live_mode_silence_sec": 2.2,
        "live_mode_max_sec": 45.0,
        "live_mode_wait_sec": 25.0,
        "chimes_enabled": True,
        "stt_model": "small",
        "stt_device": "auto",
        "vosk_model_dir": "models/vosk-model-small-en-us-0.15",
        "whisper_cache_dir": "models/whisper",
        "kokoro_dir": "models/tts/kokoro",
        "piper_dir": "models/tts/piper",
        "speech_threshold": 0.014,
        "input_device": -1,
        "tts_enabled": True,
        "speak_typed_replies": False,
        "tts_voice": "kokoro:bm_george",
        "tts_rate": 175,
        "stt_idle_unload_sec": 1800,
        "tts_idle_unload_sec": 900,
    },
    "email": {
        "enabled": False,
        "address": "",
        "imap_host": "imap.gmail.com",
        "drafts_folder": "[Gmail]/Drafts",
    },
    "music": {
        "enabled": True,
        "library_root": "",
        "spotify_enabled": False,
    },
    "moods": {},
}


def log_runtime(category: str, message: str) -> None:
    """Append a structured, secret-free event line to data/runtime.log with 1 MB rotation."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    clean_cat = str(category or "RUNTIME").strip().upper()[:32]
    clean_msg = str(message or "").replace("\r", " ").replace("\n", " ").strip()[:500]
    line = f"[{stamp}] [{clean_cat}] {clean_msg}\n"
    with _RUNTIME_LOG_LOCK:
        try:
            log_path = RUNTIME_LOG_PATH
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists() and log_path.stat().st_size >= RUNTIME_LOG_MAX_BYTES:
                for idx in range(RUNTIME_LOG_BACKUPS, 0, -1):
                    src = log_path if idx == 1 else pathlib.Path(f"{log_path}.{idx - 1}")
                    dst = pathlib.Path(f"{log_path}.{idx}")
                    if src.exists():
                        if dst.exists():
                            dst.unlink()
                        src.replace(dst)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except Exception:
            pass


def load_dotenv(env_path: pathlib.Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load key=value pairs from .env into os.environ using stdlib only."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return {}
    path = env_path or ENV_PATH
    if not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            if not key:
                continue
            loaded[key] = val
            if override:
                os.environ[key] = val
            else:
                os.environ.setdefault(key, val)
    except Exception:
        pass
    return loaded


def _load_yaml_paths(yaml_path: pathlib.Path | None = None) -> dict[str, Any]:
    """Read local personal paths from config.yaml if present."""
    path = yaml_path or YAML_CONFIG_PATH
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict):
            paths = data.get("paths")
            return paths if isinstance(paths, dict) else {}
    except Exception:
        pass
    return {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _record_sources(
    sources: dict[str, str],
    data: dict[str, Any],
    source_name: str,
    prefix: str = "",
) -> None:
    for k, v in data.items():
        dotted = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            _record_sources(sources, v, source_name, dotted)
        else:
            sources[dotted] = source_name


def _apply_yaml_paths(
    cfg: dict[str, Any],
    paths: dict[str, Any],
    sources: dict[str, str] | None = None,
) -> None:
    if not paths:
        return
    files_sec = cfg.setdefault("files", {})
    if isinstance(paths.get("allowed_roots"), list):
        files_sec["allowed_roots"] = [str(p) for p in paths["allowed_roots"] if str(p).strip()]
        if sources is not None:
            sources["files.allowed_roots"] = "config.yaml"
    if paths.get("default_save_folder"):
        files_sec["default_save_folder"] = str(paths["default_save_folder"])
        if sources is not None:
            sources["files.default_save_folder"] = "config.yaml"
    if paths.get("default_list_folder"):
        files_sec["default_list_folder"] = str(paths["default_list_folder"])
        if sources is not None:
            sources["files.default_list_folder"] = "config.yaml"

    music_sec = cfg.setdefault("music", {})
    if "music_library_root" in paths and paths["music_library_root"]:
        music_sec["library_root"] = str(paths["music_library_root"])
        if sources is not None:
            sources["music.library_root"] = "config.yaml"

    voice_sec = cfg.setdefault("voice", {})
    for key in ("vosk_model_dir", "whisper_cache_dir", "kokoro_dir", "piper_dir"):
        if paths.get(key):
            voice_sec[key] = str(paths[key])
            if sources is not None:
                sources[f"voice.{key}"] = "config.yaml"


def get_assistant_name(cfg: dict[str, Any] | None) -> str:
    """Return configured assistant display name from config.toml."""
    raw = str((cfg or {}).get("name") or "").strip() if isinstance(cfg, dict) else ""
    return raw or str(DEFAULTS["name"])


def resolve_cloud_model(
    cfg: dict[str, Any] | None,
    sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return (effective_model_name, source) honoring settings.json > config.toml > default."""
    cl = (cfg or {}).get("cloud", {}) if isinstance(cfg, dict) else {}
    provider = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
    raw_model = str(cl.get("model", "") or "").strip()
    if raw_model:
        src = (sources or {}).get("cloud.model", "config.toml")
        return raw_model, src
    if provider == "gemini":
        return DEFAULT_GEMINI_MODEL, "default"
    return "", "default"


def resolve_cloud_model_for_tier(
    cfg: dict[str, Any] | None,
    *,
    tier: str = "router",
    sources: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return (model_name, source) for 'router' (light) or 'strong' (planning/research) tier."""
    cl = (cfg or {}).get("cloud", {}) if isinstance(cfg, dict) else {}
    provider = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
    if provider != "gemini":
        return resolve_cloud_model(cfg, sources)
    if tier == "strong":
        strong = str(cl.get("strong_model", "") or "").strip()
        if strong:
            return strong, (sources or {}).get("cloud.strong_model", "config.toml")
        base_model, base_src = resolve_cloud_model(cfg, sources)
        return base_model or DEFAULT_STRONG_GEMINI_MODEL, base_src
    router = str(cl.get("router_model", "") or "").strip()
    if router:
        return router, (sources or {}).get("cloud.router_model", "config.toml")
    base_model, base_src = resolve_cloud_model(cfg, sources)
    return base_model or DEFAULT_ROUTER_GEMINI_MODEL, base_src


def load_with_sources() -> tuple[dict[str, Any], dict[str, str]]:
    """Load config with explicit precedence (settings.json > config.toml > defaults) and track sources."""
    load_dotenv()
    cfg = copy.deepcopy(DEFAULTS)
    sources: dict[str, str] = {}
    _record_sources(sources, DEFAULTS, "default")

    toml_path = ROOT / "config.toml"
    if toml_path.is_file():
        with open(toml_path, "rb") as f:
            toml_cfg = tomllib.load(f)
        if isinstance(toml_cfg, dict):
            cfg = _deep_merge(cfg, toml_cfg)
            _record_sources(sources, toml_cfg, "config.toml")

    _apply_yaml_paths(cfg, _load_yaml_paths(), sources=sources)

    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            if isinstance(overrides, dict):
                # Do not let a blank cloud.model in settings.json erase config.toml's configured model
                cl_ovr = overrides.get("cloud")
                if isinstance(cl_ovr, dict) and str(cl_ovr.get("model") or "").strip() == "" and "model" in cl_ovr:
                    overrides = copy.deepcopy(overrides)
                    overrides["cloud"].pop("model", None)
                cfg = _deep_merge(cfg, overrides)
                _record_sources(sources, overrides, "settings.json")
        except Exception:
            pass

    cfg["name"] = get_assistant_name(cfg)
    if not str(cfg.get("name") or "").strip():
        sources["name"] = "default"
    return cfg, sources


def get_effective_config_report(
    cfg: dict[str, Any] | None = None,
    sources: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return a read-only, secret-free effective config table with value origins."""
    if cfg is None or sources is None:
        cfg, sources = load_with_sources()
    eff_model, model_src = resolve_cloud_model(cfg, sources)

    sec = cfg.get("security", {})
    cl = cfg.get("cloud", {})
    llm = cfg.get("llm", {})
    voice = cfg.get("voice", {})
    mp = cfg.get("map", {})
    files = cfg.get("files", {})
    music = cfg.get("music", {})

    rows = [
        ("name", get_assistant_name(cfg), sources.get("name", "default")),
        ("security.offline_mode", bool(sec.get("offline_mode", True)), sources.get("security.offline_mode", "default")),
        ("security.max_read_bytes", int(sec.get("max_read_bytes", 65536)), sources.get("security.max_read_bytes", "default")),
        ("cloud.enabled", bool(cl.get("enabled", False)), sources.get("cloud.enabled", "default")),
        ("cloud.provider", str(cl.get("provider", "gemini")), sources.get("cloud.provider", "default")),
        ("cloud.model", eff_model, model_src),
        ("cloud.daily_request_cap", int(cl.get("daily_request_cap", 200)), sources.get("cloud.daily_request_cap", "default")),
        ("cloud.timeout_sec", float(cl.get("timeout_sec", 20)), sources.get("cloud.timeout_sec", "default")),
        ("cloud.humor", str(cl.get("humor", "dry")), sources.get("cloud.humor", "default")),
        ("cloud.live_web_enabled", bool(cl.get("live_web_enabled", True)), sources.get("cloud.live_web_enabled", "default")),
        ("cloud.show_results_panel", bool(cl.get("show_results_panel", True)), sources.get("cloud.show_results_panel", "default")),
        ("llm.enabled", bool(llm.get("enabled", False)), sources.get("llm.enabled", "default")),
        ("llm.model", str(llm.get("model", "llama3.2:3b")), sources.get("llm.model", "default")),
        ("voice.wake_word_enabled", bool(voice.get("wake_word_enabled", True)), sources.get("voice.wake_word_enabled", "default")),
        ("voice.wake_phrases", list(voice.get("wake_phrases", [])), sources.get("voice.wake_phrases", "default")),
        ("voice.stt_model", str(voice.get("stt_model", "small")), sources.get("voice.stt_model", "default")),
        ("voice.tts_voice", str(voice.get("tts_voice", "")), sources.get("voice.tts_voice", "default")),
        ("voice.live_mode_enabled", bool(voice.get("live_mode_enabled", False)), sources.get("voice.live_mode_enabled", "default")),
        ("map.tiles_enabled", bool(mp.get("tiles_enabled", False)), sources.get("map.tiles_enabled", "default")),
        ("files.allowed_roots", list(files.get("allowed_roots", [])), sources.get("files.allowed_roots", "default")),
        ("files.default_save_folder", str(files.get("default_save_folder", "Desktop")), sources.get("files.default_save_folder", "default")),
        ("music.library_root", str(music.get("library_root", "")), sources.get("music.library_root", "default")),
    ]
    return [{"key": k, "value": v, "source": src} for k, v, src in rows]


def load() -> dict[str, Any]:
    """Load effective configuration using precedence: settings.json > config.toml > defaults."""
    cfg, _ = load_with_sources()
    return cfg


def save_override(section: str, key: str, value: Any) -> dict[str, Any]:
    """Persist a safe runtime setting toggle to data/settings.json without touching config.toml."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                current = loaded
        except Exception:
            current = {}
    sec = current.setdefault(section, {})
    if not isinstance(sec, dict):
        sec = {}
        current[section] = sec
    sec[key] = value
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)
    return load()
