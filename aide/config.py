"""Configuration loader, .env loader, config.yaml path overrides, and runtime settings."""

from __future__ import annotations

import copy
import json
import os
import pathlib
import tomllib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SETTINGS_PATH = DATA_DIR / "settings.json"
AUDIT_DB_PATH = DATA_DIR / "aide.db"
VOICE_LOG_PATH = DATA_DIR / "voice.log"
ENV_PATH = ROOT / ".env"
YAML_CONFIG_PATH = ROOT / "config.yaml"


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


def _apply_yaml_paths(cfg: dict[str, Any], paths: dict[str, Any]) -> None:
    if not paths:
        return
    files_sec = cfg.setdefault("files", {})
    if isinstance(paths.get("allowed_roots"), list):
        files_sec["allowed_roots"] = [str(p) for p in paths["allowed_roots"] if str(p).strip()]
    if paths.get("default_save_folder"):
        files_sec["default_save_folder"] = str(paths["default_save_folder"])
    if paths.get("default_list_folder"):
        files_sec["default_list_folder"] = str(paths["default_list_folder"])

    music_sec = cfg.setdefault("music", {})
    if "music_library_root" in paths and paths["music_library_root"]:
        music_sec["library_root"] = str(paths["music_library_root"])

    voice_sec = cfg.setdefault("voice", {})
    for key in ("vosk_model_dir", "whisper_cache_dir", "kokoro_dir", "piper_dir"):
        if paths.get(key):
            voice_sec[key] = str(paths[key])


def load() -> dict[str, Any]:
    """Load .env, config.toml, config.yaml paths, and non-secret runtime settings."""
    load_dotenv()
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    _apply_yaml_paths(cfg, _load_yaml_paths())
    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            if isinstance(overrides, dict):
                cfg = _deep_merge(cfg, overrides)
        except Exception:
            pass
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
