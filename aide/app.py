"""AIDE Desktop Entrypoint: security guards, strict-CSP local UI, scheduler, calendar, and system tray."""

from __future__ import annotations

import datetime
import hmac
import http.server
import json
import os
import pathlib
import re
import secrets
import socketserver
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from collections import OrderedDict, deque
from typing import Any

# Enforce offline Hugging Face environment before importing voice/STT modules
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pystray
import webview
from PIL import Image, ImageDraw

from . import config
from .brain import Brain
from .security import secrets as key_store
from .security.audit import AuditLogger
from .security.network_guard import NetworkGuard
from .security.path_safety import PathAccessError, PathGuard
from .services.app_control import AppController
from .services.app_index import AppIndex
from .services.calendar_store import CalendarStore
from .services.cloud_brain import CloudBrainCoordinator, DEFAULT_GEMINI_MODEL
from .services.cloud_llm import provider_host
from .services.hotkey import GlobalHotkeyListener
from .services.music_library import MusicLibrary
from .services.scheduler import SchedulerService
from .services.stats import get_system_stats
from .services.system_actions import SystemActions, format_cloud_result_as_document
from .services.tool_registry import is_risky_tool
from .services.voice_engine import VoiceEngine

UI_DIR = pathlib.Path(__file__).resolve().parent / "ui"

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self'; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'none';"
)

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
}


_TILE_PATH_RE = re.compile(r"^/tiles/(\d{1,2})/(\d+)/(\d+)\.png$")
_MUSIC_TRACK_RE = re.compile(r"^/music/track/([0-9a-f]{16})$")
INSTANCE_INFO_PATH = config.DATA_DIR / "instance.json"


def _acquire_instance_lock(name: str = "Local\\AIDE_SingleInstance_Mutex") -> tuple[Any, bool]:
    """Acquire a Windows named mutex. Returns (handle, already_running)."""
    if os.name != "nt":
        return None, False
    import win32api  # type: ignore
    import win32event  # type: ignore
    import winerror  # type: ignore

    handle = win32event.CreateMutex(None, False, name)
    already = win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS
    if already:
        win32api.CloseHandle(handle)
        return None, True
    return handle, False


def _notify_existing_instance(info_path: pathlib.Path | None = None) -> bool:
    """Tell an already-running AIDE instance to show its window from tray."""
    p = info_path or INSTANCE_INFO_PATH
    if not p.is_file():
        return False
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
        port = int(info["port"])
        token = str(info["token"])
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/internal/show",
            data=b"{}",
            method="POST",
            headers={"X-Aide-Token": token, "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


class _LocalUIServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionAbortedError, BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _make_ui_handler(ui_root: pathlib.Path, bridge: "AideBridge", instance_token: str = ""):
    resolved_root = ui_root.resolve()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/internal/show" and instance_token:
                got = self.headers.get("X-Aide-Token", "")
                if hmac.compare_digest(got, instance_token):
                    bridge.show_main_window()
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                    return
            self.send_error(403)

        def do_GET(self) -> None:  # noqa: N802
            path_only = self.path.split("?", 1)[0]
            try:
                self._serve_get(path_only)
            except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                bridge.audit.log_action("http_get", path_only[:120], "error", str(exc)[:200])
                try:
                    self.send_error(500)
                except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError, OSError):
                    pass

        def _serve_get(self, path_only: str) -> None:
            # Validated local audio stream for owned music files (supports Range seeking)
            if music_match := _MUSIC_TRACK_RE.match(path_only):
                track_id = music_match.group(1)
                try:
                    file_path, mime = bridge.music.get_track_file(track_id)
                except PathAccessError:
                    self.send_error(403)
                    return
                size = file_path.stat().st_size
                range_hdr = self.headers.get("Range")
                start, end = 0, max(0, size - 1)
                status = 200
                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[6:].split(",", 1)[0].strip()
                    if "-" in spec:
                        s_str, e_str = spec.split("-", 1)
                        if s_str.isdigit():
                            start = min(int(s_str), max(0, size - 1))
                        if e_str.isdigit():
                            end = min(int(e_str), max(0, size - 1))
                        if end >= start and size > 0:
                            status = 206
                length = max(0, end - start + 1) if size > 0 else 0
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Security-Policy", CSP_HEADER)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if length > 0:
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                return

            # Validated local tile proxy for OpenStreetMap (strictly gated by NetworkGuard)
            if tile_match := _TILE_PATH_RE.match(path_only):
                z, x, y = map(int, tile_match.groups())
                status_code, body, content_type = bridge.fetch_map_tile(z, x, y)
                self.send_response(status_code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Security-Policy", CSP_HEADER)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            rel = path_only.lstrip("/")
            if not rel:
                rel = "index.html"
            if ".." in rel.split("/"):
                self.send_error(403)
                return
            target = (resolved_root / rel).resolve()
            if target != resolved_root and resolved_root not in target.parents:
                self.send_error(403)
                return
            if not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Security-Policy", CSP_HEADER)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def _build_tray_image() -> Image.Image:
    """Create a dark geometric icon for the Windows system tray."""
    img = Image.new("RGBA", (64, 64), (10, 10, 12, 255))
    draw = ImageDraw.Draw(img)
    pts = [(32, 6), (55, 19), (55, 45), (32, 58), (9, 45), (9, 19)]
    draw.polygon(pts, outline=(230, 232, 239, 255), fill=(24, 24, 30, 255), width=3)
    draw.ellipse((23, 23, 41, 41), outline=(230, 232, 239, 255), width=3)
    return img


class AideBridge:
    """Minimal validated Python-to-JS API exposed to pywebview (no eval)."""

    def __init__(self) -> None:
        self.cfg = config.load()
        _, self._cfg_sources = config.load_with_sources()
        self.audit = AuditLogger(config.AUDIT_DB_PATH)

        sec = self.cfg.get("security", {})
        llm = self.cfg.get("llm", {})
        cl = self.cfg.get("cloud", {})
        mp = self.cfg.get("map", {})

        self.network_guard = NetworkGuard(
            audit=self.audit,
            ollama_host=llm.get("host", "http://localhost:11434"),
            ollama_enabled=bool(llm.get("enabled", False)),
            offline_mode=bool(sec.get("offline_mode", True)),
            map_tiles_enabled=bool(mp.get("tiles_enabled", False)),
            cloud_enabled=bool(cl.get("enabled", False)),
            cloud_host=provider_host(str(cl.get("provider", "gemini"))),
            live_web_enabled=bool(cl.get("live_web_enabled", True)),
        )
        self.network_guard.install()

        self.path_guard = PathGuard(
            allowed_roots=self.cfg.get("files", {}).get("allowed_roots", []),
            audit=self.audit,
            internal_dirs=[config.DATA_DIR, config.MODELS_DIR],
            max_read_bytes=int(sec.get("max_read_bytes", 65536)),
        )
        self.app_index = AppIndex(self.cfg, self.audit)
        self.app_controller = AppController(self.app_index, self.audit)
        self.actions = SystemActions(self.app_index, self.path_guard, self.audit)
        self.scheduler = SchedulerService(
            config.AUDIT_DB_PATH,
            on_fire=self._on_scheduler_fire,
            log_fn=lambda msg: self.audit.log_action("scheduler", "scheduler", "error", msg),
        )
        self.calendar = CalendarStore(config.AUDIT_DB_PATH)
        self.music = MusicLibrary(
            self.cfg,
            self.audit,
            internal_dirs=[config.DATA_DIR, config.MODELS_DIR],
        )
        self._tl = threading.local()
        self.cloud_brain = CloudBrainCoordinator(
            audit=self.audit,
            network_guard=self.network_guard,
            key_getter=lambda: key_store.get_secret(key_store.GEMINI_API_KEY_NAME),
            on_result=self._on_cloud_result,
            on_error=self._on_cloud_error,
            tools_getter=lambda: self.brain.registry.to_gemini_declarations(),
            tool_executor=self._execute_cloud_tool,
        )
        self.brain = Brain(
            cfg=self.cfg,
            actions=self.actions,
            audit=self.audit,
            scheduler=self.scheduler,
            calendar=self.calendar,
            music=self.music,
            app_controller=self.app_controller,
            on_ui_navigate=self._queue_navigate,
            on_confirm_external=self._queue_confirm_external,
            on_music_command=self._queue_music_command,
            on_math_result=self._on_math_result,
            on_confirm_action=self._queue_confirm_action,
            on_cloud_dispatch=self._dispatch_cloud,
            on_cloud_cancel=self.cloud_brain.cancel_active,
            cloud_status_fn=self._get_cloud_status,
            cloud_quota_reached_fn=lambda: self.cloud_brain.is_quota_reached(self.cfg),
            is_music_active_fn=lambda: bool(self._now_playing.get("playing", False)),
            current_music_title_fn=lambda: str(self._now_playing.get("title") or ""),
            latest_draft_fn=self._get_latest_cloud_result,
            on_live_mode=self._on_brain_live_mode,
            on_force_mute=self._on_brain_force_mute,
        )

        self._lock = threading.Lock()
        self._transcript: deque[dict[str, str]] = deque(maxlen=40)
        self._transcript_seq = 0
        self._mic_level = 0.0
        self._voice_state = "idle"
        self._cached_stats: dict[str, Any] = get_system_stats()
        self._last_stats_ts = 0.0
        self._pending_nav: str | None = None
        self._pending_confirm: dict[str, Any] | None = None
        self._active_alert: dict[str, Any] | None = None
        self._music_seq = 0
        self._pending_music_cmd: dict[str, Any] | None = None
        self._now_playing: dict[str, Any] = {"title": "Nothing playing", "mood": "", "playing": False}
        self._last_math: dict[str, Any] | None = None
        self._last_cloud_result: dict[str, Any] | None = None
        self._cloud_result_seq = 0
        self._cloud_daily_used: int = self.audit.get_cloud_daily_count()
        self._window: webview.Window | None = None
        self._tray_icon: pystray.Icon | None = None
        self._tile_cache: OrderedDict[tuple[int, int, int], bytes] = OrderedDict()
        self._config_lock = threading.Lock()
        self._stt_prompt_key: tuple[int, int, str] | None = None
        self._stt_prompt_cache: str = ""
        self._cloud_key_saved: bool = self._refresh_cloud_key_saved()
        self.quit_requested = False

        self.voice = VoiceEngine(
            root_dir=config.ROOT,
            cfg=self.cfg,
            on_state=self._on_voice_state,
            on_level=self._on_mic_level,
            on_transcript=self._on_voice_transcript,
            initial_prompt_fn=self._build_stt_prompt,
            is_music_active_fn=lambda: bool(self._now_playing.get("playing", False)),
        )
        self.assistant_name = str(self.cfg.get("name") or "Jarvis").strip() or "Jarvis"
        self.hotkey = GlobalHotkeyListener(
            hotkey=str(self.cfg.get("voice", {}).get("ptt_hotkey", "ctrl+f1")),
            on_trigger=self.push_to_talk,
            log_fn=self.voice._log,
        )
        self._append_turn(
            self.assistant_name,
            f"Ready. Say '{self.assistant_name}', press Ctrl+F1, or type a command.",
        )
        self.audit.log_action("startup", self.assistant_name, "allowed", f"{self.assistant_name} runtime initialized")
        eff_m, eff_src = config.resolve_cloud_model(self.cfg, self._cfg_sources)
        config.log_runtime("STARTUP", f"assistant={self.assistant_name} precedence={config.CONFIG_PRECEDENCE} cloud_model={eff_m or 'unset'} source={eff_src}")
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            self.run_startup_cloud_probe(async_run=True)

    def run_startup_cloud_probe(self, *, async_run: bool = False) -> dict[str, Any] | None:
        """Run one tiny startup test call (background thread in live app, sync when requested)."""
        if async_run:
            t = threading.Thread(
                target=self.cloud_brain.probe_startup,
                args=(self.cfg,),
                name="aide-cloud-probe",
                daemon=True,
            )
            t.start()
            return None
        return self.cloud_brain.probe_startup(self.cfg)

    def attach_window(self, window: webview.Window) -> None:
        self._window = window

    def show_main_window(self) -> None:
        if self._window is None:
            return
        try:
            self._window.show()
            self._window.restore()
        except Exception as exc:
            self.audit.log_action("window_show", self.assistant_name, "error", f"Show/restore failed: {exc}")

    def attach_tray(self, icon: pystray.Icon) -> None:
        self._tray_icon = icon

    def _append_turn(self, who: str, text: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._transcript.append({"who": who, "text": text, "time": ts})
            self._transcript_seq += 1

    def _build_stt_prompt(self) -> str:
        """Build a concise offline STT initial_prompt, cached until apps/music versions change."""
        key = (self.app_index.version, self.music.version, self.assistant_name)
        with self._lock:
            if self._stt_prompt_key == key and self._stt_prompt_cache:
                return self._stt_prompt_cache
        all_names = [a["name"] for a in self.app_index.list_apps()]
        priority_keys = ("whatsapp", "spotify", "word", "excel", "store", "quick share", "calculator", "chrome", "notepad")
        prioritized = [n for n in all_names if any(k in n.lower() for k in priority_keys)]
        apps = list(dict.fromkeys([*prioritized[:16], *all_names[:14]]))[:24]
        folders = [r.name for r in self.path_guard.allowed_roots if r.name]
        lib = self.music.list_library()
        moods = lib.get("moods", [])
        songs = [t["title"].split(" (")[0].split(" - ")[0] for t in lib.get("tracks", [])[:15]]
        parts = [f"{self.assistant_name} commands."]
        if folders:
            parts.append("Folders: " + ", ".join(folders) + ".")
        if apps:
            parts.append("Apps: " + ", ".join(apps) + ".")
        if moods:
            parts.append("Moods: " + ", ".join(moods) + ".")
        if songs:
            parts.append("Songs: " + ", ".join(songs) + ".")
        built = " ".join(parts)[:700]
        with self._lock:
            self._stt_prompt_key = key
            self._stt_prompt_cache = built
        return built

    def _on_voice_state(self, state: str) -> None:
        with self._lock:
            self._voice_state = state

    def _on_mic_level(self, level: float) -> None:
        with self._lock:
            self._mic_level = float(level)

    def _on_voice_transcript(self, text: str) -> None:
        self._append_turn("You", text)
        self._on_voice_state("thinking")
        self._tl.cloud_speak = True
        try:
            reply, should_speak, expects_followup, keep_open, brain_ms, route = self.brain.handle_with_state(text)
        finally:
            self._tl.cloud_speak = False
        reply_words = len((reply or "").split())
        self.voice.log_event("BRAIN", f"handled_ms={brain_ms} reply_words={reply_words} route={route}")
        if route == "cloud_pending":
            return
        self._append_turn(self.assistant_name, reply)
        conv_win = bool(
            (keep_open or self.voice.live_mode)
            and not self.voice.muted
            and not expects_followup
            and route not in ("voice_quiet", "farewell", "live_mode_off", "play_music", "force_mute")
        )
        if should_speak or expects_followup:
            self.voice.say(reply, follow_up=expects_followup, conv_window=conv_win)
        elif conv_win:
            self.voice.open_followup_window()

    def _on_brain_live_mode(self, enabled: bool) -> None:
        self.voice.set_live_mode(bool(enabled))

    def _on_brain_force_mute(self, enabled: bool) -> None:
        self.voice.set_muted(bool(enabled))
        if self._tray_icon is not None:
            try:
                self._tray_icon.update_menu()
            except Exception:
                pass

    def _get_latest_cloud_result(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_cloud_result) if self._last_cloud_result else None

    def _dispatch_cloud(
        self,
        utterance: str,
        auto_save: dict[str, str] | None = None,
    ) -> tuple[bool, str, str]:
        speak = bool(getattr(self._tl, "cloud_speak", self.voice.speak_typed))
        accepted, ack, route = self.cloud_brain.submit(
            utterance,
            self.cfg,
            speak_reply=speak,
            auto_save=auto_save,
        )
        if accepted:
            with self._lock:
                self._cloud_daily_used = self.audit.get_cloud_daily_count()
        return accepted, ack, route

    def _execute_cloud_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a registry tool from the Cloud LLM loop with risk gating and security guards."""
        with self.brain.lock:
            spec = self.brain.registry.get(name)
            if spec is None:
                self.audit.log_action("tool_call", str(name), "blocked", "unknown tool")
                return {
                    "ok": False,
                    "needs_confirm": False,
                    "output": f"Blocked: '{name}' is not an allowlisted tool.",
                }
            safe_args = dict(args) if isinstance(args, dict) else {}
            if is_risky_tool(name, spec):
                arg_preview = ", ".join(f"{k}={str(v)[:60]}" for k, v in safe_args.items()) or "no args"
                self.audit.log_action("tool_call", name, "confirm_required", f"args={list(safe_args.keys())}")
                self._queue_confirm_action(
                    "cloud_tool",
                    f"Confirm {name.replace('_', ' ').title()}",
                    f"{self.assistant_name} wants to run '{name}' ({arg_preview}). Allow this action?",
                    {"tool": name, "args": safe_args},
                )
                return {
                    "ok": False,
                    "needs_confirm": True,
                    "output": f"Confirmation required before executing '{name}'. I have asked the user to confirm.",
                }
            res = self.brain.registry.execute(name, safe_args, confirmed=False)
            if res.needs_confirm:
                self._queue_confirm_action(
                    "cloud_tool",
                    f"Confirm {name.replace('_', ' ').title()}",
                    f"{self.assistant_name} wants to run '{name}'. Allow this action?",
                    {"tool": name, "args": safe_args},
                )
            ok = bool(res.ok) and not str(res.output).startswith("Blocked:")
            return {
                "ok": ok,
                "needs_confirm": bool(res.needs_confirm),
                "output": str(res.output),
            }

    def _on_cloud_result(self, result: dict[str, Any]) -> None:
        spoken = str(result.get("spoken", "")).strip()
        if not spoken:
            return
        already_saved = any(
            t.get("name") == "save_document" and t.get("ok")
            for t in (result.get("tools_used") or [])
            if isinstance(t, dict)
        )
        auto_save = result.get("auto_save")
        if isinstance(auto_save, dict) and not already_saved:
            try:
                ext = str(auto_save.get("ext") or ".txt")
                doc_title = str(auto_save.get("title") or result.get("query") or f"{self.assistant_name} Notes")
                doc_body = format_cloud_result_as_document(
                    title=doc_title,
                    query=str(result.get("query") or ""),
                    spoken=spoken,
                    blocks=list(result.get("blocks") or []),
                    ext=ext,
                    assistant_name=self.assistant_name,
                )
                default_save = str(self.cfg.get("files", {}).get("default_save_folder") or "")
                saved = self.actions.save_document(
                    doc_title,
                    doc_body,
                    folder_name=str(auto_save.get("folder") or default_save),
                    ext=ext,
                )
                self.brain.memory.set_entity("file", saved.name)
                self.brain.memory.set_entity("last_saved_path", str(saved))
                self.brain.memory.set_entity("folder", saved.parent.name)
                result = dict(result)
                result["saved_path"] = str(saved)
                result["saved_name"] = saved.name
                result["spoken"] = f"{spoken} Saved {saved.name} to your {saved.parent.name} folder."
                spoken = result["spoken"]
            except PathAccessError as exc:
                result = dict(result)
                result["spoken"] = f"{spoken} (Could not save file: {exc})"
                spoken = result["spoken"]
        with self._lock:
            self._last_cloud_result = result
            self._cloud_result_seq += 1
        self._append_turn(self.assistant_name, spoken)
        music_started = any(
            t.get("name") == "play_music" and t.get("ok")
            for t in (result.get("tools_used") or [])
            if isinstance(t, dict)
        )
        if result.get("speak"):
            self.voice.say(spoken, conv_window=not (music_started or self.voice.muted))
        else:
            self._on_voice_state("muted" if self.voice.muted else "idle")

    def _on_cloud_error(self, message: str, speak_reply: bool) -> None:
        self._append_turn(self.assistant_name, message)
        if speak_reply:
            self.voice.say(message, conv_window=True)
        else:
            self._on_voice_state("idle")

    def _get_cloud_status(self) -> tuple[bool, str]:
        sec = self.cfg.get("security", {}) if isinstance(self.cfg, dict) else {}
        cl = self.cfg.get("cloud", {}) if isinstance(self.cfg, dict) else {}
        if not bool(cl.get("enabled", False)):
            return False, "Cloud Brain is turned off in Settings."
        if bool(sec.get("offline_mode", True)):
            return False, "Offline Mode is active right now."
        if not self._cloud_key_saved:
            return False, "No Gemini API key is saved in Settings yet."
        return True, "Connected"

    def _queue_navigate(self, view_name: str) -> None:
        with self._lock:
            self._pending_nav = view_name

    def _queue_music_command(self, cmd: str, tracks: list[dict[str, Any]], mood: str) -> None:
        with self._lock:
            self._music_seq += 1
            self._pending_music_cmd = {
                "seq": self._music_seq,
                "command": cmd,
                "tracks": tracks,
                "mood": mood,
            }
            if cmd == "play_queue" and tracks:
                t0 = tracks[0] if isinstance(tracks[0], dict) else {}
                self._now_playing = {
                    "title": str(t0.get("title") or t0.get("full_title") or "Playing")[:140],
                    "mood": str(mood or "")[:40],
                    "playing": True,
                }
            elif cmd == "stop":
                self._now_playing = {"title": "Nothing playing", "mood": "", "playing": False}
            elif cmd == "resume":
                self._now_playing["playing"] = True

    def _queue_confirm_external(self, kind: str, target: str) -> None:
        with self._lock:
            self._pending_confirm = {
                "id": uuid.uuid4().hex[:12],
                "kind": kind,
                "target": target,
                "title": "Open External Browser?",
                "message": f"{self.assistant_name} wants to open {target} in your default web browser. Allow this outbound action?",
            }

    def _on_math_result(self, res: dict[str, Any]) -> None:
        with self._lock:
            self._last_math = dict(res)

    def _queue_confirm_action(
        self, kind: str, title: str, message: str, data: dict[str, Any]
    ) -> None:
        with self._lock:
            self._pending_confirm = {
                "id": uuid.uuid4().hex[:12],
                "kind": kind,
                "target": str(data.get("app_name", kind)),
                "title": title,
                "message": message,
                "data": dict(data),
            }

    def _on_scheduler_fire(self, alert: dict[str, Any]) -> None:
        kind = alert.get("kind", "alarm").title()
        label = alert.get("label", "Alert")
        msg = f"{kind}: {label}"
        with self._lock:
            self._active_alert = {
                "id": uuid.uuid4().hex[:10],
                "kind": alert.get("kind", "alarm"),
                "label": label,
                "message": msg,
                "ts": time.time(),
            }
        self._append_turn(self.assistant_name, f"[Alert] {msg}")
        self.audit.log_action(f"{alert.get('kind', 'alarm')}_fired", label, "allowed", msg)
        if self._tray_icon is not None:
            try:
                self._tray_icon.notify(msg, f"{self.assistant_name} {kind}")
            except Exception as exc:
                self.audit.log_action("tray_notify", label, "error", f"Tray notification failed: {exc}")
        if self.voice.state == "idle":
            self.voice.say(msg, priority=True)

    def _settings_payload(self) -> dict[str, Any]:
        sec = self.cfg.get("security", {})
        v = self.cfg.get("voice", {})
        llm = self.cfg.get("llm", {})
        cl = self.cfg.get("cloud", {})
        mp = self.cfg.get("map", {})
        eff_model, model_source = config.resolve_cloud_model(self.cfg, getattr(self, "_cfg_sources", None))
        cloud_enabled = bool(cl.get("enabled", False))
        offline_mode = bool(sec.get("offline_mode", True))
        key_saved = bool(self._cloud_key_saved)
        cap = max(1, int(cl.get("daily_request_cap", 200)))
        used = int(self.audit.get_cloud_daily_count())
        self._cloud_daily_used = used
        last_err = self.cloud_brain.get_last_error()
        if not cloud_enabled:
            cloud_state = "disabled"
        elif offline_mode:
            cloud_state = "offline_mode"
        elif not key_saved:
            cloud_state = "key_missing"
        elif used >= cap:
            cloud_state = "quota_reached"
        elif last_err is not None:
            cloud_state = "error"
        elif (cap - used) <= max(5, int(cap * 0.1)):
            cloud_state = "quota_low"
        else:
            cloud_state = "connected"
        return {
            "assistant_name": self.assistant_name,
            "offline_mode": offline_mode,
            "wake_word_enabled": bool(v.get("wake_word_enabled", True)),
            "tts_enabled": bool(v.get("tts_enabled", True)),
            "speak_typed_replies": bool(v.get("speak_typed_replies", False)),
            "input_device": int(v.get("input_device", -1)),
            "wake_sensitivity": float(v.get("wake_sensitivity", 0.68)),
            "speech_threshold": float(v.get("speech_threshold", 0.014)),
            "tts_voice": str(v.get("tts_voice", "")),
            "llm_enabled": bool(llm.get("enabled", False)),
            "cloud_enabled": cloud_enabled,
            "cloud_provider": str(cl.get("provider", "gemini")),
            "cloud_model": eff_model or DEFAULT_GEMINI_MODEL,
            "cloud_model_source": model_source,
            "cloud_connected": bool(cloud_enabled and not offline_mode and key_saved),
            "cloud_status_state": cloud_state,
            "cloud_last_error": last_err,
            "cloud_startup_probe": self.cloud_brain.get_startup_probe(),
            "cloud_humor": str(cl.get("humor", "dry")),
            "cloud_user_title": str(cl.get("user_title", "sir")),
            "cloud_results_enabled": bool(cl.get("show_results_panel", False)),
            "cloud_live_web_enabled": bool(cl.get("live_web_enabled", True)),
            "cloud_daily_cap": cap,
            "cloud_daily_used": used,
            "cloud_key_saved": key_saved,
            "map_tiles_enabled": bool(mp.get("tiles_enabled", False)),
            "place_search_enabled": bool(mp.get("place_search_enabled", False)),
            "stt_model": v.get("stt_model", "tiny.en"),
            "live_mode_enabled": bool(self.voice.live_mode),
            "mic_muted": bool(self.voice.muted),
            "allowed_roots": [str(r) for r in self.path_guard.allowed_roots],
            "max_read_bytes": self.path_guard.max_read_bytes,
        }

    def get_effective_config(self) -> dict[str, Any]:
        """Return read-only effective config values with source attribution (never exposes secrets)."""
        with self._config_lock:
            return {
                "precedence": config.CONFIG_PRECEDENCE,
                "items": config.get_effective_config_report(self.cfg, getattr(self, "_cfg_sources", None)),
            }

    def _refresh_cloud_key_saved(self) -> bool:
        return key_store.has_secret(key_store.GEMINI_API_KEY_NAME)

    def set_cloud_key(self, key: str) -> dict[str, Any]:
        """Write-only setter storing Gemini API key in OS keyring. Never returns or logs the key."""
        clean = str(key or "").strip() if isinstance(key, str) else ""
        if not clean:
            return {
                "ok": False,
                "error": "API key cannot be empty.",
                "cloud_key_saved": bool(self._cloud_key_saved),
                "status_text": f"key saved: {'yes' if self._cloud_key_saved else 'no'}",
            }
        key_store.set_secret(key_store.GEMINI_API_KEY_NAME, clean)
        self._cloud_key_saved = True
        self.cloud_brain.clear_last_error()
        self.audit.log_action(
            "cloud_key",
            key_store.GEMINI_API_KEY_NAME,
            "allowed",
            f"saved (len={len(clean)})",
        )
        return {
            "ok": True,
            "cloud_key_saved": True,
            "status_text": "key saved: yes",
            "settings": self._settings_payload(),
        }

    def clear_cloud_key(self) -> dict[str, Any]:
        """Delete stored Gemini API key from OS keyring."""
        key_store.delete_secret(key_store.GEMINI_API_KEY_NAME)
        self._cloud_key_saved = False
        self.cloud_brain.clear_last_error()
        self.audit.log_action("cloud_key", key_store.GEMINI_API_KEY_NAME, "allowed", "cleared")
        return {
            "ok": True,
            "cloud_key_saved": False,
            "status_text": "key saved: no",
            "settings": self._settings_payload(),
        }

    def _live_payload(self) -> dict[str, Any]:
        now = time.time()
        if now - self._last_stats_ts >= 1.2:
            self._cached_stats = get_system_stats()
            self._last_stats_ts = now
        with self._lock:
            v_state = self._voice_state
            m_level = self._mic_level
            transcript = list(self._transcript)
            transcript_seq = self._transcript_seq
            nav = self._pending_nav
            self._pending_nav = None
            confirm = self._pending_confirm
            alert = self._active_alert
            music_cmd = self._pending_music_cmd
            now_playing = dict(self._now_playing)
            last_math = dict(self._last_math) if self._last_math else None
            cloud_res = dict(self._last_cloud_result) if self._last_cloud_result else None
            cloud_seq = self._cloud_result_seq
        return {
            "datetime": self.actions.get_datetime_info(),
            "stats": self._cached_stats,
            "voice_state": v_state,
            "mic_level": round(m_level, 3),
            "transcript": transcript,
            "transcript_seq": transcript_seq,
            "settings": self._settings_payload(),
            "next_alarm": self.scheduler.next_summary(),
            "next_event": self.calendar.next_event_summary(),
            "navigate_to": nav,
            "pending_confirm": confirm,
            "active_alert": alert,
            "music_command": music_cmd,
            "now_playing": now_playing,
            "last_math": last_math,
            "cloud_pending": self.cloud_brain.is_pending(),
            "cloud_result": cloud_res,
            "cloud_result_seq": cloud_seq,
        }

    # --- Exposed JS API methods ---

    def get_snapshot(self) -> dict[str, Any]:
        return self._live_payload()

    def poll_live_state(self) -> dict[str, Any]:
        return self._live_payload()

    def send_command(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            return self._live_payload()
        cleaned = text.strip()[:500]
        if not cleaned:
            return self._live_payload()
        self._append_turn("You", cleaned)
        self._on_voice_state("thinking")
        self._tl.cloud_speak = bool(self.voice.speak_typed)
        try:
            reply, should_speak, expects_followup, _keep_open, _ms, route = self.brain.handle_with_state(cleaned)
        finally:
            self._tl.cloud_speak = False
        if route == "cloud_pending":
            return self._live_payload()
        self._append_turn(self.assistant_name, reply)
        if self.voice.speak_typed and (should_speak or expects_followup):
            self.voice.say(reply, follow_up=expects_followup)
        else:
            self._on_voice_state("idle")
        return self._live_payload()

    def push_to_talk(self) -> dict[str, Any]:
        if self.voice.muted:
            self.voice.log_event("VOICE", "Ignored Ctrl+F1/Push-to-Talk while force-muted.")
            return {"ok": False, "muted": True}
        self.voice.trigger_push_to_talk()
        return {"ok": True}

    def toggle_live_mode(self, enabled: bool | None = None) -> dict[str, Any]:
        """Toggle continuous turn-by-turn Jarvis Live conversation mode."""
        target = (not self.voice.live_mode) if enabled is None else bool(enabled)
        if target and self.voice.muted:
            self.voice.log_event("VOICE", "Blocked Live Mode ON while force-muted.")
            return {"ok": False, "live_mode_enabled": False, **self._live_payload()}
        state = self.voice.set_live_mode(target)
        self.audit.log_action("live_mode", "voice", "allowed", f"enabled={state}")
        return {"ok": True, "live_mode_enabled": state, **self._live_payload()}

    def toggle_force_mute(self, enabled: bool | None = None) -> dict[str, Any]:
        """Force-mute or unmute microphone capture (closes stream and blocks wake/follow-up/Live/Ctrl+F1)."""
        target = (not self.voice.muted) if enabled is None else bool(enabled)
        state = self.voice.set_muted(target)
        self.audit.log_action("force_mute", "voice", "allowed", f"muted={state}")
        if self._tray_icon is not None:
            try:
                self._tray_icon.update_menu()
            except Exception:
                pass
        return {"ok": True, "mic_muted": state, **self._live_payload()}

    def get_voice_diagnostics(self, include_devices: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {"diag": self.voice.diagnostics()}
        if bool(include_devices):
            payload["devices"] = self.voice.list_input_devices()
            payload["voices"] = self.voice.list_tts_voices()
        return payload

    def test_voice_tts(self, text: str | None = None) -> dict[str, Any]:
        default_msg = f"{self.assistant_name} offline voice check. Systems are ready."
        clean = str(text or "").strip()[:300] or default_msg
        res = self.voice.test_tts(clean)
        res["diag"] = self.voice.diagnostics()
        return res

    def reset_voice_peak(self) -> dict[str, Any]:
        self.voice.reset_peak_meter()
        return {"diag": self.voice.diagnostics()}

    def dismiss_alert(self) -> dict[str, Any]:
        with self._lock:
            self._active_alert = None
        return self._live_payload()

    def resolve_confirmation(self, confirm_id: str, approved: bool) -> dict[str, Any]:
        with self._lock:
            pending = self._pending_confirm
            self._pending_confirm = None
        if not pending or pending.get("id") != confirm_id:
            return self._live_payload()

        kind = pending.get("kind")
        target = pending.get("target", "")
        with self.brain.lock:
            if kind in ("force_close_app", "close_all_apps"):
                self.brain.clear_pending_clarification()
            if not approved:
                self.audit.log_action(str(kind), str(target), "denied", "user cancelled confirmation")
                self._append_turn(self.assistant_name, "Cancelled, sir.")
                return self._live_payload()

            if kind == "open_google_calendar":
                if self.network_guard.offline_mode:
                    self.audit.log_action("google_calendar", target, "blocked", "offline_mode=true")
                    self._append_turn(self.assistant_name, "Blocked: Offline Mode is active.")
                else:
                    webbrowser.open("https://calendar.google.com")
                    self.audit.log_action("google_calendar", "https://calendar.google.com", "confirmed", "opened browser")
                    self._append_turn(self.assistant_name, "Opened Google Calendar in your browser.")
            elif kind == "export_ics":
                try:
                    ics_data = self.calendar.export_ics_text()
                    written = self.path_guard.write_ics_safe(target, ics_data)
                    self._append_turn(self.assistant_name, f"Exported calendar to {written.name}.")
                except PathAccessError as exc:
                    self._append_turn(self.assistant_name, f"Export blocked: {exc}")
            elif kind == "force_close_app":
                data = pending.get("data") or {}
                res = self.brain.registry.execute("force_close_app", data, confirmed=True)
                self._append_turn(self.assistant_name, res.output)
            elif kind == "close_all_apps":
                res = self.brain.registry.execute("close_all_apps", {}, confirmed=True)
                self._append_turn(self.assistant_name, res.output)
            elif kind == "cloud_tool":
                data = pending.get("data") or {}
                t_name = str(data.get("tool", ""))
                t_args = dict(data.get("args") or {})
                res = self.brain.registry.execute(t_name, t_args, confirmed=True)
                self._append_turn(self.assistant_name, res.output)
        return self._live_payload()

    # --- Apps & Files ---

    def list_apps(self, force_rebuild: bool = False) -> dict[str, Any]:
        if bool(force_rebuild):
            self.app_index.rebuild()
        return {
            "apps": self.app_index.list_apps(),
            "roots": [str(r) for r in self.path_guard.allowed_roots],
        }

    def launch_app(self, app_id: str) -> dict[str, Any]:
        if not isinstance(app_id, str) or not app_id.strip():
            return self._live_payload()
        matched = next(
            (a for a in self.app_index.list_apps() if a["id"] == app_id.strip()),
            None,
        )
        if not matched:
            self.audit.log_action("launch_app_ui", str(app_id), "blocked", "unknown app id")
            self._append_turn(self.assistant_name, "Blocked: unknown application ID.")
            return self._live_payload()
        _, msg, _ = self.app_index.launch(matched["name"])
        self._append_turn(self.assistant_name, msg)
        return self._live_payload()

    def list_folder(self, path: str | None = None) -> dict[str, Any]:
        if path is not None and not isinstance(path, str):
            return {"error": "Invalid path argument."}
        try:
            return self.actions.list_folder(path)
        except PathAccessError as exc:
            return {"error": str(exc)}

    def read_file(self, path: str) -> dict[str, Any]:
        if not isinstance(path, str) or not path.strip():
            return {"error": "Invalid file path."}
        try:
            name, content = self.actions.read_file_by_query(path)
            return {"name": name, "content": content}
        except PathAccessError as exc:
            return {"error": str(exc)}

    # --- Alarms & Timers ---

    def list_alarms_timers(self) -> dict[str, Any]:
        return {
            "alarms": self.scheduler.list_alarms(),
            "timers": self.scheduler.list_timers(),
        }

    def add_alarm(self, time_hm: str, label: str = "Alarm", one_shot: bool = True) -> dict[str, Any]:
        try:
            alarm = self.scheduler.add_alarm(str(time_hm), str(label), bool(one_shot))
            self.audit.log_action("alarm_add", alarm["label"], "allowed", alarm["time_hm"])
            return {"ok": True, "alarm": alarm, **self.list_alarms_timers()}
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    def toggle_alarm(self, alarm_id: int, enabled: bool) -> dict[str, Any]:
        try:
            self.scheduler.toggle_alarm(int(alarm_id), bool(enabled))
            return {"ok": True, **self.list_alarms_timers()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def delete_alarm(self, alarm_id: int) -> dict[str, Any]:
        self.scheduler.delete_alarm(int(alarm_id))
        self.audit.log_action("alarm_delete", str(alarm_id), "allowed", "")
        return {"ok": True, **self.list_alarms_timers()}

    def add_timer(self, duration_sec: int, label: str = "Timer") -> dict[str, Any]:
        try:
            t = self.scheduler.add_timer(int(duration_sec), str(label))
            self.audit.log_action("timer_add", t["label"], "allowed", f"{duration_sec}s")
            return {"ok": True, "timer": t, **self.list_alarms_timers()}
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

    def cancel_timer(self, timer_id: int) -> dict[str, Any]:
        self.scheduler.cancel_timer(int(timer_id))
        self.audit.log_action("timer_cancel", str(timer_id), "allowed", "")
        return {"ok": True, **self.list_alarms_timers()}

    # --- Local Calendar & .ics ---

    def list_calendar_events(self) -> dict[str, Any]:
        return {
            "events": self.calendar.list_events(include_past=True, limit=200),
            "offline_mode": self.network_guard.offline_mode,
        }

    def add_calendar_event(
        self,
        title: str,
        start_iso: str,
        end_iso: str = "",
        location: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        try:
            ev = self.calendar.add_event(
                title=str(title),
                start_iso=str(start_iso),
                end_iso=str(end_iso) or None,
                location=str(location),
                notes=str(notes),
            )
            self.audit.log_action("calendar_add", ev["title"], "allowed", ev["start_iso"])
            return {"ok": True, "event": ev, **self.list_calendar_events()}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def delete_calendar_event(self, event_id: int) -> dict[str, Any]:
        self.calendar.delete_event(int(event_id))
        self.audit.log_action("calendar_delete", str(event_id), "allowed", "")
        return {"ok": True, **self.list_calendar_events()}

    def import_ics_dialog(self) -> dict[str, Any]:
        if self._window is None:
            return {"ok": False, "error": "Window not ready."}
        start_dir = str(self.path_guard.allowed_roots[0]) if self.path_guard.allowed_roots else ""
        picked = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            directory=start_dir,
            file_types=("iCalendar Files (*.ics)",),
        )
        if not picked:
            return {"ok": False, "cancelled": True}
        path = picked[0]
        try:
            text, _ = self.path_guard.read_text_safe(path)
            count = self.calendar.import_ics_text(text)
            self.audit.log_action("import_ics", str(path), "allowed", f"imported={count}")
            return {"ok": True, "imported": count, **self.list_calendar_events()}
        except PathAccessError as exc:
            return {"ok": False, "error": str(exc)}

    def request_export_ics_dialog(self) -> dict[str, Any]:
        if self._window is None:
            return {"ok": False, "error": "Window not ready."}
        start_dir = str(self.path_guard.allowed_roots[0]) if self.path_guard.allowed_roots else ""
        picked = self._window.create_file_dialog(
            webview.SAVE_DIALOG,
            directory=start_dir,
            save_filename="aide-calendar.ics",
            file_types=("iCalendar Files (*.ics)",),
        )
        if not picked:
            return {"ok": False, "cancelled": True}
        target_path = picked if isinstance(picked, str) else picked[0]
        try:
            # Validate parent & extension before asking user to confirm write
            p = pathlib.Path(target_path)
            if p.suffix.lower() != ".ics":
                return {"ok": False, "error": "Export file must end with .ics"}
            self.path_guard.validate(p.parent, must_exist=True)
        except PathAccessError as exc:
            return {"ok": False, "error": str(exc)}

        with self._lock:
            self._pending_confirm = {
                "id": uuid.uuid4().hex[:12],
                "kind": "export_ics",
                "target": str(target_path),
                "title": "Confirm Calendar Export",
                "message": f"Write your local calendar events to {target_path}?",
            }
        return {"ok": True, **self._live_payload()}

    def save_cloud_result(
        self,
        folder: str = "",
        title: str = "",
        ext: str = ".txt",
    ) -> dict[str, Any]:
        """Save the latest Cloud Brain plan/table/chart/answer as a clean shareable document."""
        with self._lock:
            latest = dict(self._last_cloud_result) if self._last_cloud_result else None
        if not latest:
            return {"ok": False, "error": "No Cloud Brain plan or result to save yet."}
        block_title = next(
            (
                str(b.get("title") or "").strip()
                for b in (latest.get("blocks") or [])
                if str(b.get("title") or "").strip()
            ),
            "",
        )
        use_title = str(title or "").strip() or block_title or str(latest.get("query") or f"{self.assistant_name} Notes")
        use_ext = str(ext or ".txt").strip() or ".txt"
        body = format_cloud_result_as_document(
            title=use_title,
            query=str(latest.get("query") or ""),
            spoken=str(latest.get("spoken") or ""),
            blocks=list(latest.get("blocks") or []),
            ext=use_ext,
            assistant_name=self.assistant_name,
        )
        try:
            default_save = str(self.cfg.get("files", {}).get("default_save_folder") or "")
            saved = self.actions.save_document(
                use_title,
                body,
                folder_name=str(folder or default_save),
                ext=use_ext,
            )
            self.brain.memory.set_entity("file", saved.name)
            self.brain.memory.set_entity("last_saved_path", str(saved))
            self.brain.memory.set_entity("folder", saved.parent.name)
            self._append_turn(self.assistant_name, f"Saved {saved.name} to your {saved.parent.name} folder.")
            return {
                "ok": True,
                "filename": saved.name,
                "folder": saved.parent.name,
                "path": str(saved),
                **self._live_payload(),
            }
        except PathAccessError as exc:
            return {"ok": False, "error": str(exc)}

    def request_open_google_calendar(self) -> dict[str, Any]:
        if self.network_guard.offline_mode:
            self.audit.log_action("google_calendar", "https://calendar.google.com", "blocked", "offline_mode=true")
            return {"ok": False, "error": "Offline Mode is active. Disable Offline Mode in Security or Settings to open external links."}
        self._queue_confirm_external("open_google_calendar", "https://calendar.google.com")
        return {"ok": True, **self._live_payload()}

    # --- Local Music Library ---

    def list_music(self, mood: str | None = None, rescan: bool = False) -> dict[str, Any]:
        if bool(rescan):
            self.music.scan()
        return self.music.list_library(mood=mood)

    def report_music_state(self, title: str, mood: str, playing: bool) -> dict[str, Any]:
        with self._lock:
            self._now_playing = {
                "title": str(title or "Nothing playing")[:140],
                "mood": str(mood or "")[:40],
                "playing": bool(playing),
            }
        return {"ok": True}

    # --- Map Tile Proxy & View State ---

    def set_map_view_active(self, active: bool) -> dict[str, Any]:
        flag = bool(active)
        self.network_guard.set_map_view_active(flag)
        if not flag:
            with self._lock:
                self._tile_cache.clear()
        return {"guard": self.network_guard.status(), "settings": self._settings_payload()}

    def fetch_map_tile(self, z: int, x: int, y: int) -> tuple[int, bytes, str]:
        """Fetch an OpenStreetMap tile ONLY when Map view is open, tiles are enabled, and offline mode is off."""
        if not (0 <= z <= 19):
            return 400, b"Invalid zoom", "text/plain; charset=utf-8"
        limit = 1 << z
        if not (0 <= x < limit and 0 <= y < limit):
            return 400, b"Invalid tile coordinates", "text/plain; charset=utf-8"

        allowed, reason = self.network_guard.check_target("tile.openstreetmap.org", 443)
        if not allowed:
            return 403, reason.encode("utf-8"), "text/plain; charset=utf-8"

        key = (z, x, y)
        with self._lock:
            cached = self._tile_cache.get(key)
            if cached is not None:
                self._tile_cache.move_to_end(key)
                return 200, cached, "image/png"

        url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AIDE-Desktop/0.2"},
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read(524288)
            with self._lock:
                self._tile_cache[key] = data
                if len(self._tile_cache) > 128:
                    self._tile_cache.popitem(last=False)
            return 200, data, "image/png"
        except Exception as exc:
            return 502, str(exc).encode("utf-8"), "text/plain; charset=utf-8"

    # --- Security & Settings ---

    def get_audit(self, category: str | None = None) -> dict[str, Any]:
        if category not in (None, "action", "network"):
            category = None
        return {
            "events": self.audit.recent(120, category=category),
            "counts": self.audit.summary_counts(),
            "guard": self.network_guard.status(),
        }

    def set_setting(self, key: str, value: Any) -> dict[str, Any]:
        bool_map = {
            "offline_mode": ("security", "offline_mode"),
            "wake_word_enabled": ("voice", "wake_word_enabled"),
            "tts_enabled": ("voice", "tts_enabled"),
            "speak_typed_replies": ("voice", "speak_typed_replies"),
            "llm_enabled": ("llm", "enabled"),
            "cloud_enabled": ("cloud", "enabled"),
            "cloud_results_enabled": ("cloud", "show_results_panel"),
            "cloud_live_web_enabled": ("cloud", "live_web_enabled"),
            "map_tiles_enabled": ("map", "tiles_enabled"),
        }
        if key in bool_map and isinstance(value, bool):
            section, field_name = bool_map[key]
            clean_val: Any = value
        elif key == "cloud_model" and isinstance(value, str) and len(value.strip()) <= 96:
            cand = value.strip()
            if cand and not re.match(r"^(?:models/)?[A-Za-z0-9][A-Za-z0-9._-]{1,95}$", cand):
                self.audit.log_action("setting", str(key), "blocked", "invalid cloud_model format")
                return self._live_payload()
            section, field_name, clean_val = "cloud", "model", cand
        elif key == "cloud_humor" and value in ("dry", "light", "off"):
            section, field_name, clean_val = "cloud", "humor", str(value)
        elif key == "cloud_user_title" and isinstance(value, str) and 1 <= len(value.strip()) <= 32:
            section, field_name, clean_val = "cloud", "user_title", value.strip()
        elif key == "input_device" and isinstance(value, int) and not isinstance(value, bool) and -1 <= value <= 256:
            section, field_name, clean_val = "voice", "input_device", int(value)
        elif key == "wake_sensitivity" and isinstance(value, (int, float)) and not isinstance(value, bool):
            section, field_name = "voice", "wake_sensitivity"
            clean_val = round(max(0.30, min(0.95, float(value))), 2)
        elif key == "speech_threshold" and isinstance(value, (int, float)) and not isinstance(value, bool):
            section, field_name = "voice", "speech_threshold"
            clean_val = round(max(0.004, min(0.10, float(value))), 4)
        elif key == "tts_voice" and isinstance(value, str) and len(value) <= 260:
            section, field_name, clean_val = "voice", "tts_voice", value.strip()
        elif key == "stt_model" and value in ("tiny.en", "base.en", "small.en"):
            section, field_name, clean_val = "voice", "stt_model", str(value)
        else:
            self.audit.log_action("setting", str(key), "blocked", "invalid setting key or value")
            return self._live_payload()

        with self._config_lock:
            self.cfg = config.save_override(section, field_name, clean_val)
            _, self._cfg_sources = config.load_with_sources()
            self.brain.update_config(self.cfg)
            self.voice.update_config(self.cfg)
            if key == "offline_mode":
                self.network_guard.set_offline_mode(bool(clean_val))
                if clean_val:
                    with self._lock:
                        self._tile_cache.clear()
            elif key == "llm_enabled":
                self.network_guard.set_ollama_enabled(bool(clean_val), self.cfg.get("llm", {}).get("host"))
            elif key == "cloud_enabled":
                self.network_guard.set_cloud_enabled(
                    bool(clean_val),
                    provider_host(str(self.cfg.get("cloud", {}).get("provider", "gemini"))),
                )
            elif key == "cloud_live_web_enabled":
                self.network_guard.set_live_web_enabled(bool(clean_val))
            elif key == "map_tiles_enabled":
                self.network_guard.set_map_tiles_enabled(bool(clean_val))
                if not clean_val:
                    with self._lock:
                        self._tile_cache.clear()
        self.audit.log_action("setting", key, "allowed", f"{key}={clean_val}")
        return self._live_payload()

    def shutdown(self) -> None:
        self.hotkey.stop()
        self.cloud_brain.shutdown()
        self.voice.stop()
        self.scheduler.stop()
        self.calendar.close()
        self.audit.close()


def main() -> None:
    lock_handle, already_running = _acquire_instance_lock()
    if already_running:
        _notify_existing_instance()
        return

    bridge = AideBridge()
    instance_token = secrets.token_hex(24)

    server = _LocalUIServer(("127.0.0.1", 0), _make_ui_handler(UI_DIR, bridge, instance_token))
    port = server.server_address[1]
    bridge.network_guard.register_internal_port(port)

    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        INSTANCE_INFO_PATH.write_text(
            json.dumps({"port": port, "token": instance_token}),
            encoding="utf-8",
        )
    except Exception as exc:
        bridge.audit.log_action("instance_info", str(INSTANCE_INFO_PATH), "error", f"Failed writing instance info: {exc}")

    srv_thread = threading.Thread(target=server.serve_forever, name="aide-ui-http", daemon=True)
    srv_thread.start()

    bridge.scheduler.start()
    bridge.voice.start()
    bridge.hotkey.start()

    window = webview.create_window(
        title=bridge.assistant_name,
        url=f"http://127.0.0.1:{port}/index.html",
        js_api=bridge,
        width=1240,
        height=780,
        min_size=(980, 640),
        background_color="#0a0a0c",
    )
    bridge.attach_window(window)

    def on_closing() -> bool:
        if bridge.quit_requested:
            return True
        bridge.set_map_view_active(False)
        window.hide()
        return False

    window.events.closing += on_closing

    def show_window(_icon=None, _item=None) -> None:
        window.show()
        try:
            window.restore()
        except Exception as exc:
            bridge.audit.log_action("window_show", bridge.assistant_name, "error", f"Tray window restore failed: {exc}")

    def ptt_from_tray(_icon=None, _item=None) -> None:
        bridge.push_to_talk()

    def mute_from_tray(_icon=None, _item=None) -> None:
        bridge.toggle_force_mute()

    def quit_app(icon: pystray.Icon, _item=None) -> None:
        bridge.quit_requested = True
        try:
            icon.stop()
        except Exception:
            pass
        try:
            window.destroy()
        except Exception:
            pass

    tray_icon = pystray.Icon(
        bridge.assistant_name,
        _build_tray_image(),
        f"{bridge.assistant_name} — Local Assistant",
        menu=pystray.Menu(
            pystray.MenuItem(f"Open {bridge.assistant_name}", show_window, default=True),
            pystray.MenuItem("Push to Talk (Ctrl+F1)", ptt_from_tray),
            pystray.MenuItem(
                lambda _item: "Unmute Microphone" if bridge.voice.muted else "Force Mute Microphone",
                mute_from_tray,
                checked=lambda _item: bridge.voice.muted,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(f"Quit {bridge.assistant_name}", quit_app),
        ),
    )
    bridge.attach_tray(tray_icon)
    tray_thread = threading.Thread(target=tray_icon.run, name="aide-tray", daemon=True)
    tray_thread.start()

    try:
        webview.start(gui="edgechromium")
    finally:
        bridge.quit_requested = True
        try:
            INSTANCE_INFO_PATH.unlink(missing_ok=True)
        except Exception:
            pass
        try:
            tray_icon.stop()
        except Exception:
            pass
        bridge.shutdown()
        server.shutdown()
        server.server_close()
        if lock_handle is not None:
            try:
                import win32api  # type: ignore

                win32api.CloseHandle(lock_handle)
            except Exception:
                pass
