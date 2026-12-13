"""Intent router for AIDE: Tool Registry, Context Memory, Safe Math, Close Apps, and Tier 1 NLU."""

from __future__ import annotations

import datetime
import json
import pathlib
import random
import re
import threading
import time
import urllib.request
from typing import Any, Callable

from rapidfuzz import fuzz

from .security.audit import AuditLogger
from .security.network_guard import NetworkBlockedError
from .security.path_safety import PathAccessError
from .services.app_control import AppController
from .services.calendar_store import CalendarStore
from .services.comms import CommsEngine, ResponseMode
from .services.context_memory import ContextMemory
from .services.math_skill import SafeMathError, try_evaluate_math
from .services.music_library import MusicLibrary
from .services.nlu import ParsedUtterance, parse_duration_seconds, parse_time_hm, parse_utterance
from .services.scheduler import SchedulerService
from .services.stats import get_system_stats
from .services.system_actions import SystemActions, format_cloud_result_as_document
from .services.tool_registry import ToolRegistry, ToolSpec

HELP_TEXT = (
    "Try: open or close apps, math and conversions, music, alarms, timers, calendar, or local files."
)


class Brain:
    """Routes commands through Tier 1 NLU, ContextMemory, and allowlisted ToolRegistry."""

    def __init__(
        self,
        cfg: dict[str, Any],
        actions: SystemActions,
        audit: AuditLogger,
        scheduler: SchedulerService | None = None,
        calendar: CalendarStore | None = None,
        music: MusicLibrary | None = None,
        app_controller: AppController | None = None,
        on_ui_navigate: Callable[[str], None] | None = None,
        on_confirm_external: Callable[[str, str], None] | None = None,
        on_music_command: Callable[[str, list[dict[str, Any]], str], None] | None = None,
        on_math_result: Callable[[dict[str, Any]], None] | None = None,
        on_confirm_action: Callable[[str, str, str, dict[str, Any]], None] | None = None,
        on_cloud_dispatch: Callable[..., tuple[bool, str, str]] | None = None,
        on_cloud_cancel: Callable[[], None] | None = None,
        cloud_status_fn: Callable[[], tuple[bool, str]] | None = None,
        cloud_quota_reached_fn: Callable[[], bool] | None = None,
        is_music_active_fn: Callable[[], bool] | None = None,
        current_music_title_fn: Callable[[], str] | None = None,
        latest_draft_fn: Callable[[], dict[str, Any] | None] | None = None,
        on_live_mode: Callable[[bool], None] | None = None,
        on_force_mute: Callable[[bool], None] | None = None,
    ) -> None:
        self._cfg = cfg
        self._assistant_name = str((cfg or {}).get("name") or "Jarvis").strip() or "Jarvis"
        self._actions = actions
        self._audit = audit
        self._scheduler = scheduler
        self._calendar = calendar
        self._music = music
        self._app_ctrl = app_controller or AppController(actions._apps, audit)  # noqa: SLF001
        self._on_ui_navigate = on_ui_navigate or (lambda _: None)
        self._on_confirm_external = on_confirm_external or (lambda _kind, _target: None)
        self._on_music_command = on_music_command or (lambda _cmd, _tracks, _mood: None)
        self._on_math_result = on_math_result or (lambda _res: None)
        self._on_confirm_action = on_confirm_action or (lambda _kind, _title, _msg, _data: None)
        self._on_cloud_dispatch = on_cloud_dispatch
        self._on_cloud_cancel = on_cloud_cancel or (lambda: None)
        self._cloud_status_fn = cloud_status_fn
        self._cloud_quota_reached_fn = cloud_quota_reached_fn
        self._is_music_active_fn = is_music_active_fn
        self._current_music_title_fn = current_music_title_fn
        self._latest_draft_fn = latest_draft_fn
        self._on_live_mode = on_live_mode or (lambda _on: None)
        self._on_force_mute = on_force_mute
        self._latest_draft: dict[str, Any] | None = None
        self._music_active_local = False
        self._current_track_local = ""

        self._lock = threading.RLock()
        self.memory = ContextMemory(max_turns=8)
        self.comms = CommsEngine(cfg)
        self.last_should_speak = True
        self.keep_conversation_open = False
        self.last_route = ""
        self._pending_clarification: dict[str, Any] | None = None
        self.registry = self._build_registry()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def expects_followup(self) -> bool:
        """True when AIDE just asked a clarifying/confirmation question and expects an oral reply."""
        with self._lock:
            return self._pending_clarification is not None

    def clear_pending_clarification(self) -> None:
        with self._lock:
            self._pending_clarification = None

    def _build_registry(self) -> ToolRegistry:
        reg = ToolRegistry(self._audit)

        reg.register(ToolSpec(
            name="get_datetime",
            description="Get current local time and date.",
            args_schema={},
            risk_level="safe",
            handler=lambda _a: self._actions.tell_datetime(),
        ))
        reg.register(ToolSpec(
            name="get_system_stats",
            description="Get CPU load, system RAM usage, and AIDE memory usage.",
            args_schema={},
            risk_level="safe",
            handler=lambda _a: self._tool_stats(),
        ))
        reg.register(ToolSpec(
            name="calculate",
            description="Evaluate arithmetic, percentages, splits, Indian numbers, or unit conversions safely.",
            args_schema={"expression": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_calculate(a.get("expression", "")),
        ))
        reg.register(ToolSpec(
            name="open_app",
            description="Launch an indexed Start Menu application.",
            args_schema={"app_name": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_open_app(a.get("app_name", "")),
        ))
        reg.register(ToolSpec(
            name="close_app",
            description="Gracefully close a running indexed application.",
            args_schema={"app_name": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_close_app(a.get("app_name", "")),
        ))
        reg.register(ToolSpec(
            name="force_close_app",
            description="Force terminate a running indexed application after user confirmation.",
            args_schema={"app_name": "string"},
            risk_level="confirm",
            handler=lambda a: self._tool_force_close(a.get("app_name", ""), a.get("pids", [])),
        ))
        reg.register(ToolSpec(
            name="close_all_apps",
            description="Gracefully close all visible running indexed user applications.",
            args_schema={},
            risk_level="safe",
            handler=lambda _a: self._tool_close_all(),
        ))
        reg.register(ToolSpec(
            name="close_apps_except",
            description="Gracefully close all running indexed user applications except specified exclusions.",
            args_schema={"except_apps": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_close_except(a.get("except_apps", "")),
        ))
        reg.register(ToolSpec(
            name="open_folder",
            description="Open an allowed folder in Windows Explorer.",
            args_schema={"folder_name": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_open_folder(a.get("folder_name", "")),
        ))
        reg.register(ToolSpec(
            name="list_files",
            description="List files inside an allowed folder.",
            args_schema={"folder_name": "string"},
            risk_level="safe",
            handler=lambda a: self._actions.list_files_text(
                a.get("folder_name") or str(self._cfg.get("files", {}).get("default_list_folder") or "documents")
            ),
        ))
        reg.register(ToolSpec(
            name="read_file",
            description="Read text contents safely from an allowed file.",
            args_schema={"file_name": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_read_file(a.get("file_name", "")),
        ))
        reg.register(ToolSpec(
            name="save_document",
            description="Save a text, markdown, or html document safely into Desktop, Documents, or Downloads.",
            args_schema={"title": "string", "content": "string", "folder": "string", "ext": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_save_document(
                title=str(a.get("title", "")),
                content=str(a.get("content", "")),
                folder=str(a.get("folder", "")),
                ext=str(a.get("ext", ".txt")),
            ),
        ))
        reg.register(ToolSpec(
            name="rename_file",
            description="Rename a file inside Desktop, Documents, or Downloads without overwriting existing files.",
            args_schema={"source": "string", "new_name": "string", "folder": "string"},
            risk_level="confirm",
            handler=lambda a: self._tool_rename_file(
                source=str(a.get("source", "")),
                new_name=str(a.get("new_name", "")),
                folder=str(a.get("folder", "")),
            ),
        ))
        reg.register(ToolSpec(
            name="set_timer",
            description="Start a local countdown timer.",
            args_schema={"seconds": "int", "label": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_set_timer(int(a.get("seconds", 60)), a.get("label", "Timer")),
        ))
        reg.register(ToolSpec(
            name="set_alarm",
            description="Set a local alarm for HH:MM.",
            args_schema={"time_hm": "string", "label": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_set_alarm(a.get("time_hm", ""), a.get("label", "Alarm")),
        ))
        reg.register(ToolSpec(
            name="play_music",
            description="Play local owned music by mood folder or song title.",
            args_schema={"query": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_play_music(a.get("query", "")),
        ))
        reg.register(ToolSpec(
            name="music_control",
            description="Control music playback: pause, resume, stop, next, prev, mute, volume_up, volume_down.",
            args_schema={"action": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_music_control(a.get("action", "")),
        ))
        reg.register(ToolSpec(
            name="navigate_view",
            description="Switch AIDE UI view: home, tasks, calendar, alarms, music, map, files, voice, security, settings.",
            args_schema={"view": "string"},
            risk_level="safe",
            handler=lambda a: self._tool_navigate(a.get("view", "home")),
        ))
        return reg

    def update_config(self, cfg: dict[str, Any]) -> None:
        with self._lock:
            self._cfg = cfg
            self.comms.update_config(cfg)

    # --- Tool Handlers ---

    def _tool_stats(self) -> str:
        st = get_system_stats()
        self._audit.log_action("system_stats", "psutil", "allowed", f"aide_ram={st['aide_ram_mb']}MB")
        return self.comms.format_system_stats(st)

    def _tool_calculate(self, expression: str) -> str:
        last_val = self.memory.get("last_math_value")
        res = try_evaluate_math(expression, last_value=last_val)
        if res is None:
            return "I couldn't parse that math expression."
        self.memory.set_math(res.value, res.expression)
        self._on_math_result(res.to_dict())
        self._audit.log_action("calculate", res.expression, "allowed", res.formatted)
        return res.spoken

    @staticmethod
    def _clean_app_query(raw: str) -> str:
        """Strip verbs, articles, trailing possessive 's' noise ('Calculator S'), and punctuation."""
        s = (raw or "").strip(" ,.!?")
        s = re.sub(r"^(?:close|shut\s+down|shut|quit|exit|kill|open|launch|start|the|app)\s+", "", s, flags=re.I).strip()
        s = re.sub(r"(?:['’]s|\s+s)$", "", s, flags=re.I).strip()
        return s

    def _tool_open_app(self, app_name: str) -> str:
        clean_name = self._clean_app_query(app_name) or app_name
        self.memory.set_entity("app", clean_name)
        matched = self._actions._apps.match(clean_name)  # noqa: SLF001
        if matched is not None:
            for item in self._app_ctrl.find_running_indexed(matched.name):
                if item["app"].name.lower() == matched.name.lower() and item.get("hwnds"):
                    self._audit.log_action("open_app", matched.name, "allowed", "already open")
                    return self.comms.render("already_open", target=matched.name)
        return self.comms.polish(self._actions.open_app(clean_name), ResponseMode.COMMAND)

    def _tool_open_folder(self, folder_name: str) -> str:
        self.memory.set_entity("folder", pathlib.Path(folder_name).name or folder_name)
        return self._actions.open_folder(folder_name)

    def _tool_read_file(self, file_name: str) -> str:
        try:
            fname, content = self._actions.read_file_by_query(file_name)
            self.memory.set_entity("file", fname)
            return f"[Read-only file data: {fname}]\n{content}"
        except PathAccessError as exc:
            return f"Blocked: {exc}"

    def set_latest_draft(self, draft: dict[str, Any] | None) -> None:
        with self._lock:
            self._latest_draft = dict(draft) if draft else None

    def _get_latest_draft(self) -> dict[str, Any] | None:
        if self._latest_draft_fn is not None:
            res = self._latest_draft_fn()
            if res:
                return res
        return self._latest_draft

    def _tool_save_document(self, *, title: str, content: str, folder: str = "", ext: str = ".txt") -> str:
        try:
            saved = self._actions.save_document(
                title,
                content,
                folder_name=folder,
                ext=ext or ".txt",
            )
            self.memory.set_entity("file", saved.name)
            self.memory.set_entity("last_saved_path", str(saved))
            self.memory.set_entity("folder", saved.parent.name)
            user_title = str(self._cfg.get("cloud", {}).get("user_title", "sir") or "sir").strip() or "sir"
            return f"Saved {saved.name} to your {saved.parent.name} folder, {user_title}."
        except PathAccessError as exc:
            return f"Blocked: {exc}"

    def _tool_rename_file(self, *, source: str, new_name: str, folder: str = "") -> str:
        try:
            renamed = self._actions.rename_file(source, new_name, folder_name=folder)
            self.memory.set_entity("file", renamed.name)
            self.memory.set_entity("last_saved_path", str(renamed))
            self.memory.set_entity("folder", renamed.parent.name)
            user_title = str(self._cfg.get("cloud", {}).get("user_title", "sir") or "sir").strip() or "sir"
            return f"Renamed to {renamed.name} in your {renamed.parent.name} folder, {user_title}."
        except PathAccessError as exc:
            return f"Blocked: {exc}"

    @staticmethod
    def _parse_rename_request(cleaned: str) -> dict[str, str] | None:
        """Parse 'rename it to X' or 'rename the file I just created ... to X' commands."""
        low = cleaned.lower().strip()
        if not low or not re.search(r"\brename\b", low):
            return None
        folder = ""
        if re.search(r"\bdesktop\b", low):
            folder = "Desktop"
        elif re.search(r"\bdocuments?\b", low):
            folder = "Documents"
        elif re.search(r"\bdownloads?\b", low):
            folder = "Downloads"

        m_to = re.search(r"\bto\s+(?:just\s+|simply\s+)?[\"']?([^\"'\n]{1,90})[\"']?$", cleaned.strip(" .!?"), flags=re.I)
        new_name = m_to.group(1).strip(" .,'\"") if m_to else ""
        if new_name.lower() in {"", "it", "this", "that"}:
            new_name = ""

        is_recent_ref = bool(
            re.search(
                r"\b(?:it|this|that|this\s+file|that\s+file|(?:the\s+)?file\s+(?:i|you)\s+just\s+(?:created|saved|made|wrote)|last\s+(?:file|saved))\b",
                low,
            )
        )
        src_part = ""
        if not is_recent_ref:
            m_src = re.search(
                r"\brename\s+(?:the\s+file\s+)?[\"']?(.+?)[\"']?(?:\s+(?:on|in)\s+(?:my\s+)?(?:desktop|documents?|downloads?)(?:\s+folder)?)?\s+\bto\b",
                cleaned,
                flags=re.I,
            )
            if m_src:
                src_part = m_src.group(1).strip(" .,'\"")
                if re.search(r"\b(?:just\s+created|just\s+saved|it|this|that)\b", src_part, flags=re.I):
                    is_recent_ref = True
                    src_part = ""

        return {
            "new_name": new_name,
            "folder": folder,
            "source": src_part,
            "recent": "1" if is_recent_ref else "",
        }

    @staticmethod
    def _parse_save_doc_request(cleaned: str) -> dict[str, Any] | None:
        """Detect explicit user commands to save a plan/draft/document to Desktop/Documents/Downloads."""
        low = cleaned.lower().strip()
        if not low or re.match(r"^(?:how|why|when|where|can\s+you\s+explain|what\s+is|open|launch|list|read)\b", low):
            return None
        if "calendar" in low or ".ics" in low:
            return None
        has_save_verb = bool(
            re.search(r"\b(?:save|store|export|write|put|dump|create|make)\b", low)
        )
        if not has_save_verb:
            return None
        has_dest_or_doc = bool(
            re.search(
                r"\b(?:desktop|documents?|downloads?|file|document|doc|txt|markdown|html|notes?)\b",
                low,
            )
        )
        has_plan_ref = bool(
            re.search(
                r"\b(?:this|that|it|everything|all\s+(?:that|this|of\s+it)|plan|itinerary|guide|summary|list|table|result|report)\b",
                low,
            )
        )
        if not has_dest_or_doc:
            return None
        if not (has_plan_ref or re.search(r"\b(?:desktop|documents?|downloads?)\b", low)):
            return None

        folder = ""
        if re.search(r"\bdesktop\b", low):
            folder = "Desktop"
        elif re.search(r"\bdocuments?\b", low):
            folder = "Documents"
        elif re.search(r"\bdownloads?\b", low):
            folder = "Downloads"

        ext = ".txt"
        if ".md" in low or re.search(r"\bmarkdown\b", low):
            ext = ".md"
        elif ".html" in low or re.search(r"\bhtml\b", low):
            ext = ".html"
        elif ".csv" in low or re.search(r"\bcsv\b", low):
            ext = ".csv"

        title = ""
        m_name = re.search(
            r"\b(?:named|called|titled|as)\s+[\"']?([A-Za-z0-9 _.-]{2,64}?)[\"']?(?:\s+(?:on|in|to|inside)\s+(?:my\s+)?(?:desktop|documents?|downloads?)\b|[.!?,]|$)",
            cleaned,
            flags=re.I,
        )
        if m_name:
            cand = m_name.group(1).strip(" .,-")
            if cand.lower() not in {"a document", "document", "a file", "file", "a note", "note", "text", "a text file", "txt", "markdown", "html"}:
                title = cand

        # Check if utterance is asking to generate NEW content and save it in one shot (e.g. "plan X and save it to desktop")
        has_generate_topic = bool(
            re.search(
                r"\b(?:plan|write|draft|prepare|build|generate|outline|design)\b",
                low,
            )
            and (
                bool(re.match(r"^(?:please\s+)?(?:plan|write|draft|prepare|build|generate|outline|design)\b", low))
                or not re.search(
                    r"\b(?:save|store|export)\s+(?:this|that|it|everything|all\s+(?:that|this|of\s+it)|this\s+plan|that\s+plan|this\s+itinerary)\b",
                    low,
                )
            )
        )
        return {
            "folder": folder,
            "ext": ext,
            "title": title,
            "needs_generate": has_generate_topic,
        }

    def _tool_close_app(self, query: str) -> str:
        clean_q = self._clean_app_query(query) or query.strip()
        matches = self._app_ctrl.find_running_indexed(clean_q)
        if not matches:
            self._audit.log_action("close_app", clean_q, "blocked", "not running or not indexed")
            return self.comms.format_multi_not_running([clean_q.title()])

        if len(matches) >= 2:
            opts = [
                {"kind": "close_app", "label": m["app"].name, "value": m["app"].name, "pids": m["pids"]}
                for m in matches[:3]
            ]
            return self._ask_options("Which running app should I close:", opts)

        chosen = matches[0]
        app_name = chosen["app"].name
        self.memory.set_entity("app", app_name)
        res = self._call_close_graceful(app_name, chosen)
        if res["closed"]:
            return res["message"]

        # Graceful WM_CLOSE left process open (e.g. "Save changes?" prompt) -> ask orally to confirm force-close
        if res.get("still_running"):
            self._pending_clarification = {
                "kind": "confirm_force_close",
                "app_name": app_name,
                "pids": res["still_running"],
            }
        return res["message"]

    def _call_close_graceful(self, app_name: str, item: dict[str, Any]) -> dict[str, Any]:
        hwnds = item.get("hwnds")
        if hwnds is not None:
            try:
                return self._app_ctrl.close_graceful(app_name, item["pids"], hwnds)
            except TypeError:
                pass
        return self._app_ctrl.close_graceful(app_name, item["pids"])

    def _tool_force_close(self, app_name: str, pids: list[int]) -> str:
        return self._app_ctrl.force_close(app_name, pids)

    def _tool_close_all(self) -> str:
        running = self._app_ctrl.find_running_indexed(None)
        if not running:
            return "No running apps."
        batch = self._app_ctrl.close_all_graceful(running)
        closed_names = batch.get("closed_names", [])
        still_open_names = batch.get("still_open_names", [])
        still_force_items = batch.get("still_force_items", [])
        parts = []
        if closed_names:
            parts.append("Closed " + ", ".join(closed_names) + ".")
        if still_force_items:
            names_lbl = ", ".join(x["app_name"] for x in still_force_items)
            self._pending_clarification = {
                "kind": "confirm_force_close_multi",
                "items": still_force_items,
            }
            parts.append(f"{names_lbl} stayed open. Say yes to force close, or cancel.")
        elif still_open_names:
            parts.append("Still open: " + ", ".join(still_open_names) + ".")
        return " ".join(parts) or "Done."

    def _finish_batch_close(self, batch: dict[str, Any], suffix: str = "") -> str:
        closed_names = batch.get("closed_names", [])
        still_open_names = batch.get("still_open_names", [])
        still_force_items = batch.get("still_force_items", [])
        parts = []
        if closed_names:
            lbl = ", ".join(closed_names)
            parts.append(f"Closed {lbl}{suffix}.")
        if still_force_items:
            names_lbl = ", ".join(x["app_name"] for x in still_force_items)
            self._pending_clarification = {
                "kind": "confirm_force_close_multi",
                "items": still_force_items,
            }
            parts.append(f"{names_lbl} stayed open. Say yes to force close, or cancel.")
        elif still_open_names:
            parts.append("Still open: " + ", ".join(still_open_names) + ".")
        return " ".join(parts) or "Done."

    def _tool_close_selective(self, targets: list[str]) -> str:
        matched_items: list[dict[str, Any]] = []
        seen_apps: set[str] = set()
        not_running: list[str] = []
        seen_missing: set[str] = set()
        for t in targets:
            t_clean = self._clean_app_query(t)
            if not t_clean:
                continue
            hits = self._app_ctrl.find_running_indexed(t_clean)
            if not hits:
                lbl = t_clean.title()
                if lbl.lower() not in seen_missing:
                    seen_missing.add(lbl.lower())
                    not_running.append(lbl)
                continue
            chosen = hits[0]
            nm_low = chosen["app"].name.lower()
            if nm_low not in seen_apps:
                seen_apps.add(nm_low)
                matched_items.append(chosen)
                self.memory.set_entity("app", chosen["app"].name)

        if not matched_items:
            if not_running:
                return self.comms.format_multi_not_running(not_running)
            return "No matching apps are running, sir."

        batch = self._app_ctrl.close_all_graceful(matched_items)
        msg = self._finish_batch_close(batch)
        if not_running:
            msg = f"{msg} {self.comms.format_multi_not_running(not_running)}"
        return msg

    def _tool_close_except(self, except_clause: str) -> str:
        raw_ex = [
            re.sub(r"^(?:the|app)\s+", "", x.strip(" ,."), flags=re.I).strip().lower()
            for x in re.split(r"\s*(?:,|\band\b)\s*", except_clause or "", flags=re.I)
            if x.strip(" ,.")
        ]
        if not raw_ex:
            return self._tool_close_all()

        running = self._app_ctrl.find_running_indexed(None)
        if not running:
            return "No running apps."

        excluded_names: set[str] = set()
        for ex in raw_ex:
            cands = self._actions._apps.search_candidates(ex, limit=2)  # noqa: SLF001
            if cands and cands[0][1] >= 72.0:
                excluded_names.add(cands[0][0].name.lower())
            excluded_names.add(ex)

        to_close: list[dict[str, Any]] = []
        kept: list[str] = []
        for item in running:
            app_obj = item["app"]
            app_low = app_obj.name.lower()
            is_excluded = (
                app_low in excluded_names
                or any(ex in app_low or any(ex in al.lower() for al in app_obj.aliases) for ex in raw_ex)
            )
            if is_excluded:
                kept.append(app_obj.name)
            else:
                to_close.append(item)

        if not to_close:
            if kept:
                return f"Kept {', '.join(kept)}. No other apps running."
            return "No other apps running."

        batch = self._app_ctrl.close_all_graceful(to_close)
        suffix = f" (kept {', '.join(kept)})" if kept else ""
        return self._finish_batch_close(batch, suffix=suffix)

    def _tool_set_timer(self, seconds: int, label: str = "Timer") -> str:
        if self._scheduler is None:
            return "Scheduler unavailable."
        t = self._scheduler.add_timer(seconds, label=label)
        self._audit.log_action("timer_add", t["label"], "allowed", f"{seconds}s")
        return f"Timer '{t['label']}' set for {seconds} seconds."

    def _tool_set_alarm(self, time_hm: str, label: str = "Alarm") -> str:
        if self._scheduler is None:
            return "Scheduler unavailable."
        a = self._scheduler.add_alarm(time_hm, label=label, one_shot=True)
        self._audit.log_action("alarm_add", a["label"], "allowed", a["time_hm"])
        return f"Alarm '{a['label']}' set for {a['time_hm']}."

    @staticmethod
    def _norm_track_key(name: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", (name or "").lower()))

    def _current_track_name(self) -> str:
        ext = str(self._current_music_title_fn() or "").strip() if self._current_music_title_fn is not None else ""
        return ext or self._current_track_local

    def _tool_play_music(self, query: str) -> str:
        if self._music is None:
            return "Local music library is unavailable."
        self._music.scan()
        q = (query or "").strip()
        if not q:
            lib = self._music.list_library()
            if lib["tracks"]:
                self._music_active_local = True
                self.keep_conversation_open = False
                first_t = lib["tracks"][0]
                self._current_track_local = str(first_t.get("title") or first_t.get("filename") or "")
                self._on_music_command("play_queue", lib["tracks"], "all")
                self._audit.log_action("music_play_all", "all", "allowed", f"tracks={len(lib['tracks'])}")
                return f"Playing {len(lib['tracks'])} songs from your Music library."
            return "No audio files found in your Music folder yet."
        if re.fullmatch(r"(?:random|any|anything|surprise|shuffle)(?:\s+(?:track|song|music))?", q, flags=re.I):
            lib = self._music.list_library()
            tracks = list(lib.get("tracks") or [])
            if not tracks:
                return "No audio files found in your Music folder yet."
            idx = random.randrange(len(tracks))
            rotated = tracks[idx:] + tracks[:idx]
            picked = rotated[0]
            picked_title = picked.get("title") or picked.get("full_title") or picked.get("filename", "Track")
            self.memory.set_entity("track", picked_title)
            self._music_active_local = True
            self._current_track_local = str(picked_title)
            self.keep_conversation_open = False
            self._on_music_command("play_queue", rotated, "random")
            self._audit.log_action("music_play_random", picked_title, "allowed", f"tracks={len(rotated)}")
            return f"Playing random track: {picked_title}."
        mood_name, mood_tracks = self._music.match_mood(q)
        if mood_name and mood_tracks:
            self._music_active_local = True
            self._current_track_local = mood_tracks[0].short_title
            self.keep_conversation_open = False
            self._on_music_command("play_queue", [t.to_dict() for t in mood_tracks], mood_name)
            self._audit.log_action("music_play_mood", mood_name, "allowed", f"tracks={len(mood_tracks)}")
            return f"Playing {len(mood_tracks)} songs from your {mood_name} folder."
        if mood_name and not mood_tracks:
            return f"Your {mood_name} mood folder has no audio files yet."
        tr = self._music.match_track(q)
        if tr is not None:
            if self._is_music_active():
                cur_key = self._norm_track_key(self._current_track_name())
                cand_keys = {
                    self._norm_track_key(tr.short_title),
                    self._norm_track_key(tr.title),
                    self._norm_track_key(pathlib.Path(tr.filename).stem),
                } - {""}
                if cur_key and (cur_key in cand_keys or any(cur_key in ck or ck in cur_key for ck in cand_keys)):
                    self.keep_conversation_open = False
                    self._audit.log_action("music_play_track", tr.short_title, "noop", "already playing")
                    return f"{tr.short_title} is already playing."
            self.memory.set_entity("track", tr.short_title)
            self._music_active_local = True
            self._current_track_local = tr.short_title
            self.keep_conversation_open = False
            self._on_music_command("play_queue", [tr.to_dict()], tr.mood)
            self._audit.log_action("music_play_track", tr.short_title, "allowed", tr.mood)
            return f"Playing {tr.short_title}."
        return f"I couldn't find '{q}' in your local Music library."

    def _tool_music_control(self, action: str) -> str:
        if action == "stop":
            self._music_active_local = False
            self._current_track_local = ""
        elif action in ("resume", "next", "prev", "forward", "rewind"):
            self._music_active_local = True
        self._on_music_command(action, [], "")
        # Small immediate playback adjustments execute silently without interrupting audio/room
        self.last_should_speak = False
        key_map = {
            "pause": "music_pause",
            "resume": "music_resume",
            "stop": "music_stop",
            "next": "music_next",
            "prev": "music_prev",
            "forward": "music_forward",
            "rewind": "music_rewind",
            "shuffle": "music_shuffle_on",
            "volume_down": "music_vol_down",
            "volume_up": "music_vol_up",
        }
        if action in key_map:
            return self.comms.render(key_map[action], mode=ResponseMode.COMMAND)
        return "Playback updated."

    def _tool_navigate(self, view: str) -> str:
        self._on_ui_navigate(view)
        return f"Opening {view.title()}."

    def _ask_ollama(self, prompt: str) -> str | None:
        """Query local Ollama (localhost only) for conversational replies. Never passes file data."""
        llm_cfg = self._cfg.get("llm", {})
        if not llm_cfg.get("enabled", False):
            return None
        host = str(llm_cfg.get("host", "http://localhost:11434")).rstrip("/")
        body = json.dumps(
            {
                "model": llm_cfg.get("model", "llama3.2:3b"),
                "stream": False,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            f"You are {self._assistant_name}, a concise offline personal desktop assistant. "
                            "Answer in one or two short sentences. You cannot execute commands or access files."
                        ),
                    },
                    {"role": "user", "content": prompt[:1000]},
                ],
            }
        ).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{host}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.load(resp)
            reply = (data.get("message") or {}).get("content", "").strip()
            self._audit.log_action("ollama_chat", llm_cfg.get("model", ""), "allowed", "chat_only")
            return reply or None
        except NetworkBlockedError as exc:
            self._audit.log_action("ollama_chat", host, "blocked", str(exc))
            return None
        except Exception as exc:
            self._audit.log_action("ollama_chat", host, "error", str(exc))
            return None

    @staticmethod
    def _parse_oral_confirm(text: str, assistant_name: str = "Jarvis") -> str | None:
        """Parse natural oral yes/no confirmation (stripping optional leading wake phrase)."""
        nm = re.escape((assistant_name or "Jarvis").strip().lower())
        clean = re.sub(
            rf"^\s*(?:(?:hey|okay|ok|wake\s+up)\s+)*{nm}\b[\s,.:!?-]*",
            "",
            (text or "").lower(),
        ).strip()
        clean = re.sub(r"[^\w\s']", " ", clean)
        toks = set(clean.split())
        if not toks:
            return None
        if toks.intersection({"no", "nope", "nah", "cancel", "nevermind", "never", "stop", "keep", "wait", "abort", "dont", "don't"}):
            return "no"
        if toks.intersection({"yes", "yeah", "yep", "yup", "ya", "sure", "ok", "okay", "confirm", "confirmed", "affirmative"}):
            return "yes"
        for phrase in ("do it", "go ahead", "proceed", "close all", "close them", "force close", "kill it", "force kill"):
            if phrase in clean:
                return "yes"
        return None

    def _resolve_clarification(self, cleaned: str, parsed: ParsedUtterance) -> str | None:
        pending = self._pending_clarification
        if not pending:
            return None

        nm = re.escape(self._assistant_name.strip().lower())
        low = re.sub(
            rf"^\s*(?:(?:hey|okay|ok|wake\s+up)\s+)*{nm}\b[\s,.:!?-]*",
            "",
            cleaned.lower(),
        ).strip().rstrip(".!?")
        if low in {"cancel", "never mind", "nevermind", "forget it", "no", "keep it", "keep it open"}:
            self._pending_clarification = None
            return "Cancelled."

        kind = pending["kind"]
        if kind == "confirm_force_close":
            self._pending_clarification = None
            ans = self._parse_oral_confirm(cleaned, self._assistant_name)
            if ans == "no":
                return "Cancelled. Left the app open."
            if ans == "yes":
                return self.registry.execute(
                    "force_close_app",
                    {"app_name": pending["app_name"], "pids": pending["pids"]},
                    confirmed=True,
                ).output
            return None

        if kind == "confirm_close_all":
            self._pending_clarification = None
            ans = self._parse_oral_confirm(cleaned, self._assistant_name)
            if ans == "no":
                return "Cancelled."
            if ans == "yes":
                return self.registry.execute("close_all_apps", {}, confirmed=True).output
            return None

        if kind == "confirm_force_close_multi":
            self._pending_clarification = None
            ans = self._parse_oral_confirm(cleaned, self._assistant_name)
            if ans == "no":
                return "Cancelled. Left remaining apps open."
            if ans == "yes":
                outputs = [
                    self.registry.execute(
                        "force_close_app",
                        {"app_name": it["app_name"], "pids": it["pids"]},
                        confirmed=True,
                    ).output
                    for it in pending.get("items", [])
                ]
                return " ".join(outputs) if outputs else "Done."
            return None

        if kind == "need_alarm_time" and self._scheduler is not None:
            hm = parse_time_hm(cleaned)
            if hm:
                self._pending_clarification = None
                return self.registry.execute(
                    "set_alarm", {"time_hm": hm, "label": pending.get("label") or "Alarm"}
                ).output
            return None

        if kind == "need_timer_duration" and self._scheduler is not None:
            sec = parse_duration_seconds(cleaned)
            if sec:
                self._pending_clarification = None
                return self.registry.execute(
                    "set_timer", {"seconds": sec, "label": pending.get("label") or "Timer"}
                ).output
            return None

        if kind == "choose_option":
            options: list[dict[str, Any]] = pending["options"]
            chosen: dict[str, Any] | None = None
            idx_map = {"1": 0, "first": 0, "one": 0, "2": 1, "second": 1, "two": 1, "3": 2, "third": 2}
            for tok in parsed.raw_tokens:
                if tok in idx_map and idx_map[tok] < len(options):
                    chosen = options[idx_map[tok]]
                    break
            if chosen is None:
                best_sc = 0.0
                for opt in options:
                    sc = float(fuzz.WRatio(low, opt["label"].lower()))
                    if opt["kind"] in low:
                        sc += 12.0
                    if sc > best_sc:
                        best_sc = sc
                        chosen = opt if sc >= 65.0 else chosen

            if chosen is None:
                self._pending_clarification = None
                return None

            self._pending_clarification = None
            return self._execute_option(chosen)

        self._pending_clarification = None
        return None

    def _execute_option(self, opt: dict[str, Any]) -> str:
        kind = opt["kind"]
        if kind == "app":
            return self.registry.execute("open_app", {"app_name": opt["value"]}).output
        if kind == "close_app":
            return self.registry.execute("close_app", {"app_name": opt["value"]}).output
        if kind == "folder":
            return self.registry.execute("open_folder", {"folder_name": opt["value"]}).output
        if kind == "file":
            return self.registry.execute("read_file", {"file_name": opt["value"]}).output
        return "I couldn't complete that option."

    def _ask_options(self, prompt_prefix: str, options: list[dict[str, Any]]) -> str:
        self._pending_clarification = {"kind": "choose_option", "options": options[:3]}
        labels = [f"{i}) {o['label']}" for i, o in enumerate(options[:3], 1)]
        return f"{prompt_prefix} " + " or ".join(labels) + "?"

    def _handle_navigation(self, p: ParsedUtterance) -> str | None:
        act_set = set(p.actions)
        nav_verbs = {"open", "show"}
        if act_set and not nav_verbs.intersection(act_set):
            return None
        if not (nav_verbs.intersection(act_set) or len(p.raw_tokens) <= 3):
            return None

        view_domains = {
            "voice": ("voice", "Opening Voice Diagnostics & Test."),
            "diagnostics": ("voice", "Opening Voice Diagnostics & Test."),
            "security": ("security", "Opening Security & Audit Log."),
            "audit": ("security", "Opening Security & Audit Log."),
            "settings": ("settings", "Opening Settings."),
            "tasks": ("tasks", "Opening Tasks & Indexed Apps."),
            "map": ("map", None),
            "calendar": ("calendar", None),
            "alarm": ("alarms", None),
            "music": ("music", None),
        }
        if p.target_tokens and not (p.domains.intersection({"voice", "security", "audit", "settings"})):
            return None

        for dom in ("voice", "diagnostics", "security", "audit", "settings", "tasks"):
            if dom in p.domains:
                view_name, msg = view_domains[dom]
                self._on_ui_navigate(view_name)
                return msg

        if "map" in p.domains and not p.target_tokens:
            self._on_ui_navigate("map")
            offline = bool(self._cfg.get("security", {}).get("offline_mode", True))
            tiles_on = bool(self._cfg.get("map", {}).get("tiles_enabled", False))
            self._audit.log_action("map_view", "local", "allowed", f"offline={offline} tiles={tiles_on}")
            if offline or not tiles_on:
                return "Opening Map view. Offline map is currently disabled."
            return "Opening Map view with OpenStreetMap tiles."

        if "calendar" in p.domains and self._calendar is not None and "google" not in p.raw_tokens and not ({"event", "meeting", "appointment"}.intersection(p.domains)):
            if "show" in p.actions or "open" in p.actions or p.raw_tokens == ["calendar"]:
                self._on_ui_navigate("calendar")
                summary = self._calendar.next_event_summary()
                self._audit.log_action("calendar_view", "local", "allowed", summary["title"])
                return f"Opening your local calendar. Next up: {summary['title']} ({summary['sub']})."

        if "music" in p.domains and self._music is not None and "play" not in p.actions and not p.target_tokens:
            self._on_ui_navigate("music")
            lib = self._music.list_library()
            return f"Opening your local Music library ({len(lib['tracks'])} tracks)."

        return None

    def _split_task_chain(self, cleaned: str) -> list[str]:
        """Split compound commands like 'open whatsapp and calculator' or 'open notepad then close calc'."""
        if self._pending_clarification is not None or not cleaned:
            return [cleaned]
        # Strip stray leading conversational connectors ("And Open Spotify." -> "Open Spotify.")
        # but keep math follow-ups ("and times 3", "and plus 50").
        cleaned = re.sub(
            r"^(?:and|then|so)\s+(?!times\b|plus\b|minus\b|divided\b|divide\b|multiplied\b|over\b|\*|\+|-|/)",
            "",
            cleaned.strip(),
            count=1,
            flags=re.I,
        ).strip()
        # Collapse speech-pause commas after a leading verb ("Close, Word 2016." -> "Close Word 2016.")
        cleaned = re.sub(
            r"^((?:please\s+)?(?:open|launch|start|close|shut\s+down|quit|exit|play|pause|stop|read|list|show))\s*,\s*",
            r"\1 ",
            cleaned,
            count=1,
            flags=re.I,
        )
        low = cleaned.lower().strip()
        # Allow sentence periods between distinct spoken clauses while keeping decimals & filenames intact
        has_sentence_split = bool(re.search(r"[a-zA-Z]\.\s+[a-zA-Z]", cleaned))
        if not has_sentence_split and not re.search(r"\b(?:and\s+then|then|and)\b|;|,", low):
            return [cleaned]

        # Keep "close all except ..." and multi-target selective closes together for parallel batching
        if re.search(r"\b(?:except|accept|expect|other\s+than|excluding|besides|leaving|but\s+keep)\b", low):
            return [cleaned]
        if re.search(r"\bkeep\b.+\bclose\b", low):
            return [cleaned]
        if re.match(r"^(?:please\s+)?(?:close|shut\s+down|shut|quit|exit|kill|terminate)\b", low):
            raw_parts = [
                pt.strip(" ,;.")
                for pt in re.split(r"\s*(?:(?<=[a-zA-Z])\.\s+|\band\s+then\b|\bthen\b|;|\band\b|,)\s*", cleaned, flags=re.I)
                if pt.strip(" ,;.")
            ]
            parsed_raw = [parse_utterance(pt) for pt in raw_parts]
            if len(raw_parts) >= 2 and all(
                (not pp.actions or pp.actions == ["close"]) for pp in parsed_raw[1:]
            ):
                return [cleaned]

        p_full = parse_utterance(cleaned)
        # Keep system queries, calendar descriptions, and single math expressions intact
        if {"time", "date", "cpu", "ram", "memory"}.intersection(p_full.raw_tokens) and len(p_full.actions) <= 1:
            return [cleaned]
        if p_full.domains.intersection({"calendar", "event", "meeting", "appointment"}):
            return [cleaned]
        try:
            if not p_full.domains.intersection({"alarm", "timer", "music"}) and "volume" not in p_full.raw_tokens:
                if try_evaluate_math(cleaned, last_value=self.memory.get("last_math_value")) is not None:
                    return [cleaned]
        except SafeMathError:
            return [cleaned]

        parts = [
            pt.strip(" ,;.")
            for pt in re.split(r"\s*(?:(?<=[a-zA-Z])\.\s+|\band\s+then\b|\bthen\b|;|\band\b|,)\s*", cleaned, flags=re.I)
            if pt.strip(" ,;.")
        ]
        if len(parts) < 2 or len(parts) > 5:
            return [cleaned]

        parsed_parts = [parse_utterance(pt) for pt in parts]
        # Case 1: Each sub-part carries its own action or distinct domain (e.g. 'open notepad and play chill')
        if all((pp.actions or pp.domains) and (pp.target_tokens or pp.domains or pp.actions) for pp in parsed_parts):
            if any(pp.actions and not pp.target_tokens and not pp.domains for pp in parsed_parts):
                pass
            else:
                return parts

        # Case 2: Shared leading verb with multiple targets (e.g. 'open whatsapp and calculator', 'Open Calculator, Apps, Spotify, Google Chrome')
        p0 = parsed_parts[0]
        lead_actions = [a for a in p0.actions if a in {"open", "close"}]
        rem_items = [
            (pt, pp)
            for pt, pp in zip(parts[1:], parsed_parts[1:])
            if not re.fullmatch(r"(?:the\s+|all\s+)?apps?", pt, flags=re.I)
        ]
        if (
            lead_actions
            and (p0.target_tokens or p0.domains)
            and rem_items
            and all(not pp.actions and (pp.target_tokens or pp.domains) for _, pp in rem_items)
        ):
            # Do not split only if an exact indexed app name matches the full phrase
            raw_phrase = re.sub(r"^(?:open|launch|start|close|shut\s+down|quit|exit)\s+", "", low).strip()
            exact_hit = any(
                a.name.lower() == raw_phrase or raw_phrase in [al.lower() for al in a.aliases]
                for a in self._actions._apps._apps  # noqa: SLF001
            )
            if exact_hit:
                return [cleaned]
            verb = lead_actions[0]
            dom = "folder " if p0.domains.intersection({"folder", "directory"}) else ""
            expanded = [parts[0]]
            for pt, _ in rem_items:
                expanded.append(f"{verb} {dom}{pt}".strip())
            return expanded

        return [cleaned]

    def _consolidate_batch_replies(self, replies: list[str]) -> str:
        """Group repetitive multi-app replies ('Notepad and Calculator are both already open, sir.')."""
        already_open: list[str] = []
        opened: list[str] = []
        not_running: list[str] = []
        other: list[str] = []

        for r in replies:
            rs = (r or "").strip()
            if not rs:
                continue
            if m := re.fullmatch(r"(.+?)\s+is already open\.", rs):
                name = m.group(1).strip()
                if name.lower() not in {a.lower() for a in already_open}:
                    already_open.append(name)
            elif m := re.fullmatch(r"Opening\s+(.+?)\.", rs):
                name = m.group(1).strip()
                if name.lower() not in {a.lower() for a in opened}:
                    opened.append(name)
            elif m := re.fullmatch(r"(.+?)\s+doesn't appear to be running right now(?:,\s*sir)?\.", rs):
                name = m.group(1).strip()
                if name.lower() not in {a.lower() for a in not_running}:
                    not_running.append(name)
            else:
                other.append(rs)

        parts: list[str] = []
        if opened:
            parts.append(self.comms.format_multi_opened(opened))
        if already_open:
            parts.append(self.comms.format_multi_already_open(already_open))
        if not_running:
            parts.append(self.comms.format_multi_not_running(not_running))
        parts.extend(other)
        return " ".join(parts)

    @staticmethod
    def _strip_leading_vocative(text: str, assistant_name: str = "Jarvis") -> str:
        """Strip leading assistant address ('Jarvis, ...', 'Hey Jarvis, ...', 'Okay Jarvis, ...') when a command follows."""
        s = (text or "").strip()
        if not s:
            return s
        nm = re.escape((assistant_name or "Jarvis").strip().lower())
        s = re.sub(
            rf"^\s*(?:(?:okay|ok|alright|hey|hi|hello|please|now|so|well|and|wake\s+up)[,\s]+)*{nm}\b[\s,.:!?-]+(?=\w)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        s = re.sub(
            r"^\s*(?:okay|ok|alright|well|now)[,\s]+(?=\w)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        return s

    def handle(self, text: str) -> str:
        """Process a command (or chain of commands) via ContextMemory, Tier 1 NLU, and ToolRegistry."""
        with self._lock:
            self.last_should_speak = True
            self.keep_conversation_open = True
            self.last_route = ""
            raw_input = (text or "").strip()
            if raw_input:
                self._on_cloud_cancel()
            if self._pending_clarification is None:
                raw_input = self._strip_leading_vocative(raw_input, self._assistant_name)
            tasks = self._split_task_chain(raw_input)
            if len(tasks) <= 1:
                normalized_input = tasks[0] if tasks else text
                reply = self._handle_inner(normalized_input)
                if not self.last_route:
                    self.last_route = self.registry.last_executed_tool or "handled"
                if reply:
                    self.memory.add_turn(normalized_input, reply)
                return reply

            replies: list[str] = []
            routes: list[str] = []
            any_speak = False
            for sub in tasks:
                self.last_should_speak = True
                self.last_route = ""
                sub_reply = self._handle_inner(sub)
                routes.append(self.last_route or self.registry.last_executed_tool or "handled")
                any_speak = any_speak or self.last_should_speak
                replies.append(sub_reply)
                self.memory.add_turn(sub, sub_reply)
                if self._pending_clarification is not None:
                    break
            self.last_should_speak = any_speak
            self.last_route = "+".join(routes)
            return self._consolidate_batch_replies(replies)

    def handle_with_state(self, text: str) -> tuple[str, bool, bool, bool, int, str]:
        """Atomically execute handle(text) and return (reply, should_speak, expects_followup, keep_open, ms, route)."""
        with self._lock:
            t0 = time.perf_counter()
            reply = self.handle(text)
            ms = int((time.perf_counter() - t0) * 1000)
            return (
                reply,
                bool(self.last_should_speak),
                self.expects_followup,
                bool(self.keep_conversation_open),
                ms,
                self.last_route or "unknown",
            )

    def _is_music_active(self) -> bool:
        ext_active = bool(self._is_music_active_fn()) if self._is_music_active_fn is not None else False
        return ext_active or bool(self._music_active_local)

    def _is_cloud_eligible(self) -> bool:
        """True only when cloud coordinator is wired, enabled, online, key present, and within daily quota."""
        if self._on_cloud_dispatch is None:
            return False
        cl = self._cfg.get("cloud", {}) if isinstance(self._cfg, dict) else {}
        sec = self._cfg.get("security", {}) if isinstance(self._cfg, dict) else {}
        if not bool(cl.get("enabled", False)) or bool(sec.get("offline_mode", True)):
            return False
        if self._cloud_status_fn is not None:
            ok, _ = self._cloud_status_fn()
            if not ok:
                return False
        if self._cloud_quota_reached_fn is not None and self._cloud_quota_reached_fn():
            return False
        return True

    def _dispatch_to_cloud(self, cleaned: str) -> str | None:
        if self._on_cloud_dispatch is None:
            return None
        save_req = self._parse_save_doc_request(cleaned)
        if save_req is not None and save_req.get("needs_generate"):
            default_save = str(self._cfg.get("files", {}).get("default_save_folder") or "")
            target_folder = save_req["folder"] or default_save
            try:
                accepted, cloud_ack, cloud_route = self._on_cloud_dispatch(
                    cleaned,
                    auto_save={
                        "folder": target_folder,
                        "title": save_req["title"],
                        "ext": save_req["ext"],
                    },
                )
            except TypeError:
                accepted, cloud_ack, cloud_route = self._on_cloud_dispatch(cleaned)
        else:
            accepted, cloud_ack, cloud_route = self._on_cloud_dispatch(cleaned)
        if accepted:
            self.keep_conversation_open = False
            self.last_route = cloud_route or "cloud_pending"
            self.last_should_speak = bool(cloud_ack) and cloud_route != "cloud_pending"
            return cloud_ack
        return None

    def _handle_music_playback_control(
        self,
        p: ParsedUtterance,
        lower: str,
        act_set: set[str],
        resolved_text: str,
        *,
        fast_only: bool = False,
    ) -> str | None:
        """Handle playback controls; 'next/skip' fires ONLY when music is active AND <= 3 words."""
        if self._music is None or p.domains.intersection({"alarm", "timer"}):
            return None
        word_count = len(re.findall(r"[a-zA-Z0-9']+", resolved_text or ""))
        music_noun = bool(p.domains.intersection({"music", "song", "track", "playlist"}))

        controls: list[tuple[str, str]] = [
            ("pause", "pause"),
            ("resume", "resume"),
            ("stop", "stop"),
            ("next", "next"),
        ]
        if not fast_only:
            controls = [
                ("forward", "forward"),
                ("rewind", "rewind"),
                ("pause", "pause"),
                ("resume", "resume"),
                ("stop", "stop"),
                ("next", "next"),
                ("prev", "prev"),
            ]

        for act, cmd_name in controls:
            if act not in act_set:
                continue
            if cmd_name == "next":
                # Stage B.3: next/skip fires ONLY when music is active AND utterance is <= 3 words
                if self._is_music_active() and word_count <= 3:
                    return self.registry.execute("music_control", {"action": "next"}).output
                continue
            if fast_only and cmd_name in ("stop", "pause", "resume") and word_count > 4 and not music_noun:
                continue
            return self.registry.execute("music_control", {"action": cmd_name}).output

        if "volume" in p.raw_tokens or "mute" in p.raw_tokens or "louder" in p.raw_tokens or "quieter" in p.raw_tokens:
            pct_m = re.search(r"\b(\d{1,3})\s*%?", lower)
            if "mute" in p.raw_tokens:
                self._on_music_command("volume_set", [], "0")
                self.last_should_speak = False
                self.last_route = "music_control"
                return self.comms.render("music_muted", mode=ResponseMode.COMMAND)
            if pct_m and ("set" in act_set or "to" in p.raw_tokens or "volume" in p.raw_tokens):
                val = max(0, min(100, int(pct_m.group(1))))
                self._on_music_command("volume_set", [], str(val))
                self.last_should_speak = False
                self.last_route = "music_control"
                return f"Set music volume to {val}%."
            if any(w in p.raw_tokens for w in ("down", "lower", "decrease", "reduce", "quieter", "soft", "less")):
                return self.registry.execute("music_control", {"action": "volume_down"}).output
            if any(w in p.raw_tokens for w in ("up", "increase", "raise", "louder", "higher", "more")):
                return self.registry.execute("music_control", {"action": "volume_up"}).output
        return None

    def _handle_datetime_fast(self, p: ParsedUtterance, lower: str) -> str | None:
        _time_concepts = {"travel", "zone", "zones", "dilation", "machine", "line", "frame", "limit", "management", "complexity"}
        _is_dt_query = bool(
            re.search(
                r"\b(?:what(?:'s|\s+is)?\s+(?:the\s+|your\s+|today(?:'s)?\s+)?(?:time|date|day)|"
                r"(?:current|local)\s+(?:time|date|day)|"
                r"(?:time|date|day)\s+(?:now|today|is\s+it|please)|"
                r"tell\s+(?:me\s+)?(?:the\s+|today(?:'s)?\s+)?(?:time|date|day)|"
                r"today(?:'s)?\s+date|what\s+day\s+is\s+(?:today|it)|check\s+(?:the\s+)?clock)\b",
                lower,
            )
        )
        if (
            not {"file", "folder"}.intersection(p.domains)
            and not _time_concepts.intersection(p.raw_tokens)
            and (
                _is_dt_query
                or (
                    {"time", "date", "day", "today", "clock"}.intersection(p.raw_tokens)
                    and len(p.raw_tokens) <= 5
                    and not {"possible", "impossible", "why", "how", "mean", "meaning", "explain", "about", "think"}.intersection(p.raw_tokens)
                )
            )
        ):
            return self.registry.execute("get_datetime", {}).output
        return None

    def _try_tier0_fast_path(
        self,
        resolved_text: str,
        p: ParsedUtterance,
        lower: str,
        act_set: set[str],
    ) -> str | None:
        """Small exact Tier 0 fast-path when Cloud agent is eligible."""
        # 1. stop / pause / resume / volume (and active short next)
        music_reply = self._handle_music_playback_control(p, lower, act_set, resolved_text, fast_only=True)
        if music_reply is not None:
            return music_reply

        # 2. time / date
        dt_reply = self._handle_datetime_fast(p, lower)
        if dt_reply is not None:
            return dt_reply

        # 3. alarms / timers with explicit numbers only
        if self._scheduler is not None:
            if "timer" in p.domains:
                sec = parse_duration_seconds(resolved_text)
                if sec:
                    lbl_txt = re.sub(r"\b\d+\s*(?:hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)\b", "", p.target_text).strip()
                    label = lbl_txt.title() if lbl_txt else "Timer"
                    return self.registry.execute("set_timer", {"seconds": sec, "label": label}).output
            if "alarm" in p.domains or ("remind" in p.raw_tokens and parse_time_hm(resolved_text)):
                hm = parse_time_hm(resolved_text)
                if hm:
                    lbl_txt = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?\b", "", p.target_text).strip()
                    label = lbl_txt.title() if lbl_txt else "Alarm"
                    return self.registry.execute("set_alarm", {"time_hm": hm, "label": label}).output

        # 4. "open <app>" only with high fuzzy confidence (>= 88)
        _non_app_info = bool(
            {"net", "internet", "web", "online", "weather", "trending", "news", "price", "score", "who", "what", "why", "how", "when", "where", "which", "explain", "compare", "song", "music"}.intersection(p.raw_tokens)
        )
        if (
            "open" in act_set
            and not _non_app_info
            and not p.domains.intersection({"alarm", "timer", "calendar", "music", "song", "track", "playlist", "folder", "directory", "file", "doc"})
        ):
            target = p.target_text
            if not target and "spotify" in p.domains:
                target = "spotify"
            if target and len(target.split()) <= 4:
                app_cands = self._actions._apps.search_candidates(target, limit=3)  # noqa: SLF001
                if (
                    app_cands
                    and app_cands[0][1] >= 88.0
                    and (len(app_cands) == 1 or (app_cands[0][1] - app_cands[1][1]) > 4.0)
                ):
                    return self.registry.execute("open_app", {"app_name": app_cands[0][0].name}).output
        return None

    def _handle_inner(self, text: str) -> str:
        self.registry.last_executed_tool = ""
        cleaned = (text or "").strip()
        if not cleaned:
            return "Type or say a command to begin."

        # 0a. Resolve pending clarification or force-close confirmation
        p_raw = parse_utterance(cleaned)
        if self._pending_clarification is not None:
            clarified = self._resolve_clarification(cleaned, p_raw)
            if clarified is not None:
                self.last_route = "clarification"
                return clarified

        # 0b. Strip residual leading address then resolve short-term RAM pronouns
        cleaned = self._strip_leading_vocative(cleaned) or cleaned
        resolved_text, resolved_kind = self.memory.resolve_pronouns(cleaned)
        p = parse_utterance(resolved_text)
        lower = p.normalized
        act_set = set(p.actions)

        nm_low = self._assistant_name.strip().lower()
        nm_re = re.escape(nm_low)
        norm_conv = re.sub(r"[^\w\s]", "", (resolved_text or "").lower()).strip()
        norm_conv = re.sub(r"\s+", " ", norm_conv)

        # Essential status, quiet, and live-mode controls stay instant regardless of cloud mode
        if re.search(
            r"\b(?:(?:r\s*u|are\s+you)\s+connected\s+to\s+(?:the\s+)?(?:cloud|claude|gemini)|connected\s+to\s+(?:the\s+)?(?:cloud|claude|gemini)|(?:cloud|gemini)\s+(?:connected|status|online|ready|working|active|enabled)|is\s+(?:the\s+)?(?:cloud|gemini)\s+(?:on|up|connected|ready|working))\b",
            norm_conv,
        ):
            self.last_route = "cloud_status"
            title = str(self._cfg.get("cloud", {}).get("user_title", "sir") or "sir").strip() or "sir"
            if self._cloud_status_fn is not None:
                connected, reason = self._cloud_status_fn()
                if connected:
                    return f"Yes, {title}. Gemini cloud is connected and ready."
                return f"No, {title}. {reason}"
            cl = self._cfg.get("cloud", {}) if isinstance(self._cfg, dict) else {}
            sec = self._cfg.get("security", {}) if isinstance(self._cfg, dict) else {}
            if bool(cl.get("enabled", False)) and not bool(sec.get("offline_mode", True)):
                return f"Yes, {title}. Cloud Brain is enabled."
            return f"No, {title}. Cloud Brain is not connected."

        if re.match(
            rf"^(?:please\s+|(?:hey\s+|okay\s+|ok\s+)?{nm_re}\s+)?"
            rf"(?:force\s+mute(?:\s+(?:the\s+)?(?:mic|microphone|yourself))?|"
            rf"mute\s+(?:the\s+)?(?:mic|microphone|yourself)|"
            rf"(?:turn\s+off|disable)\s+(?:the\s+)?(?:mic|microphone)|"
            rf"stop\s+listening)\b",
            norm_conv,
        ):
            self.keep_conversation_open = False
            self._on_live_mode(False)
            if self._on_force_mute is not None:
                self._on_force_mute(True)
            self.last_route = "force_mute"
            self.last_should_speak = False
            return "Microphone force-muted, sir."

        if re.match(
            rf"^(?:please\s+|(?:hey\s+|okay\s+|ok\s+)?{nm_re}\s+)?"
            rf"(?:unmute(?:\s+(?:the\s+)?(?:mic|microphone|yourself))?|"
            rf"(?:turn\s+on|enable)\s+(?:the\s+)?(?:mic|microphone))\b",
            norm_conv,
        ):
            if self._on_force_mute is not None:
                self._on_force_mute(False)
            self.last_route = "force_unmute"
            return "Microphone unmuted, sir."

        if (
            norm_conv in {"quiet", "shh", "shhh", "silence", "hush"}
            or re.match(
                rf"^(?:please\s+|(?:hey\s+|okay\s+|ok\s+)?{nm_re}\s+)?(?:shut\s+up|be\s+quiet|keep\s+quiet|stop\s+(?:talking|speaking)|quiet\s+please)\b",
                norm_conv,
            )
        ):
            self.keep_conversation_open = False
            self._on_live_mode(False)
            self.last_route = "voice_quiet"
            self.last_should_speak = False
            return "Standing by quietly, sir."

        if re.search(
            r"\b(?:(?:start|enable|enter|turn\s+on|begin|activate)\s+(?:jarvis\s+)?live(?:\s+talk|\s+sync|\s+conversation)?(?:\s+mode)?|"
            r"live\s+(?:talk|sync|conversation)\s+mode|talk\s+continuously)\b",
            norm_conv,
        ):
            self._on_live_mode(True)
            self.keep_conversation_open = True
            self.last_route = "live_mode_on"
            return "Live conversation mode is active, sir. Take your time — I'll stay with you until you tell me to stop."

        if re.search(
            r"\b(?:stop|end|exit|disable|turn\s+off|leave|pause)\s+(?:jarvis\s+)?live(?:\s+talk|\s+sync|\s+conversation)?(?:\s+mode)?\b",
            norm_conv,
        ):
            self._on_live_mode(False)
            self.keep_conversation_open = False
            self.last_route = "live_mode_off"
            return "Ended live conversation mode, sir."

        # Disabled email boundary (safety gate applies in both cloud and offline modes)
        if p.domains.intersection({"email", "mail", "inbox", "gmail"}):
            self._audit.log_action("email_disabled", lower, "blocked", "out of scope")
            return "Email is disabled."

        # Stage B: when Cloud Brain is eligible, use small exact Tier 0 fast-paths and route all else (including small talk) to Cloud LLM
        if self._is_cloud_eligible():
            fast_reply = self._try_tier0_fast_path(resolved_text, p, lower, act_set)
            if fast_reply is not None:
                return fast_reply
            dispatched = self._dispatch_to_cloud(cleaned)
            if dispatched is not None:
                return dispatched

        # 1. Help & offline fallback templates for greetings, wake-calls, check-ins, small talk, and farewells
        if "help" in p.raw_tokens or lower in {"commands", "capabilities"}:
            return HELP_TEXT

        if re.fullmatch(
            rf"(?:(?:hey|okay|ok)\s+(?:{nm_re}\s+)?)?(?:wake\s+up(?:\s+{nm_re})?|{nm_re}\s+wake\s+up|you\s+awake|rise\s+and\s+shine)",
            norm_conv,
        ):
            return self.comms.render("wake_call", mode=ResponseMode.CONVERSATIONAL)
        if norm_conv in {"im home", "i am home", f"im home {nm_low}", f"i am home {nm_low}", "back home", "im back home"}:
            return self.comms.render_presence("im_home")
        if norm_conv in {"im back", "i am back", f"im back {nm_low}", f"i am back {nm_low}"}:
            return self.comms.render_presence("im_back")
        if norm_conv in {"good morning", "morning", f"good morning {nm_low}"}:
            return self.comms.render_presence("good_morning")
        if norm_conv in {"good afternoon", "afternoon", f"good afternoon {nm_low}"}:
            return self.comms.render("good_afternoon", mode=ResponseMode.CONVERSATIONAL)
        if norm_conv in {"good evening", "evening", f"good evening {nm_low}"}:
            return self.comms.render("good_evening", mode=ResponseMode.CONVERSATIONAL)
        if norm_conv in {"good night", "goodnight", "night", f"good night {nm_low}", "sweet dreams"}:
            self.keep_conversation_open = False
            return self.comms.render_presence("good_night")
        if norm_conv in {
            "hi", "hello", "hey", "hey there",
            nm_low, f"hi {nm_low}", f"hello {nm_low}", f"hey {nm_low}", f"okay {nm_low}", f"ok {nm_low}", f"yo {nm_low}",
        }:
            return self.comms.render("greeting", mode=ResponseMode.CONVERSATIONAL)
        if norm_conv in {
            "thanks", "thank you", "thank you very much", "appreciate it", "well done", "good job",
        }:
            return self.comms.render_presence("thanks")
        if norm_conv in {
            "are you there", "you there", "how are you", "how are you doing",
            "hows it going", "how is it going", "are you online", "status check",
        }:
            return self.comms.render_presence("how_are_you")
        if norm_conv in {
            "bye", "goodbye", "good bye", f"bye {nm_low}", f"goodbye {nm_low}", f"good bye {nm_low}",
            "bye bye", "see you", "see ya", "take care",
            "thats all", "that will be all", "dismissed", "stand down",
        }:
            self.keep_conversation_open = False
            self._on_live_mode(False)
            return self.comms.render("farewell", mode=ResponseMode.CONVERSATIONAL)

        # 3. Safe Math & Unit Conversions (before app/generic rules; ignore alarm/timer/calendar/music/volume phrases)
        if not p.domains.intersection({"alarm", "timer", "calendar", "event", "meeting", "music"}) and "volume" not in p.raw_tokens:
            try:
                math_res = try_evaluate_math(resolved_text, last_value=self.memory.get("last_math_value"))
                if math_res is not None:
                    self.memory.set_math(math_res.value, math_res.expression)
                    self._on_math_result(math_res.to_dict())
                    self._audit.log_action("calculate", math_res.expression, "allowed", math_res.formatted)
                    return math_res.spoken
            except SafeMathError as exc:
                return f"Math error: {exc}"

        # 4. Close Apps ("close calculator", "close word and calculator", "close all", "close all except chrome")
        if "close" in act_set and not p.domains.intersection({"alarm", "timer", "music"}):
            raw_low = resolved_text.lower().strip().rstrip(".!?")
            m_exc = re.search(
                r"\b(?:except(?:\s+for)?|accept(?:\s+for)?|expect(?:\s+for)?|other\s+than|excluding|besides|leaving|but\s+keep)\b[\s,:]*([^\n]+)$",
                raw_low,
            )
            if m_exc:
                return self.registry.execute(
                    "close_apps_except", {"except_apps": m_exc.group(1).strip()}
                ).output
            m_keep = re.search(r"\bkeep\s+(.+?)\s+(?:and\s+)?close\s+(?:all|everything)", raw_low)
            if m_keep:
                return self.registry.execute(
                    "close_apps_except", {"except_apps": m_keep.group(1).strip()}
                ).output
            if "all" in p.raw_tokens or "everything" in p.raw_tokens:
                return self.registry.execute("close_all_apps", {}).output

            # Check selective multi-app close ("close calculator and chrome", "close word, chrome and notepad")
            raw_after_verb = re.sub(
                r"^(?:please\s+)?(?:close|shut\s+down|shut|quit|exit|kill|terminate)(?:\s+(?:the|apps?))?\s+",
                "",
                raw_low,
            ).strip()
            if re.search(r"\s*(?:(?<=[a-zA-Z])\.\s+|,|\band\b|\bthen\b)\s*", raw_after_verb):
                cand_targets = [
                    t.strip()
                    for t in re.split(
                        r"\s*(?:(?<=[a-zA-Z])\.\s+|,|\band\s+then\b|\bthen\b|\band\b)\s*",
                        raw_after_verb,
                    )
                    if t.strip()
                ]
                if len(cand_targets) >= 2:
                    return self._tool_close_selective(cand_targets)

            target = p.target_text
            if not target and "spotify" in p.domains:
                target = "spotify"
            if not target and resolved_kind == "app":
                target = self.memory.get("last_app") or ""
            if not target:
                running = self._app_ctrl.find_running_indexed(None)
                if not running:
                    return "Which app? None are running."
                opts = [
                    {"kind": "close_app", "label": item["app"].name, "value": item["app"].name}
                    for item in running[:3]
                ]
                return self._ask_options("Which app:", opts)
            return self.registry.execute("close_app", {"app_name": target}).output

        # 5. Disabled Spotify music streaming (allow "open spotify" as an app, block streaming music via Spotify)
        if ("spotify" in p.domains or "spotify" in p.raw_tokens) and (
            "play" in act_set or bool(p.domains.intersection({"music", "song", "track", "vibes", "playlist"}))
        ):
            self._audit.log_action("spotify_disabled", lower, "blocked", "streaming disabled")
            return "Spotify streaming is disabled. I play local audio only."

        # 6. Google Calendar optional external browser command (asks confirmation, respects Offline Mode)
        if "google" in p.raw_tokens and "calendar" in p.domains:
            if self._cfg.get("security", {}).get("offline_mode", True):
                self._audit.log_action("google_calendar", "https://calendar.google.com", "blocked", "offline_mode=true")
                return "Offline Mode is active, so external browser links are disabled. Use your local Calendar tab or turn off Offline Mode."
            self._on_confirm_external("open_google_calendar", "https://calendar.google.com")
            self._audit.log_action("google_calendar", "https://calendar.google.com", "allowed", "awaiting user confirmation")
            return "Please confirm in the dialog if you want to open Google Calendar in your external browser."

        # 7. UI tab navigation shortcuts
        nav_reply = self._handle_navigation(p)
        if nav_reply is not None:
            return nav_reply

        # 8. Local Calendar intents
        if self._calendar is not None and (p.domains.intersection({"calendar", "event", "meeting", "appointment"}) or "schedule" in p.raw_tokens):
            if m := re.match(
                r"^(?:add|schedule|create)\s+(?:an?\s+)?(?:event|meeting|appointment)\s+(.+?)\s+(?:on\s+(\d{4}-\d{2}-\d{2}|today|tomorrow)\s+)?(?:at\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?))$",
                lower,
            ):
                title = m.group(1).strip()
                date_tok = (m.group(2) or "today").strip()
                hm = parse_time_hm(m.group(3))
                if hm:
                    now = datetime.datetime.now()
                    if date_tok == "today":
                        day = now.date()
                    elif date_tok == "tomorrow":
                        day = now.date() + datetime.timedelta(days=1)
                    else:
                        day = datetime.date.fromisoformat(date_tok)
                    start_iso = f"{day.isoformat()}T{hm}"
                    ev = self._calendar.add_event(title=title.title(), start_iso=start_iso)
                    self._audit.log_action("calendar_add", ev["title"], "allowed", ev["start_iso"])
                    return f"Added '{ev['title']}' to your local calendar for {ev['start_iso'].replace('T', ' ')}."

            events = self._calendar.list_events(include_past=False, limit=5)
            self._audit.log_action("calendar_list", "local", "allowed", f"count={len(events)}")
            if not events:
                return "Your local calendar has no upcoming events."
            lines = [f"{ev['title']} ({ev['start_iso'].replace('T', ' ')})" for ev in events]
            return "Upcoming events: " + "; ".join(lines) + "."

        # 9. Alarms & Timers
        if self._scheduler is not None:
            if "timer" in p.domains:
                if "cancel" in act_set or "stop" in act_set:
                    n = self._scheduler.cancel_all_timers()
                    self._audit.log_action("timer_cancel_all", "timers", "allowed", f"removed={n}")
                    return f"Cancelled {n} running timer(s)." if n else "No running timers to cancel."
                if ("show" in act_set or "list" in act_set) and not parse_duration_seconds(resolved_text):
                    timers = self._scheduler.list_timers()
                    if not timers:
                        return "You have no active timers."
                    return "Timers: " + ", ".join(f"{t['label']} ({t['remaining_sec']}s left)" for t in timers[:5])
                sec = parse_duration_seconds(resolved_text)
                if sec:
                    lbl_txt = re.sub(r"\b\d+\s*(?:hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)\b", "", p.target_text).strip()
                    label = lbl_txt.title() if lbl_txt else "Timer"
                    return self.registry.execute("set_timer", {"seconds": sec, "label": label}).output
                self._pending_clarification = {"kind": "need_timer_duration", "label": p.target_text.title() or "Timer"}
                return "How long should I set the timer for?"

            if "alarm" in p.domains or ("remind" in p.raw_tokens and parse_time_hm(resolved_text)):
                if ("show" in act_set or "list" in act_set or "open" in act_set) and not parse_time_hm(resolved_text):
                    if "open" in act_set:
                        self._on_ui_navigate("alarms")
                    alarms = self._scheduler.list_alarms()
                    if not alarms:
                        return "You have no alarms set."
                    return "Alarms: " + ", ".join(f"{a['time_hm']} ({a['label']})" for a in alarms[:5])
                hm = parse_time_hm(resolved_text)
                if hm:
                    lbl_txt = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?\b", "", p.target_text).strip()
                    label = lbl_txt.title() if lbl_txt else "Alarm"
                    return self.registry.execute("set_alarm", {"time_hm": hm, "label": label}).output
                self._pending_clarification = {"kind": "need_alarm_time", "label": p.target_text.title() or "Alarm"}
                return "What time should I set the alarm for?"

        # 10. Music Controls & Local Library
        if self._music is not None:
            music_ctrl_reply = self._handle_music_playback_control(p, lower, act_set, resolved_text, fast_only=False)
            if music_ctrl_reply is not None:
                return music_ctrl_reply

            if "shuffle" in act_set or "shuffle" in p.raw_tokens:
                q_shuf = re.sub(r"\b(?:the|queue|songs?|tracks?|music|playlist|up)\b", "", p.target_text, flags=re.I).strip()
                if q_shuf and q_shuf not in {"random", "all"}:
                    play_msg = self.registry.execute("play_music", {"query": q_shuf}).output
                    self.registry.execute("music_control", {"action": "shuffle"})
                    self.last_should_speak = False
                    return play_msg
                return self.registry.execute("music_control", {"action": "shuffle"}).output

            if "random" in act_set or "random" in p.raw_tokens:
                return self.registry.execute("play_music", {"query": "random"}).output

            _chat_music_q = (
                bool({"who", "what", "why", "how", "when", "where", "which", "suggest", "recommend", "explain", "about", "history", "meaning", "think"}.intersection(p.raw_tokens))
                and "play" not in act_set
            )
            if not _chat_music_q and (
                "play" in act_set or p.domains.intersection({"music", "song", "track", "vibes", "playlist"})
            ):
                return self.registry.execute("play_music", {"query": p.target_text}).output

        # 11. Date, Time & System Resources
        dt_reply = self._handle_datetime_fast(p, lower)
        if dt_reply is not None:
            return dt_reply

        if {"cpu", "ram", "memory", "resources", "usage"}.intersection(p.raw_tokens) or ("system" in p.raw_tokens and "status" in p.raw_tokens):
            return self.registry.execute("get_system_stats", {}).output

        # 11b. Save current plan/draft (or generate & save) as a shareable document in Desktop/Documents/Downloads
        save_req = self._parse_save_doc_request(cleaned)
        if save_req is not None:
            default_save = str(self._cfg.get("files", {}).get("default_save_folder") or "")
            target_folder = save_req["folder"] or default_save
            draft = self._get_latest_draft()
            if save_req["needs_generate"] and self._on_cloud_dispatch is not None:
                try:
                    accepted, cloud_ack, cloud_route = self._on_cloud_dispatch(
                        cleaned,
                        auto_save={
                            "folder": target_folder,
                            "title": save_req["title"],
                            "ext": save_req["ext"],
                        },
                    )
                except TypeError:
                    accepted, cloud_ack, cloud_route = self._on_cloud_dispatch(cleaned)
                if accepted:
                    self.keep_conversation_open = False
                    self.last_route = cloud_route or "cloud_pending"
                    self.last_should_speak = bool(cloud_ack) and cloud_route != "cloud_pending"
                    return cloud_ack
            if draft is not None:
                block_title = next(
                    (
                        str(b.get("title") or "").strip()
                        for b in (draft.get("blocks") or [])
                        if str(b.get("title") or "").strip()
                    ),
                    "",
                )
                doc_title = save_req["title"] or block_title or str(draft.get("query") or f"{self._assistant_name} Notes")
                doc_body = format_cloud_result_as_document(
                    title=doc_title,
                    query=str(draft.get("query") or ""),
                    spoken=str(draft.get("spoken") or ""),
                    blocks=list(draft.get("blocks") or []),
                    ext=save_req["ext"],
                    assistant_name=self._assistant_name,
                )
                return self.registry.execute(
                    "save_document",
                    {
                        "title": doc_title,
                        "content": doc_body,
                        "folder": target_folder,
                        "ext": save_req["ext"],
                    },
                ).output
            title_usr = str(self._cfg.get("cloud", {}).get("user_title", "sir") or "sir").strip() or "sir"
            return (
                f"There isn't an active plan or draft to save yet, {title_usr}. "
                "Ask me to create a plan or write something first, then ask me to save it to your Desktop."
            )

        # 11c. Rename an allowed file ("rename it to X", "rename the file I just created to X")
        ren_req = self._parse_rename_request(cleaned)
        if ren_req is not None:
            if not ren_req["new_name"]:
                return "What would you like me to rename that file to?"
            src = ren_req["source"]
            if ren_req["recent"] or not src:
                src = str(self.memory.get("last_saved_path") or self.memory.get("last_file") or "")
            if not src:
                return "Which file should I rename?"
            return self.registry.execute(
                "rename_file",
                {
                    "source": src,
                    "new_name": ren_req["new_name"],
                    "folder": ren_req["folder"],
                },
                confirmed=True,
            ).output

        # 12. Files & Folders
        if "list" in act_set or (
            "show" in act_set
            and "file" in p.domains
            and not p.domains.intersection({"calendar", "alarm", "timer", "map", "music"})
        ):
            default_list = str(self._cfg.get("files", {}).get("default_list_folder") or "documents")
            target = p.target_text or default_list
            return self.registry.execute("list_files", {"folder_name": target}).output

        if "read" in act_set or (
            ("file" in p.domains or "doc" in p.domains)
            and not act_set.intersection({"open", "close"})
            and not re.search(r"\b(?:save|store|export|write|create|make|rename)\b", lower)
        ):
            target = p.target_text
            if not target:
                return "Read which file?"
            explicit_path = next((t for t in p.raw_tokens if "\\" in t or "/" in t or ":" in t), None)
            if explicit_path:
                return self.registry.execute("read_file", {"file_name": explicit_path}).output
            file_cands = self._actions.search_files(target, limit=3)
            if len(file_cands) >= 2 and (file_cands[0][1] - file_cands[1][1]) <= 4.0 and file_cands[0][1] < 98.0:
                opts = [{"kind": "file", "label": c[0].name, "value": str(c[0])} for c in file_cands[:2]]
                return self._ask_options("Which file did you mean:", opts)
            return self.registry.execute("read_file", {"file_name": target}).output

        if p.domains.intersection({"folder", "directory"}):
            target = p.target_text
            if not target:
                return "Open which folder?"
            folder_cands = self._actions.search_folders(target, limit=3)
            if len(folder_cands) >= 2 and (folder_cands[0][1] - folder_cands[1][1]) <= 4.0 and folder_cands[0][1] < 98.0:
                opts = [{"kind": "folder", "label": c[0].name, "value": str(c[0])} for c in folder_cands[:2]]
                return self._ask_options("Which folder did you mean:", opts)
            if folder_cands:
                return self.registry.execute("open_folder", {"folder_name": str(folder_cands[0][0])}).output
            return self.registry.execute("open_folder", {"folder_name": target}).output

        # 13. Open / Launch / Start Apps (or Folders) via rapidfuzz
        # Avoid hijacking web/info/chat questions ("Check the net and tell me...", "Show me why...") into app launches
        _web_or_info_q = bool(
            {"net", "internet", "web", "online", "weather", "trending", "news", "price", "score", "who", "what", "why", "how", "when", "where", "which", "explain", "compare", "song", "music"}.intersection(p.raw_tokens)
        )
        if act_set.intersection({"open", "show"}) and not _web_or_info_q:
            target = p.target_text
            if not target and "spotify" in p.domains:
                target = "spotify"
            if not target:
                return "Open which app or folder?"

            app_cands = self._actions._apps.search_candidates(target, limit=3)  # noqa: SLF001
            folder_cands = self._actions.search_folders(target, limit=2)

            top_app = app_cands[0] if app_cands else None
            top_folder = folder_cands[0] if folder_cands else None

            # "show"/"check" alone (without "open"/"launch"/"start") only launches an app when score is very strong (>=86)
            if "open" not in act_set:
                best_score = max(top_app[1] if top_app else 0.0, top_folder[1] if top_folder else 0.0)
                if best_score < 86.0:
                    app_cands = []
                    folder_cands = []
                    top_app = None
                    top_folder = None

            if top_app or top_folder:
                if top_app and top_folder and top_app[1] >= 78.0 and top_folder[1] >= 78.0 and abs(top_app[1] - top_folder[1]) <= 6.0:
                    opts = [
                        {"kind": "app", "label": top_app[0].name, "value": top_app[0].name},
                        {"kind": "folder", "label": top_folder[0].name, "value": str(top_folder[0])},
                    ]
                    return self._ask_options("Did you mean", opts)

                if len(app_cands) >= 2 and (app_cands[0][1] - app_cands[1][1]) <= 4.0 and app_cands[0][1] < 96.0:
                    opts = [{"kind": "app", "label": c[0].name, "value": c[0].name} for c in app_cands[:2]]
                    return self._ask_options("Which app did you mean:", opts)

                if top_app and (not top_folder or top_app[1] >= top_folder[1]):
                    return self.registry.execute("open_app", {"app_name": top_app[0].name}).output
                if top_folder:
                    return self.registry.execute("open_folder", {"folder_name": str(top_folder[0])}).output
            elif "open" in act_set:
                return self.registry.execute("open_app", {"app_name": target}).output

        # 14. Optional chat-only local LLM (Ollama)
        llm_reply = self._ask_ollama(cleaned)
        if llm_reply:
            self.last_route = "ollama_chat"
            return self.comms.polish(llm_reply, ResponseMode.CONVERSATIONAL)

        # 15. Optional async Cloud Brain fallback (only when Tier 0 misses and cloud is enabled)
        dispatched = self._dispatch_to_cloud(cleaned)
        if dispatched is not None:
            return dispatched

        self.keep_conversation_open = False
        self.last_route = "unknown"
        return self.comms.render("unknown", ok=False, mode=ResponseMode.CONVERSATIONAL)
