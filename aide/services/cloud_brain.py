"""Async Cloud Brain worker: offloads Tier-1 fallback LLM calls off voice/UI threads."""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections import deque
from typing import Any, Callable

from ..config import DEFAULT_GEMINI_MODEL, log_runtime, resolve_cloud_model, resolve_cloud_model_for_tier
from ..security.audit import AuditLogger
from ..security.network_guard import NetworkBlockedError, NetworkGuard
from .cloud_llm import (
    CloudAuthError,
    CloudConfigError,
    CloudInvalidJsonError,
    CloudModelError,
    CloudProvider,
    CloudRateLimitError,
    CloudTimeoutError,
    CloudTransientError,
    _scrub_secret,
    create_cloud_provider,
)
from .cloud_schema import CloudSchemaError, generate_validated_cloud_response
from .live_data import fetch_live_context
from .persona import build_system_prompt_from_cfg, normalize_user_title

MAX_HISTORY_TURNS = 10
MAX_TURN_CHARS = 800
_STRONG_TIER_RE = re.compile(
    r"\b(?:plan|trip|itinerary|vacation|schedule|roadmap|budget|compare|comparison|"
    r"difference|differences|vs\.?|versus|research|analyze|analyse|explain|"
    r"recommend|pros\s+and\s+cons|strategy|study\s+plan|guide|architecture|"
    r"design|summarize|draft\s+a|write\s+a)\b",
    re.IGNORECASE,
)
_UNCACHEABLE_QUERY_RE = re.compile(
    r"\b(?:weather|temperature|forecast|price|stock|score|news|trending|live|"
    r"today|now|time|date|timer|alarm|calendar|music|song|file|files|folder|"
    r"open|close|rename|save|delete|send|run|"
    r"joke|jokes|funny|humor|humour|riddle|roast|pun|quote|story|poem|"
    r"hi|hello|hey|thanks|thank\s+you|okay|ok|alright|bye|goodbye|"
    r"morning|afternoon|evening|night|how\s+are\s+you|who\s+are\s+you|"
    r"what\s+can\s+you\s+do|feel|feeling|energy|opinion|think|chat|talk|"
    r"anything|something|another|again|tell\s+me\s+a|tell\s+a)\b",
    re.IGNORECASE,
)

_PLAYBACK_INTENT_RE = re.compile(
    r"\b(?:plays?|playing|played|put\s+on|listen(?:ing)?|songs?|tracks?|music|playlists?|"
    r"pauses?|pausing|stops?|stopping|resumes?|resuming|skips?|skipping|next|prev|previous|"
    r"shuffles?|shuffling|volume|mute|unmute|louder|quieter)\b",
    re.IGNORECASE,
)
_INFO_OR_COMPARE_RE = re.compile(
    r"\b(?:compare|comparison|difference|differences|vs\.?|versus|between|pros|cons|features|pricing|explain|why|how|what)\b",
    re.IGNORECASE,
)
_APP_OPEN_INTENT_RE = re.compile(r"\b(?:opens?|opening|launch(?:es|ing)?|starts?|starting|runs?|running|switch(?:es|ing)?)\b", re.IGNORECASE)
_APP_CLOSE_INTENT_RE = re.compile(r"\b(?:closes?|closing|shuts?|shutting|quits?|exits?|kills?|terminates?)\b", re.IGNORECASE)
_FILE_INTENT_RE = re.compile(
    r"\b(?:saves?|saving|stores?|exports?|writes?|renames?|renaming|reads?|reading|inspects?|lists?|listing|"
    r"files?|folders?|directory|desktop|documents?|downloads?)\b",
    re.IGNORECASE,
)
_TIME_SCHED_INTENT_RE = re.compile(
    r"\b(?:timers?|countdowns?|alarms?|reminds?|reminders?|wake|seconds?|minutes?|hours?|am|pm)\b",
    re.IGNORECASE,
)


class _RouterToolMismatchError(RuntimeError):
    """Raised internally when router model selects a tool misaligned with user intent."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(f"Tool mismatch for router tier: {tool_name}")
        self.tool_name = tool_name


def is_tool_intent_mismatch(tool_name: str, utterance: str) -> bool:
    """Return True if a router-tier tool call clearly contradicts the user's intent."""
    text = (utterance or "").strip()
    name = (tool_name or "").strip().lower()
    if name in ("play_music", "music_control"):
        if not _PLAYBACK_INTENT_RE.search(text):
            return True
        if _INFO_OR_COMPARE_RE.search(text) and not re.search(
            r"\b(?:plays?|playing|played|pauses?|stops?|resumes?|skips?|shuffles?|mute)\b", text, re.IGNORECASE
        ):
            return True
        return False
    if name in ("open_app", "open_folder"):
        return not bool(_APP_OPEN_INTENT_RE.search(text))
    if name in ("close_app", "force_close_app", "close_all_apps", "close_apps_except"):
        return not bool(_APP_CLOSE_INTENT_RE.search(text))
    if name in ("save_document", "rename_file", "read_file", "list_files"):
        return not bool(_FILE_INTENT_RE.search(text))
    if name in ("set_timer", "set_alarm"):
        return not bool(_TIME_SCHED_INTENT_RE.search(text))
    return False


def classify_query_tier(utterance: str) -> str:
    """Choose 'strong' model tier for planning/research/complex queries and 'router' otherwise."""
    text = (utterance or "").strip()
    if _STRONG_TIER_RE.search(text):
        return "strong"
    if len(text.split()) >= 12:
        return "strong"
    return "router"


def classify_cloud_error(
    exc: BaseException,
    *,
    title: str = "sir",
    model_name: str = "",
) -> tuple[str, str]:
    """Map an exception to (category, short honest user message) with zero secret leakage."""
    if isinstance(exc, CloudTimeoutError):
        return "timeout", f"Cloud request timed out, {title}."
    if isinstance(exc, CloudRateLimitError):
        return "quota_cap", f"Gemini rate limit reached (HTTP 429), {title}."
    if isinstance(exc, CloudAuthError):
        return "auth", f"Gemini key rejected, {title}. Please check your key."
    if isinstance(exc, NetworkBlockedError):
        return "network_blocked", f"Network request blocked by NetworkGuard, {title}."
    if isinstance(exc, CloudModelError):
        mdl = model_name or "unset"
        return "bad_model", f"Invalid or unavailable Gemini model '{mdl}', {title}."
    if isinstance(exc, (CloudInvalidJsonError, CloudSchemaError)):
        return "invalid_response", f"Gemini returned an invalid response, {title}."
    if isinstance(exc, CloudConfigError):
        if "key" in str(exc).lower():
            return "auth", f"Gemini API key is missing, {title}."
        return "bad_model", f"Cloud configuration is invalid, {title}."
    return "unavailable", f"Cloud service is unavailable right now, {title}."


def _summarize_blocks_for_history(spoken: str, blocks: list[dict[str, Any]]) -> str:
    """Build compact memory of spoken + structured blocks so follow-ups retain plan context."""
    parts: list[str] = [spoken] if spoken else []
    for b in blocks[:3]:
        btype = b.get("type")
        title = str(b.get("title") or "").strip()
        if btype == "text":
            body = str(b.get("markdown_lite") or "").strip()
            snippet = f"{title}: {body}" if title else body
            if snippet:
                parts.append(snippet)
        elif btype == "table":
            cols = ", ".join(str(c) for c in (b.get("columns") or [])[:5])
            rows_cnt = len(b.get("rows") or [])
            parts.append(f"[Table {title or 'Summary'} ({rows_cnt} rows: {cols})]")
    joined = "\n".join(parts).strip()
    return joined[:MAX_TURN_CHARS]


class CloudBrainCoordinator:
    """Manages non-blocking Cloud LLM requests, hard timeouts, cancellation, quota, and safe short history."""

    def __init__(
        self,
        *,
        audit: AuditLogger,
        network_guard: NetworkGuard,
        key_getter: Callable[[], str | None],
        on_result: Callable[[dict[str, Any]], None],
        on_error: Callable[[str, bool], None],
        provider_factory: Callable[[dict[str, Any], str], CloudProvider] | None = None,
        tools_getter: Callable[[], list[dict[str, Any]]] | None = None,
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._audit = audit
        self._guard = network_guard
        self._key_getter = key_getter
        self._on_result = on_result
        self._on_error = on_error
        self._provider_factory = provider_factory
        self._tools_getter = tools_getter
        self._tool_executor = tool_executor

        self._lock = threading.Lock()
        self._active_req_id = 0
        self._active_cancel: threading.Event | None = None
        self._active_thread: threading.Thread | None = None
        self._pending = False
        self._stopping = False
        self._last_error: dict[str, Any] | None = None
        self._startup_probe: dict[str, Any] | None = None
        # Cloud-only conversation history (never contains file contents, notifications, or audit data)
        self._history: deque[dict[str, str]] = deque(maxlen=MAX_HISTORY_TURNS)
        self._recent_replies: deque[str] = deque(maxlen=10)
        # Short-TTL response cache: (tier, normalized_utterance) -> (expires_monotonic, cached_result)
        self._cache: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}

    def get_startup_probe(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._startup_probe) if self._startup_probe else None

    def probe_startup(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Make one tiny startup test call when cloud is eligible and report model, status, error_category."""
        cl = dict(cfg.get("cloud", {}) if isinstance(cfg, dict) else {})
        provider_name = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
        model_name, model_source = resolve_cloud_model(cfg)
        if not cl.get("model") and model_name:
            cl["model"] = model_name
        eff_cfg = dict(cfg) if isinstance(cfg, dict) else {}
        eff_cfg["cloud"] = cl
        title = normalize_user_title(cl.get("user_title", "sir"))

        if not self.is_eligible(cfg):
            sec = cfg.get("security", {}) if isinstance(cfg, dict) else {}
            if not bool(cl.get("enabled", False)):
                cat = "disabled"
            elif bool(sec.get("offline_mode", True)):
                cat = "network_blocked"
            else:
                cat = "auth"
            res = {
                "model": model_name or "unset",
                "model_source": model_source,
                "status": "skipped",
                "error_category": cat,
                "duration_ms": 0,
                "ts": time.time(),
            }
            with self._lock:
                self._startup_probe = res
            log_runtime("CLOUD_PROBE", f"model={res['model']} status=skipped error_category={cat}")
            return res

        t0 = time.perf_counter()
        try:
            api_key = (self._key_getter() or "").strip()
            if not api_key:
                raise CloudConfigError("Missing cloud API key.")
            probe_cfg = dict(eff_cfg)
            probe_cl = dict(cl)
            probe_cl["max_output_tokens"] = 32
            probe_timeout = max(1.0, min(float(cl.get("probe_timeout_sec", 4.0)), 10.0))
            probe_cl["timeout_sec"] = min(float(cl.get("timeout_sec", 20)), probe_timeout)
            probe_cfg["cloud"] = probe_cl
            provider = (
                self._provider_factory(probe_cfg, api_key)
                if self._provider_factory is not None
                else create_cloud_provider(
                    probe_cfg,
                    api_key=api_key,
                    request_scope=self._guard.cloud_request_scope,
                )
            )
            generate_validated_cloud_response(
                provider,
                'Respond ONLY with JSON: {"spoken": "OK", "blocks": []}',
                [{"role": "user", "text": "ping"}],
                max_repairs=0,
            )
            dur_ms = int((time.perf_counter() - t0) * 1000)
            res = {
                "model": model_name or "unset",
                "model_source": model_source,
                "status": "ok",
                "error_category": None,
                "duration_ms": dur_ms,
                "ts": time.time(),
            }
            with self._lock:
                self._startup_probe = res
                self._last_error = None
            self._audit.log_action(
                "cloud_probe",
                provider_name,
                "ok",
                f"model={model_name} source={model_source} duration_ms={dur_ms}",
            )
            log_runtime("CLOUD_PROBE", f"model={model_name} status=ok error_category=none duration_ms={dur_ms}")
            return res
        except BaseException as exc:
            dur_ms = int((time.perf_counter() - t0) * 1000)
            raw_key = str(self._key_getter() or "").strip()
            err_detail = _scrub_secret(str(exc).replace("\n", " "), raw_key)[:160]
            cat, msg = classify_cloud_error(exc, title=title, model_name=model_name)
            res = {
                "model": model_name or "unset",
                "model_source": model_source,
                "status": "error",
                "error_category": cat,
                "message": msg,
                "duration_ms": dur_ms,
                "ts": time.time(),
            }
            with self._lock:
                self._startup_probe = res
                self._last_error = {"category": cat, "message": msg, "ts": time.time()}
            self._audit.log_action(
                "cloud_probe",
                provider_name,
                "fail",
                f"category={cat} model={model_name} duration_ms={dur_ms} reason={type(exc).__name__}: {err_detail}",
            )
            log_runtime(
                "CLOUD_PROBE",
                f"model={model_name} status=error error_category={cat} duration_ms={dur_ms} reason={type(exc).__name__}: {err_detail}",
            )
            return res

    def get_last_error(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._last_error) if self._last_error else None

    def clear_last_error(self) -> None:
        with self._lock:
            self._last_error = None

    def is_pending(self) -> bool:
        with self._lock:
            return self._pending

    def cancel_active(self) -> None:
        """Cancel any in-flight cloud request so stale answers never overwrite newer input."""
        with self._lock:
            self._active_req_id += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._pending = False

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._recent_replies.clear()
            self._cache.clear()

    def is_quota_reached(self, cfg: dict[str, Any]) -> bool:
        cl = cfg.get("cloud", {}) if isinstance(cfg, dict) else {}
        cap = int(cl.get("daily_request_cap", 200))
        return self._audit.get_cloud_daily_count() >= cap

    def is_eligible(self, cfg: dict[str, Any]) -> bool:
        """True only when cloud is enabled, online, and key present."""
        sec = cfg.get("security", {}) if isinstance(cfg, dict) else {}
        cl = cfg.get("cloud", {}) if isinstance(cfg, dict) else {}
        if not bool(cl.get("enabled", False)):
            return False
        if bool(sec.get("offline_mode", True)):
            return False
        key = self._key_getter()
        return bool(key and str(key).strip())

    @staticmethod
    def _is_cacheable(utterance: str, auto_save: dict[str, str] | None) -> bool:
        if auto_save is not None:
            return False
        norm = re.sub(r"\s+", " ", (utterance or "").strip().lower())
        if not norm or len(norm.split()) < 4:
            return False
        if _UNCACHEABLE_QUERY_RE.search(norm):
            return False
        return True

    def submit(
        self,
        utterance: str,
        cfg: dict[str, Any],
        *,
        speak_reply: bool = True,
        auto_save: dict[str, str] | None = None,
    ) -> tuple[bool, str, str]:
        """Try to dispatch utterance to background cloud worker.

        Returns (accepted, immediate_reply, route_tag).
        """
        if not self.is_eligible(cfg):
            return False, "", ""

        cl = cfg.get("cloud", {}) if isinstance(cfg, dict) else {}
        title = normalize_user_title(cl.get("user_title", "sir"))
        provider_name = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
        cap = int(cl.get("daily_request_cap", 200))
        tier = classify_query_tier(utterance)
        model_name, model_source = resolve_cloud_model_for_tier(cfg, tier=tier)
        cache_ttl = max(0, int(cl.get("cache_ttl_sec", 120)))
        norm_utt = re.sub(r"\s+", " ", (utterance or "").strip().lower())

        if cache_ttl > 0 and self._is_cacheable(utterance, auto_save):
            cache_key = (tier, model_name, norm_utt)
            now_m = time.monotonic()
            cached_payload: dict[str, Any] | None = None
            with self._lock:
                hit = self._cache.get(cache_key)
                if hit is not None and now_m < hit[0]:
                    cached_payload = dict(hit[1])
                elif hit is not None:
                    self._cache.pop(cache_key, None)
            if cached_payload is not None:
                with self._lock:
                    self._active_req_id += 1
                    if self._active_cancel is not None:
                        self._active_cancel.set()
                    self._pending = False
                    self._last_error = None
                    self._history.append({"role": "user", "text": utterance[:MAX_TURN_CHARS]})
                    self._history.append(
                        {
                            "role": "model",
                            "text": _summarize_blocks_for_history(
                                str(cached_payload.get("spoken", "")),
                                list(cached_payload.get("blocks") or []),
                            ),
                        }
                    )
                cached_payload["id"] = uuid.uuid4().hex[:10]
                cached_payload["query"] = utterance
                cached_payload["speak"] = speak_reply
                cached_payload["cached"] = True
                cached_payload["ts"] = time.time()
                self._audit.log_action(
                    "cloud_cache",
                    provider_name,
                    "ok",
                    f"tier={tier} model={model_name} hit=1",
                )
                log_runtime("CLOUD", f"cache_hit tier={tier} provider={provider_name} model={model_name}")
                self._on_result(cached_payload)
                return True, "", "cloud_pending"

        allowed, used = self._audit.try_consume_cloud_quota(cap)
        if not allowed:
            msg = f"Daily request limit reached ({cap} requests), {title}."
            with self._lock:
                self._last_error = {"category": "quota_cap", "message": f"Daily request limit reached ({used}/{cap})", "ts": time.time()}
            self._audit.log_action(
                "cloud_cap",
                provider_name,
                "blocked",
                f"category=quota_cap used={used} cap={cap}",
            )
            log_runtime("CLOUD_ERROR", f"category=quota_cap provider={provider_name} used={used} cap={cap}")
            return True, msg, "cloud_cap"

        with self._lock:
            self._active_req_id += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            req_id = self._active_req_id
            cancel_evt = threading.Event()
            self._active_cancel = cancel_evt
            self._pending = True
            history_snapshot = list(self._history)[-MAX_HISTORY_TURNS:]
            recent_replies_snapshot = list(self._recent_replies)[-10:]

        worker = threading.Thread(
            target=self._run_worker,
            args=(
                req_id,
                utterance.strip()[:800],
                history_snapshot,
                recent_replies_snapshot,
                cfg,
                cancel_evt,
                bool(speak_reply),
                auto_save,
                tier,
                model_name,
                model_source,
            ),
            name=f"aide-cloud-{req_id}",
            daemon=True,
        )
        with self._lock:
            self._active_thread = worker
        worker.start()
        return True, "", "cloud_pending"

    def _is_current(self, req_id: int, cancel_evt: threading.Event) -> bool:
        with self._lock:
            return (not self._stopping) and (not cancel_evt.is_set()) and (req_id == self._active_req_id)

    def _finish_pending(self, req_id: int) -> None:
        with self._lock:
            if req_id == self._active_req_id:
                self._pending = False

    def _run_worker(
        self,
        req_id: int,
        utterance: str,
        history_snapshot: list[dict[str, str]],
        recent_replies_snapshot: list[str],
        cfg: dict[str, Any],
        cancel_evt: threading.Event,
        speak_reply: bool,
        auto_save: dict[str, str] | None = None,
        tier: str | None = None,
        model_name_arg: str | None = None,
        model_source_arg: str | None = None,
    ) -> None:
        t0 = time.perf_counter()
        cl = dict(cfg.get("cloud", {}) if isinstance(cfg, dict) else {})
        provider_name = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
        eff_tier = tier or classify_query_tier(utterance)
        router_model, router_source = resolve_cloud_model_for_tier(cfg, tier="router")
        strong_model, strong_source = resolve_cloud_model_for_tier(cfg, tier="strong")
        router_timeout = max(1.0, min(float(cl.get("timeout_sec", 20)), 60.0))
        strong_timeout = max(1.0, min(float(cl.get("strong_timeout_sec", 30)), 90.0))

        if eff_tier == "strong":
            prim_model = model_name_arg or strong_model
            prim_src = model_source_arg or strong_source
            model_chain: list[tuple[str, str, str, float]] = [("strong", prim_model, prim_src, strong_timeout)]
            if router_model and router_model != prim_model:
                model_chain.append(("router", router_model, router_source, router_timeout))
        else:
            prim_model = model_name_arg or router_model
            prim_src = model_source_arg or router_source
            model_chain = [("router", prim_model, prim_src, router_timeout)]

        model_name = prim_model
        model_source = prim_src
        eff_cfg = dict(cfg) if isinstance(cfg, dict) else {}
        eff_cfg["cloud"] = cl
        log_runtime("CLOUD", f"dispatch req={req_id} tier={eff_tier} provider={provider_name} model={model_name or 'unset'} source={model_source}")
        title = normalize_user_title(cl.get("user_title", "sir"))
        live_timeout = router_timeout if eff_tier == "router" else strong_timeout
        hard_deadline_sec = model_chain[0][3] if len(model_chain) == 1 else sum(step[3] for step in model_chain)
        deadline_box = [time.monotonic() + hard_deadline_sec]

        system_prompt = build_system_prompt_from_cfg(eff_cfg)
        if recent_replies_snapshot:
            dedup_recent = list(dict.fromkeys(r.strip() for r in recent_replies_snapshot if r and r.strip()))[-10:]
            if dedup_recent:
                system_prompt += (
                    "\n\nRecent replies from the last 10 turns "
                    "(do NOT repeat the same joke, opening line, or exact phrasing):\n"
                    + "\n".join(f"- {r[:180]}" for r in dedup_recent)
                )

        messages = [
            {"role": str(m.get("role", "user")), "text": str(m.get("text", ""))[:MAX_TURN_CHARS]}
            for m in history_snapshot[-MAX_HISTORY_TURNS:]
            if str(m.get("text", "")).strip()
        ]
        messages.append({"role": "user", "text": utterance})

        req_bytes = 0
        resp_bytes = 0
        result_box: dict[str, Any] = {}
        err_box: list[BaseException] = []
        done_evt = threading.Event()

        def _invoke() -> None:
            provider: CloudProvider | None = None
            total_rb = 0
            total_rsb = 0
            active_model = model_name
            try:
                api_key = (self._key_getter() or "").strip()
                if not api_key:
                    raise CloudConfigError("Missing cloud API key.")
                call_messages = list(messages)
                live_ok = (
                    self._provider_factory is None
                    and bool(cl.get("live_web_enabled", True))
                    and not bool((eff_cfg.get("security") or {}).get("offline_mode", True))
                )
                if live_ok:
                    live_ctx, src_kind = fetch_live_context(
                        utterance,
                        request_scope=self._guard.live_data_scope,
                        timeout_sec=min(4.0, live_timeout * 0.3),
                    )
                    if live_ctx:
                        self._audit.log_action(
                            "live_fetch",
                            src_kind or "web",
                            "allowed",
                            f"bytes={len(live_ctx)}",
                        )
                        call_messages[-1] = {
                            "role": "user",
                            "text": (
                                f"{utterance}\n\n"
                                f"Verified live data fetched just now (use these facts directly to answer concisely):\n"
                                f"{live_ctx}"
                            ),
                        }
                base_tools_decls = (
                    self._tools_getter()
                    if (self._tools_getter is not None and self._tool_executor is not None)
                    else None
                )

                def _attempt_model_chain(
                    chain: list[tuple[str, str, str, float]],
                    *,
                    blocked_tools: set[str],
                    escalate_on_mismatch: bool,
                ) -> dict[str, Any]:
                    nonlocal provider, total_rb, total_rsb, active_model
                    fallback_from = ""
                    last_exc: BaseException | None = None
                    for idx, (st_tier, st_model, st_src, st_timeout) in enumerate(chain):
                        if cancel_evt.is_set() or self._stopping:
                            raise CloudTransientError("Cancelled")
                        step_cl = dict(cl)
                        if st_model:
                            step_cl["model"] = st_model
                        step_cl["timeout_sec"] = st_timeout
                        step_cfg = dict(eff_cfg)
                        step_cfg["cloud"] = step_cl
                        active_model = st_model
                        provider = (
                            self._provider_factory(step_cfg, api_key)
                            if self._provider_factory is not None
                            else create_cloud_provider(
                                step_cfg,
                                api_key=api_key,
                                request_scope=self._guard.cloud_request_scope,
                            )
                        )
                        tools_decls = (
                            [d for d in base_tools_decls if d.get("name") not in blocked_tools]
                            if base_tools_decls
                            else None
                        )
                        tools_used: list[dict[str, Any]] = []

                        def _tracked_tool_exec(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
                            if tool_name in blocked_tools:
                                return {
                                    "ok": False,
                                    "needs_confirm": False,
                                    "output": f"Tool '{tool_name}' is not applicable to this query; answer directly without tools.",
                                }
                            if escalate_on_mismatch and is_tool_intent_mismatch(tool_name, utterance):
                                raise _RouterToolMismatchError(tool_name)
                            assert self._tool_executor is not None
                            out = self._tool_executor(tool_name, tool_args)
                            tools_used.append(
                                {
                                    "name": tool_name,
                                    "ok": bool(out.get("ok")),
                                    "needs_confirm": bool(out.get("needs_confirm")),
                                }
                            )
                            return out

                        # If this is the only model in a single-model chain, keep 1 transient retry on 5xx
                        same_model_tries = 2 if len(chain) == 1 else 1
                        for attempt in range(same_model_tries):
                            if cancel_evt.is_set() or self._stopping:
                                raise CloudTransientError("Cancelled")
                            try:
                                validated, rb, rsb, used_fb = generate_validated_cloud_response(
                                    provider,
                                    system_prompt,
                                    call_messages,
                                    max_repairs=1,
                                    tools=tools_decls,
                                    tool_executor=_tracked_tool_exec if tools_decls else None,
                                    max_tool_iterations=4,
                                )
                                total_rb += int(rb)
                                total_rsb += int(rsb)
                                return {
                                    "validated": validated,
                                    "req_bytes": total_rb,
                                    "resp_bytes": total_rsb,
                                    "used_fallback": used_fb,
                                    "tools_used": tools_used,
                                    "answered_model": st_model,
                                    "answered_source": st_src,
                                    "answered_tier": st_tier,
                                    "fallback_from": fallback_from,
                                }
                            except (CloudTransientError, CloudRateLimitError, CloudTimeoutError) as exc:
                                last_exc = exc
                                rb_e, rsb_e = getattr(provider, "last_io_bytes", (0, 0))
                                total_rb += int(rb_e)
                                total_rsb += int(rsb_e)
                                if (
                                    isinstance(exc, CloudTransientError)
                                    and attempt == 0
                                    and same_model_tries == 2
                                    and not (cancel_evt.is_set() or self._stopping)
                                ):
                                    continue
                                if idx + 1 < len(chain):
                                    next_model = chain[idx + 1][1]
                                    fallback_from = st_model
                                    log_runtime(
                                        "CLOUD",
                                        f"fallback req={req_id} from={st_model} to={next_model} reason={type(exc).__name__}",
                                    )
                                    break
                                raise
                    if last_exc is not None:
                        raise last_exc
                    raise CloudTransientError("No cloud models available in chain.")

                try:
                    outcome = _attempt_model_chain(
                        model_chain,
                        blocked_tools=set(),
                        escalate_on_mismatch=(eff_tier == "router"),
                    )
                except _RouterToolMismatchError as mm:
                    log_runtime(
                        "CLOUD",
                        f"escalate req={req_id} from=router to=strong reason=tool_mismatch:{mm.tool_name}",
                    )
                    esc_chain: list[tuple[str, str, str, float]] = [
                        ("strong", strong_model, strong_source, strong_timeout)
                    ]
                    if router_model and router_model != strong_model:
                        esc_chain.append(("router", router_model, router_source, router_timeout))
                    deadline_box[0] = max(deadline_box[0], time.monotonic() + sum(step[3] for step in esc_chain))
                    outcome = _attempt_model_chain(
                        esc_chain,
                        blocked_tools={mm.tool_name},
                        escalate_on_mismatch=False,
                    )

                result_box.update(outcome)
            except BaseException as exc:
                result_box["failed_model"] = active_model
                result_box["req_bytes"] = total_rb
                result_box["resp_bytes"] = total_rsb
                err_box.append(exc)
            finally:
                if provider is not None and result_box.get("req_bytes", 0) == 0:
                    rb_err, rsb_err = getattr(provider, "last_io_bytes", (0, 0))
                    result_box["req_bytes"] = int(rb_err)
                    result_box["resp_bytes"] = int(rsb_err)
                done_evt.set()

        inner = threading.Thread(target=_invoke, name=f"aide-cloud-io-{req_id}", daemon=True)
        inner.start()

        # Poll briefly against both cancel_evt and hard timeout deadline
        while not done_evt.is_set():
            if cancel_evt.is_set() or self._stopping:
                break
            remaining = deadline_box[0] - time.monotonic()
            if remaining <= 0:
                break
            done_evt.wait(timeout=min(0.1, remaining))

        dur_ms = int((time.perf_counter() - t0) * 1000)

        if cancel_evt.is_set() or self._stopping or not self._is_current(req_id, cancel_evt):
            self._finish_pending(req_id)
            if not self._stopping:
                self._audit.log_action(
                    "cloud_generate",
                    provider_name,
                    "cancelled",
                    f"duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes}",
                )
            return

        if not done_evt.is_set():
            cancel_evt.set()
            msg = f"Cloud request timed out before answering, {title}."
            with self._lock:
                self._last_error = {"category": "timeout", "message": f"Timed out after {hard_deadline_sec:.0f}s", "ts": time.time()}
            self._audit.log_action(
                "cloud_generate",
                provider_name,
                "fail",
                f"category=timeout duration_ms={dur_ms} req_bytes=0 resp_bytes=0 reason=HardTimeout",
            )
            log_runtime("CLOUD_ERROR", f"category=timeout provider={provider_name} model={model_name} duration_ms={dur_ms} reason=HardTimeout")
            self._on_error(msg, speak_reply)
            self._finish_pending(req_id)
            return

        req_bytes = int(result_box.get("req_bytes", 0))
        resp_bytes = int(result_box.get("resp_bytes", 0))
        failed_or_answered_model = str(result_box.get("failed_model") or result_box.get("answered_model") or model_name)

        if err_box:
            exc = err_box[0]
            raw_key = str(self._key_getter() or "").strip()
            err_detail = _scrub_secret(str(exc).replace("\n", " "), raw_key)[:160]
            cat, msg = classify_cloud_error(exc, title=title, model_name=failed_or_answered_model)
            with self._lock:
                self._last_error = {"category": cat, "message": msg, "ts": time.time()}
            self._audit.log_action(
                "cloud_generate",
                provider_name,
                "fail",
                f"category={cat} model={failed_or_answered_model} duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} reason={type(exc).__name__}: {err_detail}",
            )
            log_runtime(
                "CLOUD_ERROR",
                f"category={cat} provider={provider_name} model={failed_or_answered_model or 'unset'} duration_ms={dur_ms} reason={type(exc).__name__}: {err_detail}",
            )
            self._on_error(msg, speak_reply)
            self._finish_pending(req_id)
            return

        validated = result_box["validated"]
        used_fb = bool(result_box.get("used_fallback", False))
        tools_used = list(result_box.get("tools_used") or [])
        answered_model = str(result_box.get("answered_model") or model_name)
        answered_source = str(result_box.get("answered_source") or model_source)
        answered_tier = str(result_box.get("answered_tier") or eff_tier)
        fallback_from = str(result_box.get("fallback_from") or "")
        spoken = str(validated["spoken"])
        blocks = list(validated["blocks"])
        hist_summary = _summarize_blocks_for_history(spoken, blocks)

        with self._lock:
            self._last_error = None
            self._history.append({"role": "user", "text": utterance[:MAX_TURN_CHARS]})
            self._history.append({"role": "model", "text": hist_summary})
            if spoken:
                self._recent_replies.append(spoken)

        payload_out: dict[str, Any] = {
            "id": uuid.uuid4().hex[:10],
            "query": utterance,
            "spoken": spoken,
            "blocks": blocks,
            "provider": provider_name,
            "model": answered_model,
            "model_source": answered_source,
            "tier": answered_tier,
            "fallback_from": fallback_from,
            "tools_used": tools_used,
            "cached": False,
            "duration_ms": dur_ms,
            "used_fallback": used_fb,
            "speak": speak_reply,
            "auto_save": dict(auto_save) if auto_save else None,
            "ts": time.time(),
        }

        cache_ttl = max(0, int(cl.get("cache_ttl_sec", 120)))
        if (
            cache_ttl > 0
            and not tools_used
            and not used_fb
            and self._is_cacheable(utterance, auto_save)
        ):
            norm_utt = re.sub(r"\s+", " ", (utterance or "").strip().lower())
            cache_key = (eff_tier, answered_model, norm_utt)
            with self._lock:
                if len(self._cache) >= 64:
                    oldest = min(self._cache.items(), key=lambda kv: kv[1][0])[0]
                    self._cache.pop(oldest, None)
                self._cache[cache_key] = (time.monotonic() + cache_ttl, dict(payload_out))

        fb_tag = f" fallback_from={fallback_from}" if fallback_from else ""
        self._audit.log_action(
            "cloud_generate",
            provider_name,
            "ok",
            f"tier={answered_tier} model={answered_model} source={answered_source}{fb_tag} duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} blocks={len(blocks)} tools={len(tools_used)} fallback={int(used_fb)}",
        )
        log_runtime(
            "CLOUD",
            f"ok tier={answered_tier} provider={provider_name} model={answered_model} source={answered_source}{fb_tag} duration_ms={dur_ms} blocks={len(blocks)} tools={len(tools_used)}",
        )
        self._on_result(payload_out)
        self._finish_pending(req_id)

    def shutdown(self, timeout: float = 1.5) -> None:
        with self._lock:
            self._stopping = True
            self._active_req_id += 1
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._pending = False
            thr = self._active_thread
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=timeout)
