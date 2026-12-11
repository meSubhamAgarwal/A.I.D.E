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
    r"research|analyze|analyse|explain|recommend|pros\s+and\s+cons|strategy|"
    r"study\s+plan|guide|architecture|design|summarize|draft\s+a|write\s+a)\b",
    re.IGNORECASE,
)
_UNCACHEABLE_QUERY_RE = re.compile(
    r"\b(?:weather|temperature|forecast|price|stock|score|news|trending|live|"
    r"today|now|time|date|timer|alarm|calendar|music|song|file|files|folder|"
    r"open|close|rename|save|delete|send|run)\b",
    re.IGNORECASE,
)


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
        # Short-TTL response cache: (tier, normalized_utterance) -> (expires_monotonic, cached_result)
        self._cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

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
            probe_cl["max_output_tokens"] = 64
            probe_cl["timeout_sec"] = min(float(cl.get("timeout_sec", 20)), 10.0)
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
        if not norm or _UNCACHEABLE_QUERY_RE.search(norm):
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

        worker = threading.Thread(
            target=self._run_worker,
            args=(req_id, utterance.strip()[:800], history_snapshot, cfg, cancel_evt, bool(speak_reply), auto_save, tier, model_name, model_source),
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
        if model_name_arg is not None:
            model_name, model_source = model_name_arg, (model_source_arg or "config.toml")
        else:
            model_name, model_source = resolve_cloud_model_for_tier(cfg, tier=eff_tier)
        if model_name:
            cl["model"] = model_name
        eff_cfg = dict(cfg) if isinstance(cfg, dict) else {}
        eff_cfg["cloud"] = cl
        log_runtime("CLOUD", f"dispatch req={req_id} tier={eff_tier} provider={provider_name} model={model_name or 'unset'} source={model_source}")
        title = normalize_user_title(cl.get("user_title", "sir"))
        timeout_sec = max(1.0, min(float(cl.get("timeout_sec", 20)), 60.0))

        system_prompt = build_system_prompt_from_cfg(eff_cfg)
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
                        timeout_sec=min(4.0, timeout_sec * 0.3),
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
                provider = (
                    self._provider_factory(eff_cfg, api_key)
                    if self._provider_factory is not None
                    else create_cloud_provider(
                        eff_cfg,
                        api_key=api_key,
                        request_scope=self._guard.cloud_request_scope,
                    )
                )
                tools_decls = (
                    self._tools_getter()
                    if (self._tools_getter is not None and self._tool_executor is not None)
                    else None
                )
                tools_used: list[dict[str, Any]] = []

                def _tracked_tool_exec(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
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

                # Retry once cleanly on transient 5xx / empty candidate glitches
                last_transient: BaseException | None = None
                for attempt in range(2):
                    if cancel_evt.is_set() or self._stopping:
                        return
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
                        result_box["validated"] = validated
                        result_box["req_bytes"] = rb
                        result_box["resp_bytes"] = rsb
                        result_box["used_fallback"] = used_fb
                        result_box["tools_used"] = tools_used
                        last_transient = None
                        break
                    except CloudTransientError as tex:
                        last_transient = tex
                        if attempt == 0 and not (cancel_evt.is_set() or self._stopping):
                            continue
                        raise
                if last_transient is not None:
                    raise last_transient
            except BaseException as exc:
                err_box.append(exc)
            finally:
                if provider is not None and "req_bytes" not in result_box:
                    rb_err, rsb_err = getattr(provider, "last_io_bytes", (0, 0))
                    result_box["req_bytes"] = int(rb_err)
                    result_box["resp_bytes"] = int(rsb_err)
                done_evt.set()

        inner = threading.Thread(target=_invoke, name=f"aide-cloud-io-{req_id}", daemon=True)
        inner.start()

        # Poll briefly against both cancel_evt and hard timeout deadline
        deadline = time.monotonic() + timeout_sec
        while not done_evt.is_set():
            if cancel_evt.is_set() or self._stopping:
                break
            remaining = deadline - time.monotonic()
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
                self._last_error = {"category": "timeout", "message": f"Timed out after {timeout_sec:.0f}s", "ts": time.time()}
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

        if err_box:
            exc = err_box[0]
            raw_key = str(self._key_getter() or "").strip()
            err_detail = _scrub_secret(str(exc).replace("\n", " "), raw_key)[:160]
            cat, msg = classify_cloud_error(exc, title=title, model_name=model_name)
            with self._lock:
                self._last_error = {"category": cat, "message": msg, "ts": time.time()}
            self._audit.log_action(
                "cloud_generate",
                provider_name,
                "fail",
                f"category={cat} duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} reason={type(exc).__name__}: {err_detail}",
            )
            log_runtime(
                "CLOUD_ERROR",
                f"category={cat} provider={provider_name} model={model_name or 'unset'} duration_ms={dur_ms} reason={type(exc).__name__}: {err_detail}",
            )
            self._on_error(msg, speak_reply)
            self._finish_pending(req_id)
            return

        validated = result_box["validated"]
        used_fb = bool(result_box.get("used_fallback", False))
        tools_used = list(result_box.get("tools_used") or [])
        spoken = str(validated["spoken"])
        blocks = list(validated["blocks"])
        hist_summary = _summarize_blocks_for_history(spoken, blocks)

        with self._lock:
            self._last_error = None
            self._history.append({"role": "user", "text": utterance[:MAX_TURN_CHARS]})
            self._history.append({"role": "model", "text": hist_summary})

        payload_out: dict[str, Any] = {
            "id": uuid.uuid4().hex[:10],
            "query": utterance,
            "spoken": spoken,
            "blocks": blocks,
            "provider": provider_name,
            "model": model_name,
            "model_source": model_source,
            "tier": eff_tier,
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
            cache_key = (eff_tier, model_name, norm_utt)
            with self._lock:
                if len(self._cache) >= 64:
                    oldest = min(self._cache.items(), key=lambda kv: kv[1][0])[0]
                    self._cache.pop(oldest, None)
                self._cache[cache_key] = (time.monotonic() + cache_ttl, dict(payload_out))

        self._audit.log_action(
            "cloud_generate",
            provider_name,
            "ok",
            f"tier={eff_tier} model={model_name} source={model_source} duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} blocks={len(blocks)} tools={len(tools_used)} fallback={int(used_fb)}",
        )
        log_runtime(
            "CLOUD",
            f"ok tier={eff_tier} provider={provider_name} model={model_name} source={model_source} duration_ms={dur_ms} blocks={len(blocks)} tools={len(tools_used)}",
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
