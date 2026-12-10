"""Async Cloud Brain worker: offloads Tier-1 fallback LLM calls off voice/UI threads."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any, Callable

from ..security.audit import AuditLogger
from ..security.network_guard import NetworkBlockedError, NetworkGuard
from .cloud_llm import (
    CloudAuthError,
    CloudConfigError,
    CloudProvider,
    CloudRateLimitError,
    CloudTimeoutError,
    CloudTransientError,
    create_cloud_provider,
)
from .cloud_schema import generate_validated_cloud_response
from .live_data import fetch_live_context
from .persona import build_system_prompt_from_cfg, normalize_user_title

MAX_HISTORY_TURNS = 10
MAX_TURN_CHARS = 800
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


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
    ) -> None:
        self._audit = audit
        self._guard = network_guard
        self._key_getter = key_getter
        self._on_result = on_result
        self._on_error = on_error
        self._provider_factory = provider_factory

        self._lock = threading.Lock()
        self._active_req_id = 0
        self._active_cancel: threading.Event | None = None
        self._active_thread: threading.Thread | None = None
        self._pending = False
        self._stopping = False
        # Cloud-only conversation history (never contains file contents, notifications, or audit data)
        self._history: deque[dict[str, str]] = deque(maxlen=MAX_HISTORY_TURNS)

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

    def is_eligible(self, cfg: dict[str, Any]) -> bool:
        """True only when cloud is enabled, online, and key present (model defaults to gemini-2.5-flash)."""
        sec = cfg.get("security", {}) if isinstance(cfg, dict) else {}
        cl = cfg.get("cloud", {}) if isinstance(cfg, dict) else {}
        if not bool(cl.get("enabled", False)):
            return False
        if bool(sec.get("offline_mode", True)):
            return False
        key = self._key_getter()
        return bool(key and str(key).strip())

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

        allowed, used = self._audit.try_consume_cloud_quota(cap)
        if not allowed:
            self._audit.log_action(
                "cloud_cap",
                provider_name,
                "blocked",
                f"used={used} cap={cap}",
            )
            return True, f"We've hit today's cloud limit of {cap} requests, {title}.", "cloud_cap"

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
            args=(req_id, utterance.strip()[:800], history_snapshot, cfg, cancel_evt, bool(speak_reply), auto_save),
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
    ) -> None:
        t0 = time.perf_counter()
        cl = dict(cfg.get("cloud", {}) if isinstance(cfg, dict) else {})
        provider_name = str(cl.get("provider", "gemini")).strip().lower() or "gemini"
        model_name = str(cl.get("model", "") or "").strip() or (
            DEFAULT_GEMINI_MODEL if provider_name == "gemini" else ""
        )
        if not cl.get("model") and model_name:
            cl["model"] = model_name
        eff_cfg = dict(cfg) if isinstance(cfg, dict) else {}
        eff_cfg["cloud"] = cl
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
                        )
                        result_box["validated"] = validated
                        result_box["req_bytes"] = rb
                        result_box["resp_bytes"] = rsb
                        result_box["used_fallback"] = used_fb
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
            self._audit.log_action(
                "cloud_generate",
                provider_name,
                "fail",
                f"duration_ms={dur_ms} req_bytes=0 resp_bytes=0 reason=HardTimeout",
            )
            self._on_error(
                f"Apologies, {title}; the cloud link timed out before answering.",
                speak_reply,
            )
            self._finish_pending(req_id)
            return

        req_bytes = int(result_box.get("req_bytes", 0))
        resp_bytes = int(result_box.get("resp_bytes", 0))

        if err_box:
            exc = err_box[0]
            err_detail = str(exc).replace("\n", " ")[:140]
            self._audit.log_action(
                "cloud_generate",
                provider_name,
                "fail",
                f"duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} reason={type(exc).__name__}: {err_detail}",
            )
            if isinstance(exc, CloudTimeoutError):
                msg = f"Apologies, {title}; the cloud link timed out."
            elif isinstance(exc, CloudAuthError):
                msg = f"The cloud API key was rejected, {title}. Please check it in Settings."
            elif isinstance(exc, CloudRateLimitError):
                msg = f"The cloud free tier is rate-limited right now, {title}."
            elif isinstance(exc, NetworkBlockedError):
                msg = f"Offline Mode blocked that cloud call, {title}."
            else:
                msg = f"I couldn't reach the cloud service cleanly just now, {title}."
            self._on_error(msg, speak_reply)
            self._finish_pending(req_id)
            return

        validated = result_box["validated"]
        used_fb = bool(result_box.get("used_fallback", False))
        spoken = str(validated["spoken"])
        blocks = list(validated["blocks"])
        hist_summary = _summarize_blocks_for_history(spoken, blocks)

        with self._lock:
            self._history.append({"role": "user", "text": utterance[:MAX_TURN_CHARS]})
            self._history.append({"role": "model", "text": hist_summary})

        self._audit.log_action(
            "cloud_generate",
            provider_name,
            "ok",
            f"duration_ms={dur_ms} req_bytes={req_bytes} resp_bytes={resp_bytes} blocks={len(blocks)} fallback={int(used_fb)}",
        )
        self._on_result(
            {
                "id": uuid.uuid4().hex[:10],
                "query": utterance,
                "spoken": spoken,
                "blocks": blocks,
                "provider": provider_name,
                "model": model_name,
                "duration_ms": dur_ms,
                "used_fallback": used_fb,
                "speak": speak_reply,
                "auto_save": dict(auto_save) if auto_save else None,
                "ts": time.time(),
            }
        )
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
