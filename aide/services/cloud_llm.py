"""Stdlib-only Cloud LLM provider interface, Gemini REST client, and Groq stub."""

from __future__ import annotations

import abc
import contextlib
import json
import re
import socket
import threading
import urllib.error
import urllib.request
from typing import Any, Callable, Iterator

GEMINI_HOST = "generativelanguage.googleapis.com"
GROQ_HOST = "api.groq.com"
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,95}$")

_PROVIDER_HOSTS: dict[str, str] = {
    "gemini": GEMINI_HOST,
    "groq": GROQ_HOST,
}


def provider_host(provider: str) -> str:
    """Return the canonical HTTPS host for a configured cloud provider name."""
    return _PROVIDER_HOSTS.get((provider or "").strip().lower(), "")


class CloudLLMError(RuntimeError):
    """Base error for Cloud LLM operations without leaking credentials."""


class CloudConfigError(CloudLLMError):
    """Raised when cloud configuration or credentials are missing or invalid."""


class CloudModelError(CloudConfigError):
    """Raised when the configured cloud model name is invalid, deprecated, or unknown."""


class CloudTimeoutError(CloudLLMError):
    """Raised when the cloud request exceeds timeout_sec."""


class CloudAuthError(CloudLLMError):
    """Raised when the provider rejects the API key or permissions (HTTP 401/403)."""


class CloudRateLimitError(CloudLLMError):
    """Raised on HTTP 429 rate-limit / quota exhaustion."""


class CloudTransientError(CloudLLMError):
    """Raised on transient 5xx, network hiccup, or empty candidate text (safe to retry once)."""


class CloudInvalidJsonError(CloudLLMError):
    """Raised when a provider returns text that is not a valid JSON object."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str = "",
        request_bytes: int = 0,
        response_bytes: int = 0,
    ) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.request_bytes = request_bytes
        self.response_bytes = response_bytes


def _scrub_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "***")


def _strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _plain_text_to_payload(raw_text: str) -> dict[str, Any]:
    """Convert non-JSON model prose into a structured spoken+blocks dict."""
    cleaned = re.sub(r"\s+", " ", (raw_text or "")).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    spoken = " ".join(sentences[:2])[:450] if sentences else cleaned[:450]
    blocks: list[dict[str, Any]] = []
    if len(raw_text.strip()) > 240:
        blocks.append(
            {
                "type": "text",
                "title": "Response",
                "markdown_lite": raw_text.strip()[:3900],
            }
        )
    return {"spoken": spoken or "Done.", "blocks": blocks}


class CloudProvider(abc.ABC):
    """Abstract interface for cloud LLM backends."""

    name: str = ""
    host: str = ""

    @abc.abstractmethod
    def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a structured JSON response dict from system prompt + short text messages."""

    def generate_with_tools(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        max_iterations: int = 4,
    ) -> dict[str, Any]:
        """Default tool-aware generation fallback for simple providers."""
        return self.generate(system, messages, schema)


def _messages_to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    contents: list[dict[str, Any]] = []
    for m in messages:
        role_raw = str(m.get("role", "user")).strip().lower()
        role = "model" if role_raw in ("assistant", "model") else "user"
        if isinstance(m.get("parts"), list) and m["parts"]:
            contents.append({"role": role, "parts": m["parts"]})
            continue
        txt = str(m.get("text") if "text" in m else m.get("content", "")).strip()
        if txt:
            contents.append({"role": role, "parts": [{"text": txt}]})
    if not contents:
        raise CloudConfigError("Cloud request requires at least one non-empty user message.")
    return contents


def _build_gemini_request(
    *,
    model: str,
    api_key: str,
    system: str,
    messages: list[dict[str, Any]],
    schema: dict[str, Any] | None,
    max_output_tokens: int,
    contents_override: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[urllib.request.Request, int]:
    """Build the Gemini v1beta generateContent REST request (isolated for easy doc verification).

    Verified against official ai.google.dev REST docs:
      POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
      Header: x-goog-api-key: <api_key>
      Body: systemInstruction + contents[{role: user|model, parts:[...]}]
            + optional tools:[{functionDeclarations:[...]}]
            + generationConfig{...}
    """
    clean_model = (model or "").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model[len("models/") :]
    if not _MODEL_NAME_RE.match(clean_model):
        raise CloudModelError(
            f"Invalid or empty Gemini model name {model!r}. Set [cloud].model from Google AI Studio (e.g. gemini-3.5-flash-lite)."
        )
    if not api_key or not api_key.strip():
        raise CloudConfigError("Gemini API key is not configured.")

    contents = contents_override if contents_override is not None else _messages_to_gemini_contents(messages)
    if not contents:
        raise CloudConfigError("Cloud request requires at least one non-empty user message.")

    gen_cfg: dict[str, Any] = {
        "maxOutputTokens": max(64, min(int(max_output_tokens), 8192)),
        "temperature": 0.65,
    }
    if not tools:
        gen_cfg["responseMimeType"] = "application/json"
        if schema is not None:
            gen_cfg["responseJsonSchema"] = schema

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system or ""}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if tools:
        payload["tools"] = [{"functionDeclarations": list(tools)}]
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    url = f"https://{GEMINI_HOST}/v1beta/models/{clean_model}:generateContent"
    req = urllib.request.Request(
        url,
        data=body_bytes,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "x-goog-api-key": api_key.strip(),
        },
    )
    return req, len(body_bytes)


class GeminiProvider(CloudProvider):
    """Google Gemini API (v1beta REST, stdlib urllib only) with JSON output and function calling."""

    name = "gemini"
    host = GEMINI_HOST

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        timeout_sec: float = 12.0,
        max_output_tokens: int = 700,
        request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
        urlopen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._model = (model or "").strip()
        self._api_key = (api_key or "").strip()
        self._timeout_sec = max(2.0, min(float(timeout_sec), 60.0))
        self._max_output_tokens = int(max_output_tokens)
        self._request_scope = request_scope
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._tl = threading.local()

    @property
    def last_io_bytes(self) -> tuple[int, int]:
        """Return (request_bytes, response_bytes) for the most recent call on this thread."""
        return getattr(self._tl, "last_io_bytes", (0, 0))

    @contextlib.contextmanager
    def _in_flight(self) -> Iterator[None]:
        if self._request_scope is not None:
            with self._request_scope(self.host):
                yield
        else:
            yield

    def _post_gemini(self, req: urllib.request.Request, req_bytes: int) -> tuple[dict[str, Any], int, int]:
        raw_resp_bytes = b""
        try:
            with self._in_flight():
                with self._urlopen(req, timeout=self._timeout_sec) as resp:
                    raw_resp_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            status = getattr(exc, "code", 0)
            if status in (401, 403):
                raise CloudAuthError(f"Gemini API rejected credentials (HTTP {status}).") from None
            if status == 429:
                raise CloudRateLimitError("Gemini free-tier rate limit reached (HTTP 429).") from None
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:200]
            except Exception:
                err_body = ""
            err_hint = _scrub_secret(err_body.replace("\n", " "), self._api_key)
            if status == 404 or (
                status == 400
                and any(tok in err_hint.lower() for tok in ("model", "not found", "unsupported", "deprecated"))
            ):
                raise CloudModelError(f"Invalid or unavailable Gemini model '{self._model}' (HTTP {status}): {err_hint}".strip()) from None
            if status in (500, 502, 503, 504):
                raise CloudTransientError(f"Gemini temporary error (HTTP {status}): {err_hint}".strip()) from None
            raise CloudLLMError(f"Gemini API error (HTTP {status}): {err_hint}".strip()) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise CloudTimeoutError(f"Cloud request timed out after {self._timeout_sec:.0f}s.") from None
            msg = _scrub_secret(str(reason), self._api_key)
            raise CloudTransientError(f"Gemini request failed: {msg}") from None
        except (TimeoutError, socket.timeout):
            raise CloudTimeoutError(f"Cloud request timed out after {self._timeout_sec:.0f}s.") from None

        resp_bytes = len(raw_resp_bytes)
        try:
            envelope = json.loads(raw_resp_bytes.decode("utf-8"))
        except Exception:
            raise CloudInvalidJsonError(
                "Gemini HTTP body was not valid JSON.",
                raw_text="",
                request_bytes=req_bytes,
                response_bytes=resp_bytes,
            ) from None
        return envelope, req_bytes, resp_bytes

    def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req, req_bytes = _build_gemini_request(
            model=self._model,
            api_key=self._api_key,
            system=system,
            messages=messages,
            schema=schema,
            max_output_tokens=self._max_output_tokens,
        )
        self._tl.last_io_bytes = (req_bytes, 0)
        envelope, req_bytes, resp_bytes = self._post_gemini(req, req_bytes)
        self._tl.last_io_bytes = (req_bytes, resp_bytes)

        candidates = envelope.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            block_reason = ((envelope.get("promptFeedback") or {}).get("blockReason")) or "none"
            raise CloudTransientError(f"Gemini returned no candidates (blockReason={block_reason}).")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        raw_text = "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and not p.get("thought")
        ).strip()
        if not raw_text:
            fin_reason = candidates[0].get("finishReason") or "unknown"
            raise CloudTransientError(f"Gemini candidate contained empty text (finishReason={fin_reason}).")

        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = json.loads(cleaned)
        except Exception:
            raise CloudInvalidJsonError(
                "Model output was not valid JSON.",
                raw_text=raw_text,
                request_bytes=req_bytes,
                response_bytes=resp_bytes,
            ) from None
        if not isinstance(parsed, dict):
            raise CloudInvalidJsonError(
                "Model JSON root must be an object.",
                raw_text=raw_text,
                request_bytes=req_bytes,
                response_bytes=resp_bytes,
            )
        return parsed

    def generate_with_tools(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        schema: dict[str, Any] | None = None,
        max_iterations: int = 4,
    ) -> dict[str, Any]:
        """Run Gemini with functionDeclarations, looping tool calls up to max_iterations."""
        if not tools or tool_executor is None:
            return self.generate(system, messages, schema)

        contents = _messages_to_gemini_contents(messages)
        total_req_bytes = 0
        total_resp_bytes = 0
        last_tool_output = ""
        limit = max(1, min(int(max_iterations), 4))

        for _ in range(limit):
            req, req_b = _build_gemini_request(
                model=self._model,
                api_key=self._api_key,
                system=system,
                messages=messages,
                schema=None,
                max_output_tokens=self._max_output_tokens,
                contents_override=contents,
                tools=tools,
            )
            total_req_bytes += req_b
            self._tl.last_io_bytes = (total_req_bytes, total_resp_bytes)
            envelope, _, resp_b = self._post_gemini(req, req_b)
            total_resp_bytes += resp_b
            self._tl.last_io_bytes = (total_req_bytes, total_resp_bytes)

            candidates = envelope.get("candidates") or []
            if not candidates or not isinstance(candidates[0], dict):
                block_reason = ((envelope.get("promptFeedback") or {}).get("blockReason")) or "none"
                raise CloudTransientError(f"Gemini returned no candidates (blockReason={block_reason}).")
            parts = ((candidates[0].get("content") or {}).get("parts")) or []

            fn_calls = [
                p["functionCall"]
                for p in parts
                if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)
            ]
            if fn_calls:
                contents.append({"role": "model", "parts": parts})
                response_parts: list[dict[str, Any]] = []
                for fc in fn_calls:
                    fn_name = str(fc.get("name", "")).strip()
                    raw_args = fc.get("args")
                    fn_args = raw_args if isinstance(raw_args, dict) else {}
                    res = tool_executor(fn_name, fn_args)
                    res_dict = res if isinstance(res, dict) else {"ok": True, "output": str(res)}
                    last_tool_output = str(res_dict.get("output", "")).strip() or last_tool_output
                    response_parts.append(
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": res_dict,
                            }
                        }
                    )
                contents.append({"role": "user", "parts": response_parts})
                continue

            raw_text = "".join(
                str(p.get("text", ""))
                for p in parts
                if isinstance(p, dict) and not p.get("thought")
            ).strip()
            if not raw_text:
                fin_reason = candidates[0].get("finishReason") or "unknown"
                raise CloudTransientError(f"Gemini candidate contained empty text (finishReason={fin_reason}).")

            cleaned = _strip_json_fences(raw_text)
            if cleaned.startswith("{"):
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
            return _plain_text_to_payload(raw_text)

        if last_tool_output:
            return _plain_text_to_payload(last_tool_output)
        return {"spoken": "Done.", "blocks": []}


class GroqProvider(CloudProvider):
    """Stub for future Groq OpenAI-compatible provider (disabled in Cloud Brain v1)."""

    name = "groq"
    host = GROQ_HOST

    def __init__(self, **_: Any) -> None:
        pass

    def generate(
        self,
        system: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise CloudConfigError("Groq provider is a stub and is disabled in Cloud Brain v1.")


def create_cloud_provider(
    cfg: dict[str, Any],
    *,
    api_key: str,
    request_scope: Callable[[str], contextlib.AbstractContextManager[Any]] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> CloudProvider:
    """Instantiate the configured CloudProvider from config dict and secret key."""
    c = cfg.get("cloud", {}) if isinstance(cfg, dict) else {}
    prov = str(c.get("provider", "gemini")).strip().lower()
    if prov == "gemini":
        return GeminiProvider(
            model=str(c.get("model", "")),
            api_key=api_key,
            timeout_sec=float(c.get("timeout_sec", 12)),
            max_output_tokens=int(c.get("max_output_tokens", 700)),
            request_scope=request_scope,
            urlopen_fn=urlopen_fn,
        )
    if prov == "groq":
        return GroqProvider()
    raise CloudConfigError(f"Unsupported cloud provider: {prov!r}")
