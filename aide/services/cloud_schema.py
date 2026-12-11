"""Strict structured-output JSON schema, validator, and single-retry repair runner."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .cloud_llm import CloudInvalidJsonError, CloudProvider

MAX_BLOCKS = 4
MAX_SPOKEN_CHARS = 900
MAX_TITLE_CHARS = 120
MAX_MARKDOWN_CHARS = 12000
MAX_NOTE_CHARS = 400
MAX_CELL_CHARS = 200
MAX_TABLE_COLS = 8
MAX_TABLE_ROWS = 20
MAX_CHART_LABELS = 12
MAX_CHART_SERIES = 4
MAX_UNIT_CHARS = 32

_ROOT_KEYS = {"spoken", "blocks"}
_TEXT_KEYS = {"type", "title", "markdown_lite"}
_TABLE_KEYS = {"type", "title", "columns", "rows", "verdict", "note"}
_CHART_KEYS = {"type", "kind", "title", "labels", "series", "unit", "note"}
_SERIES_KEYS = {"name", "values"}
_CHART_KINDS = {"bar", "line", "pie"}

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCRIPT_BLOCK_RE = re.compile(r"<\s*(script|style|iframe|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_JS_URI_RE = re.compile(r"(?:javascript|vbscript|data)\s*:", re.I)

# JSON Schema sent to Gemini structured output (generationConfig.responseJsonSchema)
CLOUD_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["spoken", "blocks"],
    "properties": {
        "spoken": {"type": "string"},
        "blocks": {
            "type": "array",
            "maxItems": MAX_BLOCKS,
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "markdown_lite"],
                        "properties": {
                            "type": {"type": "string", "enum": ["text"]},
                            "title": {"type": "string"},
                            "markdown_lite": {"type": "string"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "title", "columns", "rows"],
                        "properties": {
                            "type": {"type": "string", "enum": ["table"]},
                            "title": {"type": "string"},
                            "columns": {"type": "array", "items": {"type": "string"}},
                            "rows": {
                                "type": "array",
                                "items": {
                                    "type": "array",
                                    "items": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                                },
                            },
                            "verdict": {"type": "string"},
                            "note": {"type": "string"},
                        },
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["type", "kind", "title", "labels", "series"],
                        "properties": {
                            "type": {"type": "string", "enum": ["chart"]},
                            "kind": {"type": "string", "enum": ["bar", "line", "pie"]},
                            "title": {"type": "string"},
                            "labels": {"type": "array", "items": {"type": "string"}},
                            "series": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["name", "values"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "values": {"type": "array", "items": {"type": "number"}},
                                    },
                                },
                            },
                            "unit": {"type": "string"},
                            "note": {"type": "string"},
                        },
                    },
                ]
            },
        },
    },
}


class CloudSchemaError(ValueError):
    """Raised when a Cloud LLM response violates the strict structured contract."""


def _clean_text(val: Any, *, field: str, max_len: int, allow_empty: bool = False, multiline: bool = False) -> str:
    if not isinstance(val, str):
        raise CloudSchemaError(f"Field '{field}' must be a string.")
    s = _CONTROL_RE.sub("", val)
    if not multiline:
        s = re.sub(r"\s+", " ", s).strip()
    else:
        s = "\n".join(line.rstrip() for line in s.splitlines()).strip()
    if not allow_empty and not s:
        raise CloudSchemaError(f"Field '{field}' must be non-empty.")
    if len(s) > max_len:
        raise CloudSchemaError(f"Field '{field}' exceeds max length ({len(s)} > {max_len}).")
    return s


def _sanitize_markdown_lite(raw: str) -> str:
    """Allow only plain paragraphs, `- ` / `* ` bullet lines, and `**bold**`; strip HTML/code/links."""
    text = _clean_text(raw, field="markdown_lite", max_len=MAX_MARKDOWN_CHARS, multiline=True)
    text = _SCRIPT_BLOCK_RE.sub("", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _JS_URI_RE.sub("", text)
    # Strip fenced code markers while preserving plain lines inside
    text = re.sub(r"^```[A-Za-z0-9_-]*\s*$", "", text, flags=re.M)
    # Strip markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # Normalize ATX headings (# Title) down to bold plain lines
    out_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            out_lines.append("")
            continue
        m_head = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if m_head:
            out_lines.append(f"**{m_head.group(1).strip()}**")
        elif re.match(r"^[-*•]\s+", stripped):
            out_lines.append("- " + re.sub(r"^[-*•]\s+", "", stripped))
        else:
            out_lines.append(stripped)
    cleaned = "\n".join(out_lines).strip()
    if not cleaned:
        raise CloudSchemaError("Field 'markdown_lite' had no renderable text.")
    return cleaned[:MAX_MARKDOWN_CHARS]


def _require_finite_number(val: Any, *, field: str) -> float | int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CloudSchemaError(f"Field '{field}' must be a finite number.")
    num = float(val)
    if not math.isfinite(num):
        raise CloudSchemaError(f"Field '{field}' must be finite (got {val!r}).")
    return val if isinstance(val, int) else round(num, 6)


def _check_keys(obj: dict[str, Any], allowed: set[str], required: set[str], label: str) -> None:
    keys = set(obj.keys())
    unknown = keys - allowed
    if unknown:
        raise CloudSchemaError(f"{label} contains unknown keys: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise CloudSchemaError(f"{label} missing required keys: {sorted(missing)}")


def validate_cloud_payload(data: Any) -> dict[str, Any]:
    """Strictly validate {"spoken": str, "blocks": [...]} against size, key, and type limits."""
    if not isinstance(data, dict):
        raise CloudSchemaError("Root response must be a JSON object.")
    _check_keys(data, _ROOT_KEYS, _ROOT_KEYS, "root")

    spoken = _clean_text(data["spoken"], field="spoken", max_len=MAX_SPOKEN_CHARS)
    spoken = _HTML_TAG_RE.sub("", _SCRIPT_BLOCK_RE.sub("", spoken)).strip()
    if not spoken:
        raise CloudSchemaError("Field 'spoken' cannot be empty after sanitization.")

    raw_blocks = data["blocks"]
    if not isinstance(raw_blocks, list):
        raise CloudSchemaError("Field 'blocks' must be a list.")
    if len(raw_blocks) > MAX_BLOCKS:
        raise CloudSchemaError(f"Too many blocks ({len(raw_blocks)} > {MAX_BLOCKS}).")

    clean_blocks: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_blocks):
        if not isinstance(b, dict):
            raise CloudSchemaError(f"Block {idx} must be an object.")
        btype = b.get("type")
        if btype == "text":
            _check_keys(b, _TEXT_KEYS, {"type", "markdown_lite"}, f"text block {idx}")
            blk: dict[str, Any] = {
                "type": "text",
                "markdown_lite": _sanitize_markdown_lite(b["markdown_lite"]),
            }
            if "title" in b and b["title"] is not None:
                blk["title"] = _clean_text(b["title"], field=f"blocks[{idx}].title", max_len=MAX_TITLE_CHARS)
            clean_blocks.append(blk)

        elif btype == "table":
            _check_keys(b, _TABLE_KEYS, {"type", "title", "columns", "rows"}, f"table block {idx}")
            title = _clean_text(b["title"], field=f"blocks[{idx}].title", max_len=MAX_TITLE_CHARS)
            cols_raw = b["columns"]
            rows_raw = b["rows"]
            if not isinstance(cols_raw, list) or not (1 <= len(cols_raw) <= MAX_TABLE_COLS):
                raise CloudSchemaError(f"Table block {idx} requires 1..{MAX_TABLE_COLS} columns.")
            columns = [
                _clean_text(c, field=f"blocks[{idx}].columns[{ci}]", max_len=MAX_CELL_CHARS)
                for ci, c in enumerate(cols_raw)
            ]
            if not isinstance(rows_raw, list) or len(rows_raw) > MAX_TABLE_ROWS:
                raise CloudSchemaError(f"Table block {idx} exceeds max {MAX_TABLE_ROWS} rows.")
            rows: list[list[str | int | float]] = []
            for ri, r in enumerate(rows_raw):
                if not isinstance(r, list) or len(r) != len(columns):
                    raise CloudSchemaError(f"Table block {idx} row {ri} width does not match columns.")
                clean_row: list[str | int | float] = []
                for ci, cell in enumerate(r):
                    if isinstance(cell, str):
                        clean_row.append(
                            _clean_text(
                                cell,
                                field=f"blocks[{idx}].rows[{ri}][{ci}]",
                                max_len=MAX_CELL_CHARS,
                                allow_empty=True,
                            )
                        )
                    else:
                        clean_row.append(
                            _require_finite_number(cell, field=f"blocks[{idx}].rows[{ri}][{ci}]")
                        )
                rows.append(clean_row)
            blk = {"type": "table", "title": title, "columns": columns, "rows": rows}
            if "verdict" in b and b["verdict"] is not None:
                blk["verdict"] = _clean_text(b["verdict"], field=f"blocks[{idx}].verdict", max_len=MAX_NOTE_CHARS)
            if "note" in b and b["note"] is not None:
                blk["note"] = _clean_text(b["note"], field=f"blocks[{idx}].note", max_len=MAX_NOTE_CHARS)
            clean_blocks.append(blk)

        elif btype == "chart":
            _check_keys(b, _CHART_KEYS, {"type", "kind", "title", "labels", "series"}, f"chart block {idx}")
            kind = b["kind"]
            if kind not in _CHART_KINDS:
                raise CloudSchemaError(f"Unsupported chart kind: {kind!r}")
            title = _clean_text(b["title"], field=f"blocks[{idx}].title", max_len=MAX_TITLE_CHARS)
            labels_raw = b["labels"]
            series_raw = b["series"]
            if not isinstance(labels_raw, list) or not (1 <= len(labels_raw) <= MAX_CHART_LABELS):
                raise CloudSchemaError(f"Chart block {idx} requires 1..{MAX_CHART_LABELS} labels.")
            labels = [
                _clean_text(lbl, field=f"blocks[{idx}].labels[{li}]", max_len=MAX_CELL_CHARS)
                for li, lbl in enumerate(labels_raw)
            ]
            if not isinstance(series_raw, list) or not (1 <= len(series_raw) <= MAX_CHART_SERIES):
                raise CloudSchemaError(f"Chart block {idx} requires 1..{MAX_CHART_SERIES} series.")
            series: list[dict[str, Any]] = []
            for si, sitem in enumerate(series_raw):
                if not isinstance(sitem, dict):
                    raise CloudSchemaError(f"Chart block {idx} series[{si}] must be an object.")
                _check_keys(sitem, _SERIES_KEYS, _SERIES_KEYS, f"chart[{idx}].series[{si}]")
                sname = _clean_text(sitem["name"], field=f"chart[{idx}].series[{si}].name", max_len=MAX_CELL_CHARS)
                vals_raw = sitem["values"]
                if not isinstance(vals_raw, list) or len(vals_raw) != len(labels):
                    raise CloudSchemaError(
                        f"Chart block {idx} series[{si}].values length must match labels ({len(labels)})."
                    )
                values = [
                    _require_finite_number(v, field=f"chart[{idx}].series[{si}].values[{vi}]")
                    for vi, v in enumerate(vals_raw)
                ]
                series.append({"name": sname, "values": values})
            blk = {"type": "chart", "kind": kind, "title": title, "labels": labels, "series": series}
            if "unit" in b and b["unit"] is not None:
                blk["unit"] = _clean_text(b["unit"], field=f"blocks[{idx}].unit", max_len=MAX_UNIT_CHARS, allow_empty=True)
            if "note" in b and b["note"] is not None:
                blk["note"] = _clean_text(b["note"], field=f"blocks[{idx}].note", max_len=MAX_NOTE_CHARS)
            clean_blocks.append(blk)
        else:
            raise CloudSchemaError(f"Unsupported block type: {btype!r}")

    return {"spoken": spoken, "blocks": clean_blocks}


def _extract_spoken_fallback(raw_obj: Any, raw_text: str) -> str | None:
    """Safely salvage concise spoken text only when retry still fails strict schema, or None if unsalvageable."""
    if isinstance(raw_obj, dict) and isinstance(raw_obj.get("spoken"), str):
        cand = _HTML_TAG_RE.sub("", _SCRIPT_BLOCK_RE.sub("", raw_obj["spoken"]))
        cand = re.sub(r"\s+", " ", cand).strip()
        if cand:
            return cand[:MAX_SPOKEN_CHARS]
    if raw_text:
        cleaned = _HTML_TAG_RE.sub("", _SCRIPT_BLOCK_RE.sub("", raw_text))
        cleaned = _CONTROL_RE.sub("", cleaned).strip()
        # Try salvaging quoted "spoken": "..." if partial JSON
        m = re.search(r'"spoken"\s*:\s*"([^"]{3,400})', cleaned)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()[:MAX_SPOKEN_CHARS]
        if not cleaned.startswith("{"):
            sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", cleaned))
            joined = " ".join(sentences[:2]).strip()
            if joined:
                return joined[:280]
    return None


def generate_validated_cloud_response(
    provider: CloudProvider,
    system: str,
    messages: list[dict[str, str]],
    *,
    max_repairs: int = 1,
    tools: list[dict[str, Any]] | None = None,
    tool_executor: Any | None = None,
    max_tool_iterations: int = 4,
) -> tuple[dict[str, Any], int, int, bool]:
    """Call provider, validate strictly, retry once on invalid JSON/schema, or fall back to spoken text only.

    Returns (validated_payload, total_req_bytes, total_resp_bytes, used_spoken_fallback).
    """
    req_total = 0
    resp_total = 0
    last_raw_text = ""
    last_obj: Any = None
    last_exc: BaseException | None = None
    cur_messages = list(messages)

    for attempt in range(max_repairs + 1):
        try:
            if tools and tool_executor is not None and hasattr(provider, "generate_with_tools"):
                raw_obj = provider.generate_with_tools(
                    system,
                    cur_messages,
                    tools=tools,
                    tool_executor=tool_executor,
                    schema=CLOUD_RESPONSE_JSON_SCHEMA,
                    max_iterations=max_tool_iterations,
                )
            else:
                raw_obj = provider.generate(system, cur_messages, CLOUD_RESPONSE_JSON_SCHEMA)
            req_b, resp_b = getattr(provider, "last_io_bytes", (0, 0))
            req_total += int(req_b)
            resp_total += int(resp_b)
            last_obj = raw_obj
            return validate_cloud_payload(raw_obj), req_total, resp_total, False
        except CloudInvalidJsonError as exc:
            last_exc = exc
            req_total += int(exc.request_bytes)
            resp_total += int(exc.response_bytes)
            last_raw_text = exc.raw_text
            err_reason = str(exc)
        except CloudSchemaError as exc:
            last_exc = exc
            err_reason = str(exc)
            last_raw_text = json.dumps(last_obj, ensure_ascii=False)[:400] if last_obj is not None else ""

        if attempt >= max_repairs:
            break

        snippet = re.sub(r"\s+", " ", last_raw_text)[:240]
        cur_messages = list(messages) + [
            {"role": "assistant", "text": snippet or "(invalid JSON)"},
            {
                "role": "user",
                "text": (
                    f"Repair your previous output so it is strictly valid JSON matching {{\"spoken\": str, \"blocks\": [...]}} "
                    f"(error: {err_reason}; max 4 blocks, table <=8x20, chart <=12x4, finite numbers only, no unknown keys)."
                ),
            },
        ]

    salvaged = _extract_spoken_fallback(last_obj, last_raw_text)
    if salvaged:
        return {"spoken": salvaged, "blocks": []}, req_total, resp_total, True
    if last_exc is not None:
        raise last_exc
    raise CloudSchemaError("Cloud response did not match required output format.")
