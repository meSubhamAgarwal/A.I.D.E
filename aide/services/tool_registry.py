"""Allowlisted Tool Registry: every action has a name, description, arg schema, risk level, and handler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..security.audit import AuditLogger

RiskLevel = Literal["safe", "confirm"]

_JSON_SCHEMA_TYPES = {
    "string": "string",
    "str": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
}

_RISKY_TOOL_TOKENS = (
    "delete",
    "remove",
    "rename",
    "send",
    "run",
    "exec",
    "shell",
    "force_close",
    "close_all",
)


def is_risky_tool(name: str, spec: "ToolSpec | None" = None) -> bool:
    """Return True if executing the tool requires explicit user confirmation."""
    if spec is not None and spec.risk_level == "confirm":
        return True
    low = (name or "").strip().lower()
    return any(tok in low for tok in _RISKY_TOOL_TOKENS)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: dict[str, str]
    risk_level: RiskLevel
    handler: Callable[[dict[str, Any]], str]


@dataclass
class ToolResult:
    ok: bool
    output: str
    needs_confirm: bool = False


class ToolRegistry:
    """Central allowlist of AIDE tools. Both Tier 1 NLU and Tier 2 LLM route strictly through here."""

    def __init__(self, audit: AuditLogger) -> None:
        self._audit = audit
        self._tools: dict[str, ToolSpec] = {}
        self.last_executed_tool: str = ""

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def describe_for_llm(self) -> list[dict[str, Any]]:
        """Return safe tool schemas only (no file names, no secrets, no user data)."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "args": t.args_schema,
                "risk": t.risk_level,
            }
            for t in self._tools.values()
        ]

    def to_gemini_declarations(self) -> list[dict[str, Any]]:
        """Convert every registered tool into a Gemini functionDeclaration dict."""
        decls: list[dict[str, Any]] = []
        for t in self._tools.values():
            props: dict[str, Any] = {}
            for arg_name, raw_type in t.args_schema.items():
                json_type = _JSON_SCHEMA_TYPES.get(str(raw_type or "string").strip().lower(), "string")
                props[arg_name] = {
                    "type": json_type,
                    "description": arg_name.replace("_", " "),
                }
            decls.append(
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                    },
                }
            )
        return decls

    def execute(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        confirmed: bool = False,
    ) -> ToolResult:
        """Validate tool name & args, enforce risk level, log, and execute."""
        spec = self._tools.get(name)
        if spec is None:
            self._audit.log_action("tool_call", str(name), "blocked", "unknown tool")
            return ToolResult(ok=False, output=f"Blocked: '{name}' is not an allowlisted tool.")
        self.last_executed_tool = name

        clean_args: dict[str, Any] = {}
        raw_args = args or {}
        if not isinstance(raw_args, dict):
            self._audit.log_action("tool_call", name, "blocked", "invalid args type")
            return ToolResult(ok=False, output="Blocked: tool arguments must be an object.")

        for k in spec.args_schema:
            if k in raw_args and raw_args[k] is not None:
                val = raw_args[k]
                if isinstance(val, str):
                    max_len = 65536 if k == "content" else 300
                    clean_args[k] = val.strip()[:max_len]
                elif isinstance(val, (int, float, bool)):
                    clean_args[k] = val

        if spec.risk_level == "confirm" and not confirmed:
            self._audit.log_action("tool_call", name, "allowed", "requires confirmation")
            return ToolResult(
                ok=False,
                needs_confirm=True,
                output=f"Confirmation required before running '{name}'.",
            )

        out = spec.handler(clean_args)
        self._audit.log_action("tool_call", name, "allowed", f"args={list(clean_args.keys())}")
        return ToolResult(ok=True, output=out)

