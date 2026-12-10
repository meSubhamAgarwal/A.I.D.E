"""RAM-only short-term conversation and entity context memory (capped, never saved to disk)."""

from __future__ import annotations

import re
import threading
from collections import deque
from typing import Any


class ContextMemory:
    """Stores recent turns and last referenced entities in RAM only."""

    def __init__(self, max_turns: int = 8) -> None:
        self._lock = threading.Lock()
        self._turns: deque[dict[str, str]] = deque(maxlen=max(2, int(max_turns)))
        self._slots: dict[str, Any] = {
            "last_app": None,
            "last_folder": None,
            "last_file": None,
            "last_saved_path": None,
            "last_track": None,
            "last_math_value": None,
            "last_math_expr": None,
            "last_entity_kind": None,  # "app" | "folder" | "file" | "track"
        }

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        with self._lock:
            self._turns.append({"user": user_text[:300], "assistant": assistant_text[:300]})

    def set_entity(self, kind: str, value: Any) -> None:
        with self._lock:
            if kind in ("app", "folder", "file", "track"):
                self._slots[f"last_{kind}"] = value
                self._slots["last_entity_kind"] = kind
            elif kind == "last_saved_path":
                self._slots["last_saved_path"] = value

    def set_math(self, value: float, expr: str) -> None:
        with self._lock:
            self._slots["last_math_value"] = float(value)
            self._slots["last_math_expr"] = str(expr)

    def get(self, key: str) -> Any:
        with self._lock:
            return self._slots.get(key)

    def recent_turns(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._turns)

    def resolve_pronouns(self, text: str) -> tuple[str, str | None]:
        """Resolve 'it' / 'that one' / 'that app' in open/close/read commands.
        Returns (rewritten_text, resolved_kind).
        """
        low = (text or "").strip().lower()
        with self._lock:
            last_kind = self._slots.get("last_entity_kind")
            last_app = self._slots.get("last_app")
            last_folder = self._slots.get("last_folder")
            last_file = self._slots.get("last_file")

        if re.search(r"\b(that app|this app)\b", low) and last_app:
            return re.sub(r"\b(that app|this app)\b", last_app, text, flags=re.IGNORECASE), "app"
        if re.search(r"\b(that folder|this folder)\b", low) and last_folder:
            return re.sub(r"\b(that folder|this folder)\b", last_folder, text, flags=re.IGNORECASE), "folder"
        if re.search(r"\b(that file|this file)\b", low) and last_file:
            return re.sub(r"\b(that file|this file)\b", last_file, text, flags=re.IGNORECASE), "file"

        if re.search(r"\b(it|that one|that|this)\b", low):
            if any(w in low for w in ("close", "shut", "quit", "exit", "kill")) and last_app:
                return re.sub(r"\b(it|that one|that|this)\b", last_app, text, flags=re.IGNORECASE), "app"
            if any(w in low for w in ("read", "view")) and last_file:
                return re.sub(r"\b(it|that one|that|this)\b", last_file, text, flags=re.IGNORECASE), "file"
            if "open" in low:
                target = last_app if last_kind == "app" and last_app else (last_folder or last_app)
                if target:
                    kind = "app" if target == last_app else "folder"
                    return re.sub(r"\b(it|that one|that|this)\b", target, text, flags=re.IGNORECASE), kind

        return text, None

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            for k in self._slots:
                self._slots[k] = None

