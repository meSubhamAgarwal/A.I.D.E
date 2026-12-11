"""LLM-independent Communication & Vocabulary Engine: refined British-English 'sir' command register."""

from __future__ import annotations

import random
import re
from enum import Enum
from typing import Any

from .tts_engine import CANONICAL_ACKS


class ResponseMode(str, Enum):
    """Selects response brevity and register independently of the voice backend."""

    COMMAND = "command"
    CONVERSATIONAL = "conversational"
    TECHNICAL = "technical"
    PRIORITY = "priority"


# Avoid robotic filler or pre-action narration ("Certainly! I will now...") while keeping respectful 'sir'.
_BANNED_PREFIX_RE = re.compile(
    r"^\s*(?:(?:yes,?\s+)?(?:certainly|of\s+course|sure(?:\s+thing)?|absolutely|no\s+problem|happy\s+to(?:\s+help)?)"
    r"|here\s+(?:you\s+go|is\s+what\s+i\s+found)"
    r"|i(?:'ll|\s+will)\s+(?:now\s+)?(?:go\s+ahead\s+and\s+)?)"
    r"[,!:\s-]*",
    flags=re.IGNORECASE,
)
_SPACE_RE = re.compile(r"\s+")


def format_list_natural(items: list[str], *, conj: str = "and") -> str:
    """Format 1/2/3+ names cleanly ('A', 'A and B', 'A, B, and C')."""
    clean = [x.strip() for x in items if x and x.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} {conj} {clean[1]}"
    return ", ".join(clean[:-1]) + f", {conj} {clean[-1]}"


class CommsEngine:
    """Formats verified outcomes into composed British-English responses addressing the user as sir."""

    _TEMPLATES: dict[tuple[str, bool], tuple[str, ...]] = {
        ("wake_call", True): ("At your service, sir.",),
        ("greeting", True): (
            "At your service, sir.",
            "Ready when you are, sir.",
            "Standing by, sir.",
        ),
        ("good_morning", True): ("Good morning, sir.",),
        ("good_afternoon", True): ("Good afternoon, sir.",),
        ("good_evening", True): ("Good evening, sir.",),
        ("good_night", True): ("Good night, sir.",),
        ("farewell", True): ("Goodbye, sir. Standing by whenever you need me.", "Standing by, sir."),
        ("thanks", True): ("My pleasure, sir.", "At your service, sir.", "Anytime, sir."),
        ("status_check", True): (
            "All systems operational, sir.",
            "Operating at full capacity, sir.",
            "Right here and ready, sir.",
        ),
        ("open_app", True): ("Opening {target}.",),
        ("already_open", True): ("{target} is already open.",),
        ("close_app", True): ("Closed {target}.",),
        ("not_running", False): ("{target} isn't running right now, sir.",),
        ("music_pause", True): ("Paused playback.",),
        ("music_resume", True): ("Resuming playback.",),
        ("music_stop", True): ("Playback stopped.",),
        ("music_next", True): ("Skipped.",),
        ("music_prev", True): ("Previous track.",),
        ("music_forward", True): ("Skipped forward 15 seconds.",),
        ("music_rewind", True): ("Rewound 15 seconds.",),
        ("music_shuffle_on", True): ("Shuffle enabled for the queue.",),
        ("music_shuffle_off", True): ("Shuffle turned off.",),
        ("music_vol_down", True): ("Volume lowered.",),
        ("music_vol_up", True): ("Volume raised.",),
        ("music_muted", True): ("Muted.",),
        ("cancelled", True): ("Cancelled, sir.",),
        ("timer_none", True): ("No active timers, sir.",),
        ("alarm_none", True): ("No alarms set, sir.",),
        ("calendar_empty", True): ("Your calendar is clear, sir.",),
        ("blocked_offline", False): ("Offline Mode is active, sir, so external links stay blocked.",),
        ("unknown", False): ("Didn't catch that.",),
    }

    _PRESENCE_REPLIES: dict[str, tuple[str, ...]] = {
        "im_home": (
            "Welcome home, {title}.",
            "Welcome back, {title}. Systems are standing by.",
            "Good to have you back home, {title}.",
            "At your service, {title}. Everything is ready.",
        ),
        "im_back": (
            "Welcome back, {title}.",
            "At your service, {title}.",
            "Right here and ready, {title}.",
            "Standing by as always, {title}.",
        ),
        "good_morning": (
            "Good morning, {title}.",
            "Good morning, {title}. Systems are ready whenever you are.",
            "Good morning, {title}. All systems nominal and standing by.",
            "Good morning, {title}. Ready for the day's orders.",
        ),
        "thanks": (
            "My pleasure, {title}.",
            "At your service, {title}.",
            "Anytime, {title}.",
            "Happy to oblige, {title}.",
        ),
        "good_night": (
            "Good night, {title}.",
            "Good night, {title}. Standing by until morning.",
            "Good night, {title}. Rest well.",
            "Good night, {title}. Systems idling cleanly.",
        ),
        "how_are_you": (
            "All systems operational, {title}. Ready when you are.",
            "Operating smoothly, {title}. How may I help?",
            "Right here and at your service, {title}.",
            "Running cleanly and standing by, {title}.",
        ),
    }

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self._cfg = cfg or {}
        self._assistant_name = str((self._cfg.get("name") or "Jarvis")).strip() or "Jarvis"
        self._last_variant_idx: dict[str, int] = {}
        self._last_presence_reply: dict[str, str] = {}
        self._rng = random.Random()

    def update_config(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg or {}
        self._assistant_name = str((self._cfg.get("name") or "Jarvis")).strip() or "Jarvis"

    def _effective_title(self, title: str | None = None) -> str:
        if title and str(title).strip():
            return str(title).strip()[:32]
        cl = self._cfg.get("cloud", {}) if isinstance(self._cfg, dict) else {}
        if isinstance(cl, dict) and cl.get("enabled"):
            t = str(cl.get("user_title", "sir") or "sir").strip()[:32]
            return t or "sir"
        return "sir"

    def render_presence(self, intent: str, *, title: str | None = None) -> str:
        """Return a randomized in-character local reply for greetings/presence (never uses cloud)."""
        options = self._PRESENCE_REPLIES.get(intent)
        eff_title = self._effective_title(title)
        if not options:
            return self.render(intent, mode=ResponseMode.CONVERSATIONAL)
        prev = self._last_presence_reply.get(intent)
        pool = [opt for opt in options if opt != prev] if len(options) > 1 and prev else list(options)
        chosen = self._rng.choice(pool)
        self._last_presence_reply[intent] = chosen
        return self.polish(chosen.format(title=eff_title), ResponseMode.CONVERSATIONAL)

    @property
    def cached_acks(self) -> tuple[str, ...]:
        """Return canonical short phrases pre-rendered in TTS RAM cache."""
        return CANONICAL_ACKS

    def classify_mode(self, intent: str, *, ok: bool = True, urgent: bool = False) -> ResponseMode:
        if urgent or intent in {"confirm_force_close", "confirm_force_close_multi", "blocked_offline", "security_block"}:
            return ResponseMode.PRIORITY
        if intent in {"system_stats", "math_result", "diagnostics"}:
            return ResponseMode.TECHNICAL
        if intent in {
            "wake_call",
            "greeting",
            "good_morning",
            "good_afternoon",
            "good_evening",
            "good_night",
            "farewell",
            "thanks",
            "status_check",
            "calendar_list",
            "clarify",
            "unknown",
        }:
            return ResponseMode.CONVERSATIONAL
        return ResponseMode.COMMAND

    def _pick(self, key: tuple[str, bool]) -> str:
        options = self._TEMPLATES.get(key)
        if not options:
            return "Done, sir." if key[1] else "Unable to complete that, sir."
        if len(options) == 1:
            return options[0]
        tag = f"{key[0]}:{key[1]}"
        prev = self._last_variant_idx.get(tag, -1)
        nxt = (prev + 1) % len(options)
        self._last_variant_idx[tag] = nxt
        return options[nxt]

    def polish(self, text: str, mode: ResponseMode = ResponseMode.COMMAND) -> str:
        """Strip robotic preambles while preserving concise respectful phrasing."""
        raw = _SPACE_RE.sub(" ", (text or "")).strip()
        if not raw:
            return ""
        if not raw.startswith("[Read-only file data:"):
            cleaned = raw
            for _ in range(4):
                nxt = _BANNED_PREFIX_RE.sub("", cleaned)
                if nxt == cleaned:
                    break
                cleaned = nxt
            cleaned = _SPACE_RE.sub(" ", cleaned).strip()
            if cleaned:
                raw = cleaned[0].upper() + cleaned[1:]
        if mode == ResponseMode.COMMAND and len(raw) > 220:
            first = re.split(r"(?<=[.!?])\s+", raw, maxsplit=1)[0].strip()
            return first or raw[:220]
        return raw

    def render(
        self,
        intent: str,
        *,
        ok: bool = True,
        mode: ResponseMode | None = None,
        urgent: bool = False,
        **ctx: Any,
    ) -> str:
        chosen_mode = mode or self.classify_mode(intent, ok=ok, urgent=urgent)
        tmpl = self._pick((intent, ok))
        try:
            rendered = tmpl.format(**ctx)
        except Exception:
            rendered = tmpl
        return self.polish(rendered, chosen_mode)

    def format_multi_already_open(self, apps: list[str]) -> str:
        if len(apps) == 1:
            return f"{apps[0]} is already open."
        if len(apps) == 2:
            return f"{apps[0]} and {apps[1]} are both already open, sir."
        return f"{format_list_natural(apps)} are all already open, sir."

    def format_multi_not_running(self, apps: list[str]) -> str:
        if len(apps) == 1:
            return f"{apps[0]} doesn't appear to be running right now, sir."
        if len(apps) == 2:
            return f"Neither {apps[0]} nor {apps[1]} is running right now, sir."
        return f"{format_list_natural(apps)} aren't running right now, sir."

    def format_multi_opened(self, apps: list[str]) -> str:
        if len(apps) == 1:
            return f"Opening {apps[0]}."
        return f"Opening {format_list_natural(apps)}, sir."

    def format_system_stats(self, st: dict[str, Any]) -> str:
        return self.polish(
            f"CPU is at {st['cpu_percent']}%, RAM at {st['ram_percent']}% "
            f"({st['ram_used_gb']} of {st['ram_total_gb']} GB), and {self._assistant_name} uses {st['aide_ram_mb']} MB, sir.",
            ResponseMode.TECHNICAL,
        )
