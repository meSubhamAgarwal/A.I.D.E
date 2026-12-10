"""Tier 1 order-independent natural language intent & slot extractor (no LLM required)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Contraction & multi-word synonym normalization before tokenization
_PHRASE_REPLACEMENTS = (
    (r"\bwhat's\b", "what is"),
    (r"\bwhats\b", "what is"),
    (r"\bwhat're\b", "what are"),
    (r"\bhow's\b", "how is"),
    (r"\bit's\b", "it is"),
    (r"\bthat's\b", "that is"),
    (r"\btoday's\b", "today"),
    (r"\blet's\b", "please"),
    (r"\bi'd\b", "i would"),
    (r"\bi'll\b", "i will"),
    (r"\bi'm\b", "i am"),
    (r"\bfire(?:s|d)? up\b", "open"),
    (r"\bfiring up\b", "open"),
    (r"\bbring(?:s)? up\b", "open"),
    (r"\bbringing up\b", "open"),
    (r"\bpull(?:s|ed)? up\b", "open"),
    (r"\bpulling up\b", "open"),
    (r"\bswitch(?:es)? to\b", "open"),
    (r"\bgo(?:es)? to\b", "open"),
    (r"\btake me to\b", "open"),
    (r"\bhead to\b", "open"),
    (r"\bjump to\b", "open"),
    (r"\bopen(?:s|ed)? up\b", "open"),
    (r"\bopening up\b", "open"),
    (r"\bstart(?:s|ed)? up\b", "open"),
    (r"\bstarting up\b", "open"),
    (r"\bpop open\b", "open"),
    (r"\bcrack open\b", "open"),
    (r"\bspin(?:s)? up\b", "open"),
    (r"\bboot(?:s|ed)? up\b", "open"),
    (r"\bturn(?:s)? on\b", "open"),
    (r"\bpower(?:s)? on\b", "open"),
    (r"\bshut(?:ting|s)?\s+up\b", "be_quiet"),
    (r"\bshut(?:s)? down\b", "close"),
    (r"\bshutting down\b", "close"),
    (r"\bclose(?:s|d)? down\b", "close"),
    (r"\bclosing down\b", "close"),
    (r"\bclose(?:s|d)? out\b", "close"),
    (r"\bkill(?:s|ed)? off\b", "close"),
    (r"\bturn(?:s)? off\b", "close"),
    (r"\bturning off\b", "close"),
    (r"\bswitch(?:es)? off\b", "close"),
    (r"\bpower(?:s)? off\b", "close"),
    (r"\bforce[- ]close\b", "close"),
    (r"\bforce[- ]quit\b", "close"),
    (r"\bset(?:s)? up\b", "set"),
    (r"\bput(?:s)? on\b", "play"),
    (r"\bputting on\b", "play"),
    (r"\bkick(?:s)? off\b", "play"),
    (r"\bturn(?:s)? (?:the )?(?:volume )?up\b", "volume up"),
    (r"\bcrank(?:s)? (?:it |the volume )?up\b", "volume up"),
    (r"\bturn(?:s)? (?:the )?(?:volume )?down\b", "volume down"),
    (r"\bfind out\b", "show"),
    (r"\btake a look at\b", "show"),
    (r"\bwhat can you do\b", "help"),
)

# Polite / noise words stripped when extracting target slots
_FILLER_WORDS = {
    "please",
    "kindly",
    "hey",
    "hi",
    "hello",
    "ora",
    "aura",
    "aide",
    "aid",
    "okay",
    "ok",
    "alright",
    "sir",
    "buddy",
    "thanks",
    "thank",
    "uh",
    "um",
    "erm",
    "well",
    "so",
    "can",
    "could",
    "would",
    "will",
    "should",
    "shall",
    "may",
    "might",
    "you",
    "me",
    "i",
    "for",
    "to",
    "my",
    "your",
    "our",
    "the",
    "a",
    "an",
    "some",
    "something",
    "anything",
    "this",
    "that",
    "just",
    "now",
    "right",
    "currently",
    "really",
    "actually",
    "basically",
    "quickly",
    "immediately",
    "tell",
    "is",
    "are",
    "am",
    "be",
    "do",
    "does",
    "did",
    "it",
    "what",
    "whats",
    "up",
    "in",
    "of",
    "on",
    "inside",
    "from",
    "app",
    "application",
    "program",
    "software",
    "tool",
    "utility",
    "called",
    "named",
}

_SINGULAR_MAP = {
    "calculators": "calculator",
    "folders": "folder",
    "directories": "directory",
    "dirs": "directory",
    "files": "file",
    "docs": "doc",
    "notes": "note",
    "alarms": "alarm",
    "reminders": "alarm",
    "timers": "timer",
    "countdowns": "timer",
    "schedules": "calendar",
    "calendars": "calendar",
    "events": "event",
    "meetings": "meeting",
    "appointments": "appointment",
    "songs": "song",
    "tunes": "song",
    "tune": "song",
    "melodies": "song",
    "melody": "song",
    "audio": "music",
    "tracks": "track",
    "vibes": "vibes",
    "playlists": "playlist",
    "albums": "playlist",
    "album": "playlist",
    "emails": "email",
    "mails": "mail",
    "apps": "app",
    "applications": "application",
    "programs": "program",
    "preferences": "settings",
    "config": "settings",
    "maps": "map",
    "downloads": "downloads",
    "documents": "documents",
}

_ACTION_SYNONYMS = {
    # open (base, 3rd-person -s/-es, progressive/past — omit "running" so "running timers/apps" stays descriptive)
    "open": "open",
    "opens": "open",
    "opening": "open",
    "opened": "open",
    "launch": "open",
    "launches": "open",
    "launching": "open",
    "launched": "open",
    "start": "open",
    "starts": "open",
    "starting": "open",
    "started": "open",
    "run": "open",
    "runs": "open",
    "boot": "open",
    "boots": "open",
    "booting": "open",
    "booted": "open",
    "load": "open",
    "loads": "open",
    "loading": "open",
    "loaded": "open",
    "trigger": "open",
    "triggers": "open",
    "activate": "open",
    "activates": "open",
    "execute": "open",
    "executes": "open",
    "invoke": "open",
    "invokes": "open",
    "browse": "open",
    "browses": "open",
    "access": "open",
    "accesses": "open",
    "visit": "open",
    "visits": "open",
    # close
    "close": "close",
    "closes": "close",
    "closing": "close",
    "closed": "close",
    "shut": "close",
    "shuts": "close",
    "shutting": "close",
    "quit": "close",
    "quits": "close",
    "quitting": "close",
    "exit": "close",
    "exits": "close",
    "exiting": "close",
    "exited": "close",
    "kill": "close",
    "kills": "close",
    "killing": "close",
    "killed": "close",
    "terminate": "close",
    "terminates": "close",
    "terminating": "close",
    "terminated": "close",
    # show
    "show": "show",
    "shows": "show",
    "showing": "show",
    "shown": "show",
    "view": "show",
    "views": "show",
    "viewing": "show",
    "display": "show",
    "displays": "show",
    "displaying": "show",
    "check": "show",
    "checks": "show",
    "checking": "show",
    "checked": "show",
    "reveal": "show",
    "reveals": "show",
    "preview": "show",
    "previews": "show",
    # list
    "list": "list",
    "lists": "list",
    "listing": "list",
    "listed": "list",
    "ls": "list",
    "dir": "list",
    "enumerate": "list",
    "enumerates": "list",
    "scan": "list",
    "scans": "list",
    # read
    "read": "read",
    "reads": "read",
    "reading": "read",
    "inspect": "read",
    "inspects": "read",
    "inspecting": "read",
    "cat": "read",
    "print": "read",
    "prints": "read",
    "printing": "read",
    "summarize": "read",
    "summarizes": "read",
    # play
    "play": "play",
    "plays": "play",
    "playing": "play",
    "played": "play",
    "listen": "play",
    "listens": "play",
    "listening": "play",
    "stream": "play",
    "streams": "play",
    "streaming": "play",
    "spin": "play",
    "spins": "play",
    # shuffle / random
    "shuffle": "shuffle",
    "shuffles": "shuffle",
    "shuffling": "shuffle",
    "shuffled": "shuffle",
    "randomize": "shuffle",
    "randomizes": "shuffle",
    "randomizing": "shuffle",
    "random": "random",
    "randomly": "random",
    # pause / resume / stop / seek / track navigation
    "pause": "pause",
    "pauses": "pause",
    "pausing": "pause",
    "paused": "pause",
    "hold": "pause",
    "holds": "pause",
    "holding": "pause",
    "freeze": "pause",
    "resume": "resume",
    "resumes": "resume",
    "resuming": "resume",
    "resumed": "resume",
    "unpause": "resume",
    "unpauses": "resume",
    "unpausing": "resume",
    "continue": "resume",
    "continues": "resume",
    "continuing": "resume",
    "stop": "stop",
    "stops": "stop",
    "stopping": "stop",
    "stopped": "stop",
    "halt": "stop",
    "halts": "stop",
    "halting": "stop",
    "silence": "stop",
    "silences": "stop",
    "silencing": "stop",
    "hush": "stop",
    "cease": "stop",
    "next": "next",
    "skip": "next",
    "skips": "next",
    "skipping": "next",
    "skipped": "next",
    "previous": "prev",
    "prev": "prev",
    "back": "prev",
    "backs": "prev",
    "forward": "forward",
    "forwards": "forward",
    "forwarding": "forward",
    "ff": "forward",
    "rewind": "rewind",
    "rewinds": "rewind",
    "rewinding": "rewind",
    "backward": "rewind",
    "backwards": "rewind",
    # set / cancel
    "set": "set",
    "sets": "set",
    "create": "set",
    "creates": "set",
    "creating": "set",
    "created": "set",
    "add": "set",
    "adds": "set",
    "adding": "set",
    "added": "set",
    "schedule": "set",
    "schedules": "set",
    "scheduling": "set",
    "scheduled": "set",
    "make": "set",
    "makes": "set",
    "making": "set",
    "remind": "set",
    "reminds": "set",
    "reminding": "set",
    "reminded": "set",
    "wake": "set",
    "wakes": "set",
    "waking": "set",
    "book": "set",
    "books": "set",
    "configure": "set",
    "configures": "set",
    "adjust": "set",
    "adjusts": "set",
    "adjusting": "set",
    "change": "set",
    "changes": "set",
    "cancel": "cancel",
    "cancels": "cancel",
    "cancelling": "cancel",
    "canceling": "cancel",
    "cancelled": "cancel",
    "canceled": "cancel",
    "delete": "cancel",
    "deletes": "cancel",
    "deleting": "cancel",
    "deleted": "cancel",
    "remove": "cancel",
    "removes": "cancel",
    "removing": "cancel",
    "removed": "cancel",
    "clear": "cancel",
    "clears": "cancel",
    "clearing": "cancel",
    "cleared": "cancel",
    "drop": "cancel",
    "drops": "cancel",
    "erase": "cancel",
    "erases": "cancel",
}

_DOMAIN_WORDS = {
    "folder",
    "directory",
    "file",
    "doc",
    "alarm",
    "timer",
    "calendar",
    "event",
    "meeting",
    "appointment",
    "music",
    "song",
    "track",
    "vibes",
    "playlist",
    "map",
    "email",
    "mail",
    "inbox",
    "gmail",
    "spotify",
    "voice",
    "diagnostics",
    "security",
    "audit",
    "settings",
    "tasks",
}


@dataclass
class ParsedUtterance:
    raw: str
    normalized: str
    actions: list[str] = field(default_factory=list)
    domains: set[str] = field(default_factory=set)
    target_tokens: list[str] = field(default_factory=list)
    target_text: str = ""
    raw_tokens: list[str] = field(default_factory=list)


def normalize_text(raw: str) -> str:
    txt = (raw or "").strip().lower()
    # Strip trailing possessive 's ("calculator's" -> "calculator", never "calculator s")
    txt = re.sub(r"['’]s\b", "", txt)
    for pat, repl in _PHRASE_REPLACEMENTS:
        txt = re.sub(pat, repl, txt)
    txt = re.sub(r"[^a-z0-9:./\\_-]+", " ", txt)
    txt = re.sub(r"[.!?]+(?=\s|$)", "", txt)
    return re.sub(r"\s+", " ", txt).strip()


def parse_utterance(raw: str) -> ParsedUtterance:
    """Extract canonical actions, domain hints, and target tokens regardless of word order."""
    norm = normalize_text(raw)
    raw_tokens = norm.split()

    actions: list[str] = []
    domains: set[str] = set()
    target_tokens: list[str] = []

    for tok in raw_tokens:
        # Preserve path-like tokens intact
        if "/" in tok or "\\" in tok or ":" in tok:
            target_tokens.append(tok)
            continue
        canon_tok = _SINGULAR_MAP.get(tok, tok)

        if canon_tok in _ACTION_SYNONYMS:
            act = _ACTION_SYNONYMS[canon_tok]
            if act not in actions:
                actions.append(act)
            continue

        if canon_tok in _DOMAIN_WORDS:
            domains.add(canon_tok)
            # Keep words like 'downloads' or 'documents' if ever placed here? (They aren't in _DOMAIN_WORDS.)
            continue

        if canon_tok in _FILLER_WORDS:
            continue

        target_tokens.append(tok)

    return ParsedUtterance(
        raw=raw,
        normalized=norm,
        actions=actions,
        domains=domains,
        target_tokens=target_tokens,
        target_text=" ".join(target_tokens).strip(),
        raw_tokens=raw_tokens,
    )


def parse_time_hm(raw: str) -> str | None:
    """Parse '7:30 am', '18:45', '7 pm', etc. anywhere inside text into 'HH:MM'."""
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b", raw.lower())
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2) or 0)
    ampm = (m.group(3) or "").replace(".", "")
    if not ampm and m.group(2) is None:
        return None
    if ampm == "pm" and hh < 12:
        hh += 12
    elif ampm == "am" and hh == 12:
        hh = 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return f"{hh:02d}:{mm:02d}"


def parse_duration_seconds(raw: str) -> int | None:
    """Parse durations like '5 minutes', '1 hr 30 mins', '45 secs' anywhere in text."""
    total = 0
    found = False
    for num_str, unit in re.findall(
        r"(\d+)\s*(hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec)\b",
        raw.lower(),
    ):
        n = int(num_str)
        found = True
        if unit.startswith(("hour", "hr")):
            total += n * 3600
        elif unit.startswith("min"):
            total += n * 60
        else:
            total += n
    return total if found and total > 0 else None

