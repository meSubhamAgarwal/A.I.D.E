"""Local owned music library scanner with mood sub-folders and strict PathGuard enforcement."""

from __future__ import annotations

import difflib
import hashlib
import os
import pathlib
import re
import threading
from dataclasses import dataclass
from typing import Any

from rapidfuzz import fuzz

from ..security.audit import AuditLogger
from ..security.path_safety import PathAccessError, PathGuard, _is_reparse_or_symlink

AUDIO_MIME_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _clean_song_title(stem: str) -> tuple[str, str]:
    """Return (full_searchable_title, clean_short_spoken_title)."""
    full = re.sub(r"^\d+[\s._-]+", "", stem)
    full = re.sub(r"[_]+", " ", full)
    full = re.sub(r"\s+", " ", full).strip()

    # For speech/display: trim movie tags '(From ...)', '- From ...', '| ...', and multi-space credits
    raw_short = re.sub(r"^\d+[\s._-]+", "", stem)
    raw_short = re.split(r"\s{2,}|\s+-\s+from\b|\s*\(from\b|\s*\[|\s*\|", raw_short, maxsplit=1, flags=re.IGNORECASE)[0]
    raw_short = re.sub(r"\bsong\b.*$", "", raw_short, flags=re.IGNORECASE).strip(" -_")
    raw_short = re.sub(r"[_]+", " ", raw_short)
    raw_short = re.sub(r"\s+", " ", raw_short).strip()
    short = raw_short or full
    # Hard cap spoken title to 5 words max so it never rambles
    words = short.split()
    if len(words) > 6:
        short = " ".join(words[:6])
    return full, short


@dataclass
class Track:
    track_id: str
    title: str
    short_title: str
    mood: str
    filename: str
    ext: str
    size_bytes: int
    path: pathlib.Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.track_id,
            "title": self.short_title,
            "full_title": self.title,
            "mood": self.mood,
            "filename": self.filename,
            "ext": self.ext,
            "size_bytes": self.size_bytes,
        }


class MusicLibrary:
    """Indexes owned local audio files inside library_root and its mood sub-folders."""

    def __init__(
        self,
        cfg: dict[str, Any],
        audit: AuditLogger,
        internal_dirs: list[pathlib.Path] | None = None,
    ) -> None:
        self._cfg = cfg
        self._audit = audit
        self._lock = threading.Lock()
        self._tracks: list[Track] = []
        self._by_id: dict[str, Track] = {}
        self._moods: list[str] = []
        self._version = 0

        music_cfg = cfg.get("music", {})
        raw_root = str(music_cfg.get("library_root") or "").strip()
        if raw_root:
            self._library_root = pathlib.Path(raw_root).expanduser().resolve(strict=False)
            roots = [self._library_root]
        else:
            self._library_root = pathlib.Path("__unconfigured_music_root__")
            roots = []
        # Dedicated PathGuard scoped strictly to library_root (blocks junctions/symlinks/sensitive dirs)
        self._guard = PathGuard(
            allowed_roots=roots,
            audit=audit,
            internal_dirs=internal_dirs or [],
        )
        self.scan()

    @property
    def library_root(self) -> pathlib.Path:
        return self._library_root

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.get("music", {}).get("enabled", True))

    def scan(self) -> int:
        """Scan library_root and mood sub-folders for supported owned audio files."""
        tracks: list[Track] = []
        by_id: dict[str, Track] = {}
        mood_set: set[str] = set()

        if self._library_root.exists() and self._guard.allowed_roots:
            for dirpath, dirnames, filenames in os.walk(self._library_root):
                cur = pathlib.Path(dirpath)
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if not d.startswith(".") and not _is_reparse_or_symlink(cur / d)
                )
                try:
                    rel = cur.relative_to(self._library_root)
                except ValueError:
                    dirnames[:] = []
                    continue
                if len(rel.parts) >= 2:
                    dirnames[:] = []

                mood = rel.parts[0].lower() if rel.parts else "general"
                if rel.parts:
                    mood_set.add(mood)

                for fname in sorted(filenames):
                    cand = cur / fname
                    ext = cand.suffix.lower()
                    if ext not in AUDIO_MIME_TYPES:
                        continue
                    if fname.startswith(".") or _is_reparse_or_symlink(cand):
                        continue
                    try:
                        validated = self._guard.validate(cand, must_exist=True)
                    except PathAccessError:
                        continue
                    if not validated.is_file():
                        continue
                    tid = hashlib.sha256(str(validated).encode("utf-8")).hexdigest()[:16]
                    full_title, short_title = _clean_song_title(validated.stem)
                    tr = Track(
                        track_id=tid,
                        title=full_title or validated.stem,
                        short_title=short_title or validated.stem,
                        mood=mood,
                        filename=validated.name,
                        ext=ext,
                        size_bytes=validated.stat().st_size,
                        path=validated,
                    )
                    tracks.append(tr)
                    by_id[tid] = tr
                    mood_set.add(mood)

        with self._lock:
            self._tracks = tracks
            self._by_id = by_id
            self._moods = sorted(mood_set)
            self._version += 1
        self._audit.log_action(
            "music_scan",
            str(self._library_root),
            "allowed",
            f"tracks={len(tracks)} moods={len(self._moods)}",
        )
        return len(tracks)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def list_library(self, mood: str | None = None) -> dict[str, Any]:
        with self._lock:
            tracks = list(self._tracks)
            moods = list(self._moods)
        if mood and mood.lower() != "all":
            m_low = mood.lower()
            tracks = [t for t in tracks if t.mood == m_low]
        return {
            "enabled": self.enabled,
            "library_root": str(self._library_root),
            "moods": moods,
            "tracks": [t.to_dict() for t in tracks],
        }

    def match_mood(self, query: str) -> tuple[str | None, list[Track]]:
        """Return (resolved_mood, tracks) for a mood folder name or [moods] alias."""
        q = _norm(query)
        moods_cfg = self._cfg.get("moods", {})
        mapped = _norm(str(moods_cfg.get(q, q))) if q in moods_cfg else q

        with self._lock:
            tracks = list(self._tracks)
            moods = list(self._moods)

        for candidate in (q, mapped):
            if candidate in moods:
                matched = [t for t in tracks if t.mood == candidate]
                return candidate, matched
        # Partial match on mood folder names
        for m in moods:
            if q and (q in m or m in q):
                matched = [t for t in tracks if t.mood == m]
                return m, matched
        return None, []

    def match_track(self, query: str) -> Track | None:
        """Fuzzy-match a track title or filename inside the local library."""
        q = _norm(query)
        if not q:
            return None
        with self._lock:
            tracks = list(self._tracks)

        best: Track | None = None
        best_score = 0.0
        for t in tracks:
            for cand in (_norm(t.short_title), _norm(t.title)):
                if not cand:
                    continue
                if q == cand:
                    return t
                if cand.startswith(q) or q in cand:
                    score = 93.0 if cand == _norm(t.short_title) else 90.0
                else:
                    score = max(float(fuzz.WRatio(q, cand)), float(fuzz.token_set_ratio(q, cand)) * 0.95)
                if score > best_score:
                    best_score = score
                    best = t
        return best if best_score >= 62.0 else None

    def get_track_file(self, track_id: str) -> tuple[pathlib.Path, str]:
        """Validate and return (path, mime_type) for an indexed track_id."""
        with self._lock:
            tr = self._by_id.get(str(track_id).strip())
        if tr is None:
            raise PathAccessError("Unknown music track ID.")
        validated = self._guard.validate(tr.path, must_exist=True)
        mime = AUDIO_MIME_TYPES.get(validated.suffix.lower())
        if not mime:
            raise PathAccessError("Unsupported audio extension.")
        return validated, mime

