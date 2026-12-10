"""Local SQLite calendar store with pure-Python .ics import/export (RFC 5545 subset)."""

from __future__ import annotations

import datetime
import pathlib
import sqlite3
import threading
import time
import uuid
from typing import Any


def _escape_ics(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _unescape_ics(text: str) -> str:
    return (
        text.replace("\\n", "\n")
        .replace("\\N", "\n")
        .replace("\\,", ",")
        .replace("\\;", ";")
        .replace("\\\\", "\\")
    )


def _parse_ics_dt(raw: str) -> tuple[str, bool]:
    """Parse basic ICS DTSTART/DTEND into ISO-8601 local string and all_day flag."""
    val = raw.strip()
    if len(val) == 8 and val.isdigit():
        dt = datetime.datetime.strptime(val, "%Y%m%d")
        return dt.strftime("%Y-%m-%dT00:00"), True
    # Strip trailing Z (UTC) -> convert to local naive ISO for display consistency
    if val.endswith("Z") and len(val) >= 16:
        dt = datetime.datetime.strptime(val[:15], "%Y%m%dT%H%M%S").replace(
            tzinfo=datetime.timezone.utc
        )
        local_dt = dt.astimezone().replace(tzinfo=None)
        return local_dt.strftime("%Y-%m-%dT%H:%M"), False
    if "T" in val and len(val) >= 15:
        dt = datetime.datetime.strptime(val[:15], "%Y%m%dT%H%M%S")
        return dt.strftime("%Y-%m-%dT%H:%M"), False
    raise ValueError(f"Unsupported ICS datetime: {raw}")


def _to_ics_dt(iso_str: str, all_day: bool = False) -> str:
    dt = datetime.datetime.fromisoformat(iso_str)
    if all_day:
        return dt.strftime("%Y%m%d")
    return dt.strftime("%Y%m%dT%H%M%S")


class CalendarStore:
    """Thread-safe local calendar backed by SQLite."""

    def __init__(self, db_path: pathlib.Path) -> None:
        self._db_path = pathlib.Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._summary_dirty = True
        self._cached_upcoming: list[dict[str, Any]] = []
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calendar_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    uid TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    start_iso TEXT NOT NULL,
                    end_iso TEXT NOT NULL,
                    location TEXT NOT NULL DEFAULT '',
                    notes TEXT NOT NULL DEFAULT '',
                    all_day INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cal_start ON calendar_events(start_iso ASC)"
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def add_event(
        self,
        title: str,
        start_iso: str,
        end_iso: str | None = None,
        location: str = "",
        notes: str = "",
        all_day: bool = False,
        uid: str | None = None,
    ) -> dict[str, Any]:
        clean_title = (title or "").strip()[:160]
        if not clean_title:
            raise ValueError("Event title is required.")
        start_dt = datetime.datetime.fromisoformat(start_iso.strip())
        if end_iso and end_iso.strip():
            end_dt = datetime.datetime.fromisoformat(end_iso.strip())
        else:
            end_dt = start_dt + datetime.timedelta(hours=1)
        if end_dt < start_dt:
            end_dt = start_dt

        ev_uid = (uid or f"aide-{uuid.uuid4().hex}@local").strip()[:160]
        s_iso = start_dt.strftime("%Y-%m-%dT%H:%M")
        e_iso = end_dt.strftime("%Y-%m-%dT%H:%M")
        now = time.time()

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO calendar_events (uid, title, start_iso, end_iso, location, notes, all_day, created_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(uid) DO UPDATE SET
                    title=excluded.title,
                    start_iso=excluded.start_iso,
                    end_iso=excluded.end_iso,
                    location=excluded.location,
                    notes=excluded.notes,
                    all_day=excluded.all_day
                """,
                (
                    ev_uid,
                    clean_title,
                    s_iso,
                    e_iso,
                    (location or "").strip()[:160],
                    (notes or "").strip()[:500],
                    1 if all_day else 0,
                    now,
                ),
            )
            self._conn.commit()
            self._summary_dirty = True
            row = self._conn.execute(
                "SELECT * FROM calendar_events WHERE uid = ?", (ev_uid,)
            ).fetchone()
            assert row is not None
            return dict(row)

    def list_events(self, include_past: bool = True, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            if include_past:
                rows = self._conn.execute(
                    "SELECT * FROM calendar_events ORDER BY start_iso ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                now_iso = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M")
                rows = self._conn.execute(
                    "SELECT * FROM calendar_events WHERE end_iso >= ? ORDER BY start_iso ASC LIMIT ?",
                    (now_iso, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def delete_event(self, event_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM calendar_events WHERE id = ?", (int(event_id),))
            self._conn.commit()
            self._summary_dirty = True
        return cur.rowcount > 0

    def next_event_summary(self) -> dict[str, Any]:
        now_iso = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M")
        with self._lock:
            dirty = self._summary_dirty
            upcoming = list(self._cached_upcoming)
        if not dirty and upcoming and upcoming[0]["end_iso"] < now_iso:
            dirty = True
        if dirty:
            upcoming = self.list_events(include_past=False, limit=3)
            with self._lock:
                self._cached_upcoming = list(upcoming)
                self._summary_dirty = False
        if not upcoming:
            return {"title": "No upcoming events", "sub": "Local calendar is clear.", "count": 0}
        ev = upcoming[0]
        dt = datetime.datetime.fromisoformat(ev["start_iso"])
        when = dt.strftime("%a %b %d • %I:%M %p").replace(" 0", " ")
        return {
            "title": ev["title"],
            "sub": f"{when}" + (f" • {ev['location']}" if ev["location"] else ""),
            "count": len(upcoming),
        }

    def import_ics_text(self, ics_text: str) -> int:
        """Parse VEVENT blocks from RFC 5545 text and upsert them into SQLite."""
        # Unfold RFC 5545 folded lines (CRLF + space/tab)
        unfolded = ics_text.replace("\r\n ", "").replace("\r\n\t", "").replace("\n ", "").replace("\n\t", "")
        lines = unfolded.splitlines()

        imported = 0
        in_event = False
        cur: dict[str, str] = {}

        for raw_line in lines:
            line = raw_line.strip()
            if line == "BEGIN:VEVENT":
                in_event = True
                cur = {}
                continue
            if line == "END:VEVENT":
                in_event = False
                title = _unescape_ics(cur.get("SUMMARY", "Untitled Event"))
                dtstart_raw = cur.get("DTSTART")
                if dtstart_raw:
                    try:
                        s_iso, all_day = _parse_ics_dt(dtstart_raw)
                        dtend_raw = cur.get("DTEND")
                        e_iso = _parse_ics_dt(dtend_raw)[0] if dtend_raw else None
                        self.add_event(
                            title=title,
                            start_iso=s_iso,
                            end_iso=e_iso,
                            location=_unescape_ics(cur.get("LOCATION", "")),
                            notes=_unescape_ics(cur.get("DESCRIPTION", "")),
                            all_day=all_day,
                            uid=cur.get("UID"),
                        )
                        imported += 1
                    except Exception:
                        pass
                cur = {}
                continue

            if in_event and ":" in line:
                key_part, val = line.split(":", 1)
                prop_name = key_part.split(";", 1)[0].upper()
                cur[prop_name] = val

        return imported

    def export_ics_text(self) -> str:
        """Serialize all local calendar events into RFC 5545 .ics text."""
        events = self.list_events(include_past=True, limit=500)
        out = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//AIDE//Local Calendar//EN",
            "CALSCALE:GREGORIAN",
        ]
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for ev in events:
            all_day = bool(ev.get("all_day"))
            out.append("BEGIN:VEVENT")
            out.append(f"UID:{ev['uid']}")
            out.append(f"DTSTAMP:{stamp}")
            if all_day:
                out.append(f"DTSTART;VALUE=DATE:{_to_ics_dt(ev['start_iso'], True)}")
                out.append(f"DTEND;VALUE=DATE:{_to_ics_dt(ev['end_iso'], True)}")
            else:
                out.append(f"DTSTART:{_to_ics_dt(ev['start_iso'], False)}")
                out.append(f"DTEND:{_to_ics_dt(ev['end_iso'], False)}")
            out.append(f"SUMMARY:{_escape_ics(ev['title'])}")
            if ev.get("location"):
                out.append(f"LOCATION:{_escape_ics(ev['location'])}")
            if ev.get("notes"):
                out.append(f"DESCRIPTION:{_escape_ics(ev['notes'])}")
            out.append("END:VEVENT")
        out.append("END:VCALENDAR")
        return "\r\n".join(out) + "\r\n"

