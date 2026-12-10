"""Local SQLite scheduler for alarms and countdown timers with offline chime & notification callbacks."""

from __future__ import annotations

import datetime
import pathlib
import sqlite3
import sys
import threading
import time
from typing import Any, Callable


def _play_chime(log_fn: Callable[[str], None] | None = None) -> None:
    """Play a gentle offline alert chime using Windows winsound."""
    try:
        import winsound

        for freq, dur in ((880, 140), (1046, 140), (1318, 240)):
            winsound.Beep(freq, dur)
            time.sleep(0.05)
    except Exception as exc:
        if log_fn is not None:
            log_fn(f"Chime playback failed: {exc}")


class SchedulerService:
    """Manages persistent alarms and timers in SQLite and fires alerts in a background thread."""

    def __init__(
        self,
        db_path: pathlib.Path,
        on_fire: Callable[[dict[str, Any]], None] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self._db_path = pathlib.Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._on_fire = on_fire or (lambda _: None)
        self._log_fn = log_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._summary_dirty = True
        self._cached_alarms: list[dict[str, Any]] = []
        self._cached_timers: list[dict[str, Any]] = []

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alarms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    time_hm TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    one_shot INTEGER NOT NULL DEFAULT 1,
                    last_fired_date TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS timers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    duration_sec INTEGER NOT NULL,
                    fire_ts REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    created_ts REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="aide-scheduler", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thr = self._thread
        if thr is not None and thr.is_alive() and thr is not threading.current_thread():
            thr.join(timeout=2.0)
        with self._lock:
            self._conn.close()

    # --- Alarms ---

    def add_alarm(self, time_hm: str, label: str = "Alarm", one_shot: bool = True) -> dict[str, Any]:
        """Create an alarm for HH:MM (24-hour format)."""
        parts = time_hm.strip().split(":")
        if len(parts) != 2:
            raise ValueError("Alarm time must be HH:MM (24-hour).")
        hh, mm = int(parts[0]), int(parts[1])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError("Alarm hour/minute out of range.")
        norm_hm = f"{hh:02d}:{mm:02d}"
        clean_label = (label or "Alarm").strip()[:80]
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO alarms (label, time_hm, enabled, one_shot, last_fired_date, created_ts)
                VALUES (?, ?, 1, ?, '', ?)
                """,
                (clean_label, norm_hm, 1 if one_shot else 0, now),
            )
            self._conn.commit()
            alarm_id = int(cur.lastrowid)
            self._summary_dirty = True
        return self.get_alarm(alarm_id)

    def get_alarm(self, alarm_id: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM alarms WHERE id = ?", (int(alarm_id),)).fetchone()
        if not row:
            raise ValueError("Alarm not found.")
        return dict(row)

    def list_alarms(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alarms ORDER BY time_hm ASC, id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def toggle_alarm(self, alarm_id: int, enabled: bool) -> dict[str, Any]:
        with self._lock:
            self._conn.execute(
                "UPDATE alarms SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, int(alarm_id)),
            )
            self._conn.commit()
            self._summary_dirty = True
        return self.get_alarm(alarm_id)

    def delete_alarm(self, alarm_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM alarms WHERE id = ?", (int(alarm_id),))
            self._conn.commit()
            self._summary_dirty = True
        return cur.rowcount > 0

    # --- Timers ---

    def add_timer(self, duration_sec: int, label: str = "Timer") -> dict[str, Any]:
        sec = int(duration_sec)
        if sec <= 0 or sec > 86400:
            raise ValueError("Timer duration must be between 1 second and 24 hours.")
        clean_label = (label or "Timer").strip()[:80]
        now = time.time()
        fire_ts = now + sec
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO timers (label, duration_sec, fire_ts, status, created_ts)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (clean_label, sec, fire_ts, now),
            )
            self._conn.commit()
            tid = int(cur.lastrowid)
            self._summary_dirty = True
        return self.get_timer(tid)

    def get_timer(self, timer_id: int) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM timers WHERE id = ?", (int(timer_id),)).fetchone()
        if not row:
            raise ValueError("Timer not found.")
        return self._format_timer(dict(row))

    def _format_timer(self, d: dict[str, Any]) -> dict[str, Any]:
        rem = max(0, int(round(d["fire_ts"] - time.time()))) if d["status"] == "running" else 0
        d["remaining_sec"] = rem
        return d

    def list_timers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM timers WHERE status = 'running' ORDER BY fire_ts ASC"
            ).fetchall()
        return [self._format_timer(dict(r)) for r in rows]

    def cancel_timer(self, timer_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM timers WHERE id = ?", (int(timer_id),))
            self._conn.commit()
            self._summary_dirty = True
        return cur.rowcount > 0

    def cancel_all_timers(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM timers WHERE status = 'running'")
            self._conn.commit()
            self._summary_dirty = True
        return int(cur.rowcount)

    # --- Summary & Ticker ---

    def next_summary(self) -> dict[str, Any]:
        """Return next upcoming alarm or running timer for Home UI without polling SQLite when clean."""
        with self._lock:
            dirty = self._summary_dirty
            timers_raw = list(self._cached_timers)
            alarms_raw = list(self._cached_alarms)
        if dirty:
            timers_raw = self.list_timers()
            alarms_raw = [a for a in self.list_alarms() if a["enabled"]]
            with self._lock:
                self._cached_timers = list(timers_raw)
                self._cached_alarms = list(alarms_raw)
                self._summary_dirty = False

        now = datetime.datetime.now()
        if timers_raw:
            t = timers_raw[0]
            rem_sec = max(0, int(round(float(t["fire_ts"]) - time.time())))
            mins, secs = divmod(rem_sec, 60)
            hrs, mins = divmod(mins, 60)
            rem_str = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"
            return {
                "kind": "timer",
                "title": f"{t['label']} in {rem_str}",
                "sub": f"Timer ({t['duration_sec']}s)",
            }

        alarms = alarms_raw
        if not alarms:
            return {"kind": "none", "title": "None scheduled", "sub": "No active alarms or timers."}

        best_dt: datetime.datetime | None = None
        best_alarm: dict[str, Any] | None = None
        for a in alarms:
            hh, mm = map(int, a["time_hm"].split(":"))
            cand = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if cand <= now:
                cand += datetime.timedelta(days=1)
            if best_dt is None or cand < best_dt:
                best_dt = cand
                best_alarm = a

        assert best_alarm is not None and best_dt is not None
        day_label = "Today" if best_dt.date() == now.date() else "Tomorrow"
        t_label = best_dt.strftime("%I:%M %p").lstrip("0")
        return {
            "kind": "alarm",
            "title": f"{t_label} ({day_label})",
            "sub": best_alarm["label"],
        }

    def check_due(self) -> list[dict[str, Any]]:
        """Check for any due alarms or timers once and mark them fired. Useful for tests and loop."""
        now_dt = datetime.datetime.now()
        now_ts = time.time()
        today = now_dt.strftime("%Y-%m-%d")
        hm = now_dt.strftime("%H:%M")
        fired: list[dict[str, Any]] = []

        with self._lock:
            due_alarms = self._conn.execute(
                """
                SELECT * FROM alarms
                WHERE enabled = 1 AND time_hm = ? AND last_fired_date != ?
                """,
                (hm, today),
            ).fetchall()
            for row in due_alarms:
                aid = row["id"]
                if row["one_shot"]:
                    self._conn.execute(
                        "UPDATE alarms SET enabled = 0, last_fired_date = ? WHERE id = ?",
                        (today, aid),
                    )
                else:
                    self._conn.execute(
                        "UPDATE alarms SET last_fired_date = ? WHERE id = ?",
                        (today, aid),
                    )
                fired.append(
                    {
                        "kind": "alarm",
                        "id": aid,
                        "label": row["label"],
                        "time_hm": row["time_hm"],
                    }
                )

            due_timers = self._conn.execute(
                """
                SELECT * FROM timers
                WHERE status = 'running' AND fire_ts <= ?
                """,
                (now_ts,),
            ).fetchall()
            for row in due_timers:
                self._conn.execute(
                    "UPDATE timers SET status = 'fired' WHERE id = ?",
                    (row["id"],),
                )
                fired.append(
                    {
                        "kind": "timer",
                        "id": row["id"],
                        "label": row["label"],
                        "duration_sec": row["duration_sec"],
                    }
                )
            if fired:
                self._conn.commit()
                self._summary_dirty = True

        for alert in fired:
            threading.Thread(target=_play_chime, args=(self._log_error,), daemon=True).start()
            try:
                self._on_fire(alert)
            except Exception as exc:
                self._log_error(f"Alert callback failed for {alert.get('id')}: {exc}")
        return fired

    def _log_error(self, msg: str) -> None:
        """Route scheduler errors to injected audit logger or stderr without raising."""
        if self._log_fn is not None:
            try:
                self._log_fn(msg)
                return
            except Exception as exc:
                sys.stderr.write(f"[SCHED] log_fn failed ({exc}): {msg}\n")
                return
        sys.stderr.write(f"[SCHED] {msg}\n")

    def _run_loop(self) -> None:
        while not self._stop_event.wait(0.5):
            try:
                self.check_due()
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._log_error(f"Scheduler poll error: {exc}")

