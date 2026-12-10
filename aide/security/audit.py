"""Local SQLite audit logger for all AIDE actions and network connection attempts."""

from __future__ import annotations

import datetime
import pathlib
import sqlite3
import threading
import time
from typing import Any


class AuditLogger:
    """Thread-safe local audit log backed by SQLite."""

    def __init__(self, db_path: pathlib.Path) -> None:
        self._db_path = pathlib.Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    category TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT NOT NULL,
                    status TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_events(ts DESC)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cloud_usage_daily (
                    day TEXT PRIMARY KEY,
                    count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.commit()

    def log(
        self,
        category: str,
        action: str,
        target: str,
        status: str,
        details: str = "",
    ) -> None:
        """Record an action or network event without raising to callers."""
        ts = time.time()
        safe_details = str(details)[:500]
        safe_target = str(target)[:300]
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events (ts, category, action, target, status, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, category[:40], action[:80], safe_target, status[:32], safe_details),
            )
            self._conn.commit()

    def log_action(self, action: str, target: str, status: str, details: str = "") -> None:
        """Log a local action (app launch, file access, command, etc.)."""
        self.log("action", action, target, status, details)

    def log_network(self, host: str, port: int, status: str, details: str = "") -> None:
        """Log an outbound or loopback connection attempt."""
        self.log("network", "connect", f"{host}:{port}", status, details)

    def recent(self, limit: int = 100, category: str | None = None) -> list[dict[str, Any]]:
        """Return recent audit events newest-first."""
        limit = max(1, min(int(limit), 500))
        with self._lock:
            if category in ("action", "network"):
                rows = self._conn.execute(
                    """
                    SELECT id, ts, category, action, target, status, details
                    FROM audit_events
                    WHERE category = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (category, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, ts, category, action, target, status, details
                    FROM audit_events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def summary_counts(self) -> dict[str, int]:
        """Return counts of allowed vs blocked events for the Security dashboard."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
            blocked_net = self._conn.execute(
                "SELECT COUNT(*) FROM audit_events WHERE category='network' AND status='blocked'"
            ).fetchone()[0]
            blocked_act = self._conn.execute(
                "SELECT COUNT(*) FROM audit_events WHERE category='action' AND status='blocked'"
            ).fetchone()[0]
        return {
            "total": int(total),
            "blocked_network": int(blocked_net),
            "blocked_actions": int(blocked_act),
        }

    def get_cloud_daily_count(self, day: str | None = None) -> int:
        """Return today's cloud request count (zero message content stored)."""
        day_key = day or datetime.date.today().isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT count FROM cloud_usage_daily WHERE day = ?",
                (day_key,),
            ).fetchone()
        return int(row[0]) if row else 0

    def try_consume_cloud_quota(self, daily_cap: int, day: str | None = None) -> tuple[bool, int]:
        """Atomically check daily cap and increment count if allowed. Returns (allowed, count)."""
        cap = max(0, int(daily_cap))
        day_key = day or datetime.date.today().isoformat()
        with self._lock:
            row = self._conn.execute(
                "SELECT count FROM cloud_usage_daily WHERE day = ?",
                (day_key,),
            ).fetchone()
            cur = int(row[0]) if row else 0
            if cur >= cap:
                return False, cur
            new_count = cur + 1
            self._conn.execute(
                """
                INSERT INTO cloud_usage_daily (day, count)
                VALUES (?, ?)
                ON CONFLICT(day) DO UPDATE SET count = excluded.count
                """,
                (day_key, new_count),
            )
            self._conn.commit()
            return True, new_count

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()

