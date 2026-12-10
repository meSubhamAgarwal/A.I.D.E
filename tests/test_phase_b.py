"""Phase B verification tests: Scheduler (alarms/timers), Calendar (.ics round-trip), PathGuard export, and Brain."""

from __future__ import annotations

import datetime
import pathlib
import tempfile
import time

import pytest

from aide import config
from aide.brain import Brain
from aide.security.audit import AuditLogger
from aide.security.path_safety import PathAccessError, PathGuard
from aide.services.app_index import AppIndex
from aide.services.calendar_store import CalendarStore
from aide.services.scheduler import SchedulerService
from aide.services.system_actions import SystemActions


@pytest.fixture()
def safe_sandbox() -> pathlib.Path:
    with tempfile.TemporaryDirectory(dir=pathlib.Path.home(), prefix="aide_test_b_") as td:
        yield pathlib.Path(td)


def test_scheduler_alarms_and_timers(safe_sandbox: pathlib.Path) -> None:
    fired_events: list[dict] = []
    db = safe_sandbox / "aide.db"
    sched = SchedulerService(db, on_fire=lambda ev: fired_events.append(ev))
    try:
        # Alarm CRUD
        alarm = sched.add_alarm("23:59", label="Night Check", one_shot=True)
        assert alarm["time_hm"] == "23:59"
        assert len(sched.list_alarms()) == 1
        sched.toggle_alarm(alarm["id"], False)
        assert sched.get_alarm(alarm["id"])["enabled"] == 0
        sched.toggle_alarm(alarm["id"], True)

        # Short timer firing via check_due
        timer = sched.add_timer(1, label="Tea")
        assert len(sched.list_timers()) == 1
        summary = sched.next_summary()
        assert summary["kind"] == "timer"

        time.sleep(1.15)
        due = sched.check_due()
        assert len(due) == 1
        assert due[0]["kind"] == "timer"
        assert due[0]["label"] == "Tea"
        assert len(fired_events) == 1
        assert len(sched.list_timers()) == 0

        assert sched.delete_alarm(alarm["id"]) is True
    finally:
        sched.stop()


def test_calendar_ics_roundtrip_and_path_safety(safe_sandbox: pathlib.Path) -> None:
    db = safe_sandbox / "cal.db"
    docs = safe_sandbox / "Docs"
    docs.mkdir()
    audit = AuditLogger(db)
    guard = PathGuard([docs], audit=audit)
    cal = CalendarStore(db)
    try:
        ev = cal.add_event(
            title="Project, Review",
            start_iso="2026-12-20T14:30",
            end_iso="2026-12-20T15:30",
            location="Home Office",
            notes="Line 1\nLine 2",
        )
        assert ev["title"] == "Project, Review"
        ics = cal.export_ics_text()
        assert "BEGIN:VCALENDAR" in ics
        assert "SUMMARY:Project\\, Review" in ics

        # Write safe .ics inside allowed_roots
        out_path = guard.write_ics_safe(docs / "my_cal.ics", ics)
        assert out_path.is_file()

        # Refuse non-.ics or outside-root writes
        with pytest.raises(PathAccessError):
            guard.write_ics_safe(docs / "bad.txt", ics)
        with pytest.raises(PathAccessError):
            guard.write_ics_safe(safe_sandbox / "outside.ics", ics)

        # Re-import into a fresh CalendarStore
        cal2 = CalendarStore(safe_sandbox / "cal2.db")
        try:
            read_back, _ = guard.read_text_safe(out_path)
            imported = cal2.import_ics_text(read_back)
            assert imported == 1
            events2 = cal2.list_events()
            assert len(events2) == 1
            assert events2[0]["title"] == "Project, Review"
            assert events2[0]["location"] == "Home Office"
        finally:
            cal2.close()
    finally:
        cal.close()
        audit.close()


def test_brain_phase_b_intents_and_gcal_confirmation(safe_sandbox: pathlib.Path) -> None:
    cfg = config.load()
    cfg.setdefault("security", {})["offline_mode"] = True
    db = safe_sandbox / "aide.db"
    docs = safe_sandbox / "Docs"
    docs.mkdir()
    audit = AuditLogger(db)
    guard = PathGuard([docs], audit=audit)
    app_index = AppIndex(cfg, audit)
    actions = SystemActions(app_index, guard, audit)
    sched = SchedulerService(db)
    cal = CalendarStore(db)
    nav_calls: list[str] = []
    confirm_calls: list[tuple[str, str]] = []

    brain = Brain(
        cfg=cfg,
        actions=actions,
        audit=audit,
        scheduler=sched,
        calendar=cal,
        on_ui_navigate=lambda v: nav_calls.append(v),
        on_confirm_external=lambda k, t: confirm_calls.append((k, t)),
    )
    try:
        r1 = brain.handle("set timer for 2 minutes called coffee")
        assert "Coffee" in r1
        assert len(sched.list_timers()) == 1

        r2 = brain.handle("set alarm for 7:30 am called morning")
        assert "07:30" in r2
        assert len(sched.list_alarms()) == 1

        tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
        r3 = brain.handle(f"add event Dentist on {tomorrow} at 3 pm")
        assert "Dentist" in r3
        assert len(cal.list_events()) == 1

        r4 = brain.handle("show my calendar")
        assert "Dentist" in r4
        assert nav_calls[-1] == "calendar"

        # Google Calendar blocked while offline_mode is true
        r5 = brain.handle("open google calendar")
        assert "offline mode" in r5.lower()
        assert len(confirm_calls) == 0

        # When offline_mode is false, it still asks confirmation instead of auto-launching
        cfg["security"]["offline_mode"] = False
        brain.update_config(cfg)
        r6 = brain.handle("open google calendar")
        assert "confirm" in r6.lower()
        assert confirm_calls == [("open_google_calendar", "https://calendar.google.com")]
    finally:
        sched.stop()
        cal.close()
        audit.close()

