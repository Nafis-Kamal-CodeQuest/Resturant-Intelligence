import json
from datetime import datetime, timedelta, timezone

import pytest

from ris_edge.event_log import JsonlEventLog
from ris_edge.pipeline import TablePipeline
from ris_edge.state_machine import StateConfig
from ris_edge.zones import TableZone

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
A = [(0, 0), (10, 0), (10, 10), (0, 10)]
B = [(20, 0), (30, 0), (30, 10), (20, 10)]


def at(s):
    return T0 + timedelta(seconds=s)


def make(cleaning_enabled=False, **kw):
    zones = [TableZone("T1", A), TableZone("T2", B)]
    return TablePipeline(
        zones, "loc_001",
        StateConfig(seat_confirm_s=3, leave_confirm_s=5,
                    cleaning_enabled=cleaning_enabled, **kw),
    )


# ---------------------------------------------------------------------------
# Phase 1: existing behaviour (cleaning_enabled=False throughout)
# ---------------------------------------------------------------------------

def test_only_the_table_with_people_is_seated():
    pl = make()
    events = []
    for s in range(0, 4):
        events += pl.process(at(s), [(5, 5)])
    assert [(e.table_id, e.type) for e in events] == [("T1", "table_seated")]
    assert pl.states() == {"T1": "occupied", "T2": "vacant"}


def test_people_outside_all_zones_change_nothing():
    pl = make()
    for s in range(0, 20):
        assert pl.process(at(s), [(100, 100)]) == []


def test_two_tables_independent():
    pl = make()
    events = []
    for s in range(0, 4):
        events += pl.process(at(s), [(5, 5), (25, 5)])
    assert sorted(e.table_id for e in events) == ["T1", "T2"]


def test_jsonl_log_roundtrip(tmp_path):
    pl = make()
    events = []
    for s in range(0, 4):
        events += pl.process(at(s), [(5, 5)])
    log = JsonlEventLog(tmp_path / "sub" / "events.jsonl")
    log.append(events)
    log.append([])  # no-op
    lines = (tmp_path / "sub" / "events.jsonl").read_text().splitlines()
    assert len(lines) == 1
    d = json.loads(lines[0])
    assert d["type"] == "table_seated" and d["table_id"] == "T1"


def test_status_reports_state_and_time():
    pl = make()
    for s in range(0, 4):
        pl.process(at(s), [(5, 5)])    # T1 seated at 3
    st = pl.status(at(10))
    assert st["T1"] == ("occupied", 7.0)
    assert st["T2"] == ("vacant", 10.0)


def test_reset_pending_applies_to_all_tables():
    pl = make()
    for s in range(0, 3):
        pl.process(at(s), [(5, 5), (25, 5)])   # seat timers running, not yet confirmed
    pl.reset_pending()
    assert pl.process(at(100), [(5, 5), (25, 5)]) == []
    assert pl.states() == {"T1": "vacant", "T2": "vacant"}


# ---------------------------------------------------------------------------
# Phase 2: clean_observations routing
# ---------------------------------------------------------------------------

def _seat_and_vacate(pl, seat_end=3, leave_end=9):
    """Helper: seat T1, then run absence until leave confirm fires (enter pending)."""
    for s in range(0, seat_end + 1):
        pl.process(at(s), [(5, 5)])       # T1 seated at seat_confirm_s=3
    for s in range(seat_end + 1, leave_end + 1):
        pl.process(at(s), [(100, 100)])   # nobody in zone


def test_wants_observations_empty_before_pending():
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=8)   # leave_confirm_s=5; pending at t=9
    assert pl.wants_observations() == {}


def test_wants_observations_reports_pending_table():
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)   # pending starts at t=9
    pl.process(at(9), [(100, 100)])                  # frame that enters pending
    assert pl.wants_observations() == {"T1": True}
    assert pl.states()["T1"] == "occupied"           # still OCCUPIED publicly


def test_clean_observations_routing_reaches_machine():
    """clean_observations passed to process() must reach the right machine."""
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)
    pl.process(at(9), [(100, 100)])   # enter pending

    # Two consecutive clean observations resolve to VACANT.
    pl.process(at(10), [(100, 100)], {"T1": True})
    events = pl.process(at(11), [(100, 100)], {"T1": True})
    assert [e.type for e in events] == ["table_vacated", "table_cleaned"]
    assert pl.states()["T1"] == "vacant"


def test_observation_ignored_when_not_pending():
    """Passing clean_observations for a non-pending table must have no effect."""
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    # T1 is VACANT; observations should be silently ignored.
    events = pl.process(at(0), [(100, 100)], {"T1": True, "T2": False})
    assert events == []
    assert pl.states() == {"T1": "vacant", "T2": "vacant"}


def test_missing_table_id_in_observations_treated_as_none():
    """If a pending table has no entry in clean_observations, treat as None (no effect)."""
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)
    pl.process(at(9), [(100, 100)])   # enter pending

    # Pass an empty dict — T1 is pending but has no entry.
    events = pl.process(at(10), [(100, 100)], {})
    assert events == []   # streak stays at 0, no resolution
    assert pl.wants_observations() == {"T1": True}


def test_not_clean_observations_route_to_needs_cleaning():
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)
    pl.process(at(9), [(100, 100)])
    pl.process(at(10), [(100, 100)], {"T1": False})
    events = pl.process(at(11), [(100, 100)], {"T1": False})
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert pl.states()["T1"] == "needs_cleaning"


def test_wants_observations_clears_after_resolution():
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)
    pl.process(at(9), [(100, 100)])
    pl.process(at(10), [(100, 100)], {"T1": True})
    pl.process(at(11), [(100, 100)], {"T1": True})   # resolved -> VACANT
    assert pl.wants_observations() == {}


def test_process_no_observations_arg_still_works():
    """Calling process() without clean_observations must not raise."""
    pl = make(cleaning_enabled=True, clean_confirm_n=2, classify_timeout_s=20)
    _seat_and_vacate(pl, seat_end=3, leave_end=9)
    pl.process(at(9), [(100, 100)])   # enter pending
    # No observations arg — same as passing None / empty dict.
    events = pl.process(at(10), [(100, 100)])
    assert events == []
    assert pl.wants_observations() == {"T1": True}
