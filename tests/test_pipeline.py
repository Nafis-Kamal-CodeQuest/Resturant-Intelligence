import json
from datetime import datetime, timedelta, timezone

from ris_edge.event_log import JsonlEventLog
from ris_edge.pipeline import TablePipeline
from ris_edge.state_machine import StateConfig
from ris_edge.zones import TableZone

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
A = [(0, 0), (10, 0), (10, 10), (0, 10)]
B = [(20, 0), (30, 0), (30, 10), (20, 10)]


def at(s):
    return T0 + timedelta(seconds=s)


def make():
    zones = [TableZone("T1", A), TableZone("T2", B)]
    return TablePipeline(zones, "loc_001", StateConfig(seat_confirm_s=3, leave_confirm_s=5))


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