from datetime import datetime, timedelta, timezone

from ris_edge.state_machine import StateConfig, TableState, TableStateMachine

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def make(**kw) -> TableStateMachine:
    return TableStateMachine("T4", "loc_001", StateConfig(**kw))


def feed(sm, start, end, count, step=1.0):
    events, t = [], start
    while t <= end:
        events += sm.update(at(t), count)
        t += step
    return events


def test_seats_after_confirm_time():
    sm = make()
    events = feed(sm, 0, 9, 2)
    assert events == [] and sm.state == TableState.VACANT
    events = sm.update(at(10), 2)
    assert [e.type for e in events] == ["table_seated"]
    assert events[0].payload["people_count"] == 2
    assert sm.state == TableState.OCCUPIED


def test_brief_presence_does_not_seat():
    sm = make()
    feed(sm, 0, 5, 1)
    feed(sm, 6, 20, 0)
    assert sm.state == TableState.VACANT


def test_presence_flicker_resets_timer():
    sm = make()
    feed(sm, 0, 8, 1)
    sm.update(at(9), 0)  # one missed frame
    assert feed(sm, 10, 18, 1) == []  # timer restarted at 10
    assert [e.type for e in sm.update(at(20), 1)] == ["table_seated"]


def test_vacates_after_leave_time_without_cleaning():
    sm = make()
    feed(sm, 0, 10, 1)
    assert sm.state == TableState.OCCUPIED
    assert feed(sm, 11, 69, 0) == []
    events = sm.update(at(71), 0)
    assert [e.type for e in events] == ["table_vacated"]
    assert sm.state == TableState.VACANT


def test_short_absence_keeps_occupied():
    sm = make()
    feed(sm, 0, 10, 1)
    feed(sm, 11, 40, 0)
    feed(sm, 41, 45, 1)  # diner returns
    assert feed(sm, 46, 100, 1) == []
    assert sm.state == TableState.OCCUPIED


def test_cleaning_flow():
    sm = make(cleaning_enabled=True)
    feed(sm, 0, 10, 1)
    events = feed(sm, 11, 80, 0)
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert sm.state == TableState.NEEDS_CLEANING
    assert sm.update(at(90), 1) == []  # stays until cleaned
    assert [e.type for e in sm.mark_clean(at(100))] == ["table_cleaned"]
    assert sm.state == TableState.VACANT


def test_event_dict_matches_srs_shape():
    sm = make()
    events = feed(sm, 0, 10, 3)
    d = events[0].to_dict()
    assert set(d) == {"event_id", "type", "location_id", "table_id", "timestamp", "payload"}
    assert d["timestamp"] == "2026-12-01T12:00:10Z"


def test_vacated_reports_occupied_duration():
    sm = make()
    feed(sm, 0, 40, 1)             # seated at 10, last seen at 40
    events = feed(sm, 41, 101, 0)  # absent from 41, vacated at 101
    assert [e.type for e in events] == ["table_vacated"]
    assert events[0].payload == {"occupied_s": 31.0}


def test_reset_pending_stops_leave_timer_spanning_a_gap():
    sm = make()
    feed(sm, 0, 40, 1)            # seated at 10, occupied
    sm.update(at(41), 0)          # absence timer starts at 41
    sm.reset_pending()            # camera outage
    assert sm.update(at(200), 0) == []   # timer restarts at 200, not 41
    assert sm.state == TableState.OCCUPIED
    assert [e.type for e in sm.update(at(260), 0)] == ["table_vacated"]


def test_reset_pending_stops_seat_timer_spanning_a_gap():
    sm = make()
    feed(sm, 0, 5, 1)             # presence timer started at 0
    sm.reset_pending()
    assert sm.update(at(100), 1) == []   # would have seated if the timer survived
    assert sm.state == TableState.VACANT


def test_events_independent_of_wall_clock_pacing():
    """The state machine accepts `now` as a parameter and must never read the
    real clock internally.  Feeding the same logical detection sequence at two
    very different wall-clock speeds must produce identical events with
    identical timestamps.

    Scenario (video-time seconds):
      0–9   : 1 person present  → no event yet (seat_confirm_s=10)
      10    : 1 person present  → table_seated at vt=10
      11–70 : 0 people          → no event yet (leave_confirm_s=60)
      71    : 0 people          → table_vacated (absent since vt=11, exactly 60 s elapsed)
    """
    import time

    video_times_counts = (
        [(t, 1) for t in range(0, 11)]    # 0..10 inclusive, person present
        + [(t, 0) for t in range(11, 72)] # 11..71, person absent; vacated fires at 71
    )

    def run_sequence(wall_delay_between_frames: float):
        """Run the sequence with an artificial wall-clock delay between frames."""
        sm = make(seat_confirm_s=10, leave_confirm_s=60)
        collected = []
        for vt, count in video_times_counts:
            evts = sm.update(at(vt), count)
            collected.extend(evts)
            if wall_delay_between_frames:
                time.sleep(wall_delay_between_frames)
        return collected

    # Fast path: no sleep between frames (simulates file-mode faster-than-realtime)
    fast_events = run_sequence(0)

    # Slow path: 10 ms between frames (simulates RTSP where processing takes time)
    # With 91 frames × 10 ms = ~0.9 s extra wall time, completely different from
    # the logical video timestamps.
    slow_events = run_sequence(0.010)

    # Both runs must produce exactly the same events
    assert len(fast_events) == 2, f"expected 2 events, got {len(fast_events)}"
    assert len(slow_events) == 2, f"expected 2 events, got {len(slow_events)}"

    fast_types = [e.type for e in fast_events]
    slow_types = [e.type for e in slow_events]
    assert fast_types == ["table_seated", "table_vacated"], fast_types
    assert slow_types == fast_types

    # Timestamps must match the logical video times, not wall time
    assert fast_events[0].timestamp == at(10)   # seated when confirm completes at vt=10
    # Absent from vt=11, leave_confirm_s=60 → vacated at vt=71
    assert fast_events[1].timestamp == at(71)
    assert slow_events[0].timestamp == fast_events[0].timestamp
    assert slow_events[1].timestamp == fast_events[1].timestamp

    # Payload must also be identical
    assert fast_events[0].payload == slow_events[0].payload
    assert fast_events[1].payload == slow_events[1].payload
