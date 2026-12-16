from datetime import datetime, timedelta, timezone

import pytest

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


def feed_obs(sm, start, end, count, obs, step=1.0):
    """Feed frames with a fixed clean_observation value."""
    events, t = [], start
    while t <= end:
        events += sm.update(at(t), count, obs)
        t += step
    return events


# ---------------------------------------------------------------------------
# Phase 1: seating (unchanged behaviour)
# ---------------------------------------------------------------------------

def test_seats_after_confirm_time():
    sm = make(cleaning_enabled=False)
    events = feed(sm, 0, 9, 2)
    assert events == [] and sm.state == TableState.VACANT
    events = sm.update(at(10), 2)
    assert [e.type for e in events] == ["table_seated"]
    assert events[0].payload["people_count"] == 2
    assert events[0].payload["source"] == "auto"
    assert sm.state == TableState.OCCUPIED


def test_seated_payload_includes_occurred_at():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 9, 1)
    events = sm.update(at(10), 1)
    assert events[0].payload["occurred_at"] == at(0).isoformat()


def test_brief_presence_does_not_seat():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 5, 1)
    feed(sm, 6, 20, 0)
    assert sm.state == TableState.VACANT


def test_presence_flicker_resets_timer():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 8, 1)
    sm.update(at(9), 0)  # one missed frame
    assert feed(sm, 10, 18, 1) == []  # timer restarted at 10
    assert [e.type for e in sm.update(at(20), 1)] == ["table_seated"]


# ---------------------------------------------------------------------------
# Phase 1: vacating with cleaning_enabled=False
# Now goes to NEEDS_CLEANING (not VACANT) — A1 confirmed.
# ---------------------------------------------------------------------------

def test_vacates_after_leave_time_without_cleaning():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    assert sm.state == TableState.OCCUPIED
    assert feed(sm, 11, 69, 0) == []
    events = sm.update(at(71), 0)
    # A1: cleaning_enabled=False still goes to NEEDS_CLEANING, not VACANT.
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert sm.state == TableState.NEEDS_CLEANING


def test_vacated_payload_includes_occurred_at():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 40, 1)             # seated at 10, last seen at 40
    events = feed(sm, 41, 101, 0)  # absent from 41, vacated at 101
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    vp = events[0].payload
    assert vp["occupied_s"] == 31.0
    assert vp["occurred_at"] == at(41).isoformat()
    assert vp["source"] == "auto"


def test_short_absence_keeps_occupied():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 40, 0)
    feed(sm, 41, 45, 1)  # diner returns
    assert feed(sm, 46, 100, 1) == []
    assert sm.state == TableState.OCCUPIED


def test_event_dict_matches_srs_shape():
    sm = make(cleaning_enabled=False)
    events = feed(sm, 0, 10, 3)
    d = events[0].to_dict()
    assert set(d) == {"event_id", "type", "location_id", "table_id", "timestamp", "payload"}
    assert d["timestamp"] == "2026-12-01T12:00:10Z"


def test_reset_pending_stops_leave_timer_spanning_a_gap():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 40, 1)            # seated at 10, occupied
    sm.update(at(41), 0)          # absence timer starts at 41
    sm.reset_pending()            # camera outage
    assert sm.update(at(200), 0) == []   # timer restarts at 200, not 41
    assert sm.state == TableState.OCCUPIED
    events = sm.update(at(260), 0)
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]


def test_reset_pending_stops_seat_timer_spanning_a_gap():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 5, 1)             # presence timer started at 0
    sm.reset_pending()
    assert sm.update(at(100), 1) == []   # would have seated if the timer survived
    assert sm.state == TableState.VACANT


def test_events_independent_of_wall_clock_pacing():
    """State machine accepts `now` as a parameter and must never read the real clock.
    Two runs at different wall-clock speeds must produce identical events and timestamps."""
    import time

    video_times_counts = (
        [(t, 1) for t in range(0, 11)]
        + [(t, 0) for t in range(11, 72)]
    )

    def run_sequence(wall_delay: float):
        sm = make(seat_confirm_s=10, leave_confirm_s=60, cleaning_enabled=False)
        collected = []
        for vt, count in video_times_counts:
            evts = sm.update(at(vt), count)
            collected.extend(evts)
            if wall_delay:
                time.sleep(wall_delay)
        return collected

    fast_events = run_sequence(0)
    slow_events = run_sequence(0.010)

    assert len(fast_events) == 3   # table_seated, table_vacated, table_needs_cleaning
    assert len(slow_events) == 3

    fast_types = [e.type for e in fast_events]
    slow_types = [e.type for e in slow_events]
    assert fast_types == ["table_seated", "table_vacated", "table_needs_cleaning"], fast_types
    assert slow_types == fast_types

    assert fast_events[0].timestamp == at(10)
    assert fast_events[1].timestamp == at(71)
    assert fast_events[2].timestamp == at(71)
    assert slow_events[0].timestamp == fast_events[0].timestamp
    assert slow_events[1].timestamp == fast_events[1].timestamp
    assert slow_events[2].timestamp == fast_events[2].timestamp

    # Payloads must be identical (now includes occurred_at fields).
    assert fast_events[0].payload == slow_events[0].payload
    assert fast_events[1].payload == slow_events[1].payload
    assert fast_events[2].payload == slow_events[2].payload


# ---------------------------------------------------------------------------
# Phase 2: pending-verdict sub-state (cleaning_enabled=True)
# ---------------------------------------------------------------------------

def test_cleaning_enabled_does_not_vacate_immediately():
    """With cleaning_enabled=True the table stays OCCUPIED (pending) after leave confirm."""
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    # Feed absence up to leave_confirm_s (60 s) but not past it.
    events = feed(sm, 11, 70, 0)
    assert events == []
    assert sm.state == TableState.OCCUPIED


def test_pending_starts_after_leave_confirm():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    assert not sm.wants_observation
    sm.update(at(71), 0)   # leave_confirm_s elapses here
    assert sm.wants_observation
    assert sm.state == TableState.OCCUPIED   # still OCCUPIED publicly


def test_clean_streak_resolves_to_vacant():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)      # seated at 10
    feed(sm, 11, 70, 0)     # absent, leave confirm at 71
    sm.update(at(71), 0)    # enter pending
    # Three consecutive clean observations.
    sm.update(at(72), 0, True)
    sm.update(at(73), 0, True)
    events = sm.update(at(74), 0, True)
    assert [e.type for e in events] == ["table_vacated", "table_cleaned"]
    assert sm.state == TableState.VACANT
    assert not sm.wants_observation


def test_clean_streak_payload():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)
    sm.update(at(72), 0, True)
    sm.update(at(73), 0, True)
    events = sm.update(at(74), 0, True)

    vacated, cleaned = events[0], events[1]
    assert vacated.payload["occurred_at"] == at(11).isoformat()
    assert vacated.payload["source"] == "auto"
    assert cleaned.payload["vacated_at"] == at(11).isoformat()
    assert cleaned.payload["vacated_to_clean_s"] == round((at(74) - at(11)).total_seconds(), 1)
    assert cleaned.payload["source"] == "auto"


def test_not_clean_streak_resolves_to_needs_cleaning():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)
    sm.update(at(72), 0, False)
    sm.update(at(73), 0, False)
    events = sm.update(at(74), 0, False)
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert sm.state == TableState.NEEDS_CLEANING


def test_timeout_resolves_to_needs_cleaning():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=5)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)   # enter pending at t=71; timeout at t=76
    sm.update(at(72), 0, None)
    sm.update(at(73), 0, None)
    sm.update(at(74), 0, None)
    events = sm.update(at(76), 0, None)   # 5 s elapsed since pending_since=71
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert sm.state == TableState.NEEDS_CLEANING


def test_none_observation_does_not_reset_streak():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)
    sm.update(at(72), 0, True)   # streak = 1
    sm.update(at(73), 0, None)   # streak still 1 (None ignored)
    sm.update(at(74), 0, True)   # streak = 2
    sm.update(at(75), 0, None)   # streak still 2
    events = sm.update(at(76), 0, True)   # streak = 3 -> resolved
    assert [e.type for e in events] == ["table_vacated", "table_cleaned"]


def test_false_resets_clean_streak():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)
    sm.update(at(72), 0, True)
    sm.update(at(73), 0, True)
    sm.update(at(74), 0, False)  # resets clean streak
    # Now need 3 more cleans; two more True are not enough.
    sm.update(at(75), 0, True)
    assert sm.update(at(76), 0, True) == []
    assert sm.state == TableState.OCCUPIED


def test_true_resets_not_clean_streak():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)
    sm.update(at(72), 0, False)
    sm.update(at(73), 0, False)
    sm.update(at(74), 0, True)   # resets not-clean streak
    sm.update(at(75), 0, False)
    assert sm.update(at(76), 0, False) == []
    assert sm.state == TableState.OCCUPIED


def test_person_appears_during_pending_cancels_it():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)   # enter pending
    assert sm.wants_observation
    events = sm.update(at(72), 2)   # someone sits down
    assert events == []             # no vacated event
    assert not sm.wants_observation
    assert sm.state == TableState.OCCUPIED
    # Absence timer reset; a full leave_confirm_s is needed again.
    assert feed(sm, 73, 132, 0) == []
    events = sm.update(at(133), 0)
    # Re-enters pending; no events yet.
    assert events == []
    assert sm.wants_observation


def test_reset_pending_cancels_pending_substate():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)   # enter pending
    assert sm.wants_observation
    sm.reset_pending()
    assert not sm.wants_observation
    assert sm.state == TableState.OCCUPIED


# ---------------------------------------------------------------------------
# Phase 2: manual overrides
# ---------------------------------------------------------------------------

def test_confirm_cleaned_from_needs_cleaning():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 71, 0)      # table now NEEDS_CLEANING
    assert sm.state == TableState.NEEDS_CLEANING
    events = sm.confirm_cleaned(at(90))
    assert [e.type for e in events] == ["table_cleaned"]
    assert events[0].payload["source"] == "manual"
    assert sm.state == TableState.VACANT


def test_confirm_cleaned_payload():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)        # seated at 10
    feed(sm, 11, 71, 0)       # absent since 11, needs_cleaning at 71
    events = sm.confirm_cleaned(at(90))
    p = events[0].payload
    assert p["vacated_at"] == at(11).isoformat()
    assert p["vacated_to_clean_s"] == round((at(90) - at(11)).total_seconds(), 1)
    assert p["source"] == "manual"


def test_confirm_cleaned_noop_when_not_needs_cleaning():
    sm = make(cleaning_enabled=False)
    assert sm.confirm_cleaned(at(0)) == []
    feed(sm, 0, 10, 1)
    assert sm.confirm_cleaned(at(10)) == []   # OCCUPIED


def test_set_state_to_needs_cleaning():
    sm = make(cleaning_enabled=False)
    events = sm.set_state(TableState.NEEDS_CLEANING, at(5))
    assert [e.type for e in events] == ["table_needs_cleaning"]
    assert events[0].payload["source"] == "manual"
    assert sm.state == TableState.NEEDS_CLEANING


def test_set_state_to_occupied():
    sm = make(cleaning_enabled=False)
    events = sm.set_state(TableState.OCCUPIED, at(5))
    assert [e.type for e in events] == ["table_seated"]
    assert events[0].payload["source"] == "manual"
    assert sm.state == TableState.OCCUPIED


def test_set_state_to_vacant_emits_no_event():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    events = sm.set_state(TableState.VACANT, at(20))
    assert events == []
    assert sm.state == TableState.VACANT


def test_set_state_clears_pending():
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=15)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)   # enter pending
    assert sm.wants_observation
    sm.set_state(TableState.NEEDS_CLEANING, at(72))
    assert not sm.wants_observation


# ---------------------------------------------------------------------------
# Phase 2: needs_cleaning -> occupied (re-seating at a dirty table)
# ---------------------------------------------------------------------------

def test_needs_cleaning_can_be_reoccupied():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 71, 0)       # NEEDS_CLEANING
    assert sm.state == TableState.NEEDS_CLEANING
    feed(sm, 72, 81, 1)
    events = sm.update(at(82), 1)
    assert [e.type for e in events] == ["table_seated"]
    assert events[0].payload["from_state"] == "needs_cleaning"
    assert events[0].payload["source"] == "auto"
    assert sm.state == TableState.OCCUPIED


def test_reoccupied_table_goes_back_to_needs_cleaning_on_vacate():
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 71, 0)      # needs_cleaning
    feed(sm, 72, 82, 1)      # re-seated at 82
    feed(sm, 83, 142, 0)     # absent since 83; leave confirm at 143
    events = sm.update(at(143), 0)
    assert [e.type for e in events] == ["table_vacated", "table_needs_cleaning"]
    assert sm.state == TableState.NEEDS_CLEANING


# ---------------------------------------------------------------------------
# Phase 2: wall-clock independence with cleaning path
# ---------------------------------------------------------------------------

def test_clean_path_independent_of_wall_clock_pacing():
    """Cleaning path must also be deterministic w.r.t. wall time."""
    import time

    def run(wall_delay: float) -> list:
        sm = make(
            seat_confirm_s=5,
            leave_confirm_s=10,
            cleaning_enabled=True,
            clean_confirm_n=3,
            classify_timeout_s=20,
        )
        collected = []
        # 0-4: present; 5: seated; 6-15: absent; 16: pending starts;
        # 17-19: clean obs; 19: table_vacated + table_cleaned.
        for vt in range(0, 6):
            collected += sm.update(at(vt), 1)
            if wall_delay:
                time.sleep(wall_delay)
        for vt in range(6, 17):
            collected += sm.update(at(vt), 0)
            if wall_delay:
                time.sleep(wall_delay)
        for vt in range(17, 20):
            collected += sm.update(at(vt), 0, True)
            if wall_delay:
                time.sleep(wall_delay)
        return collected

    fast = run(0)
    slow = run(0.005)

    assert [e.type for e in fast] == ["table_seated", "table_vacated", "table_cleaned"]
    assert [e.type for e in slow] == [e.type for e in fast]
    for f, s in zip(fast, slow):
        assert f.timestamp == s.timestamp
        assert f.payload == s.payload


# ---------------------------------------------------------------------------
# A2 additions: three tests for gaps in transition-row coverage
# ---------------------------------------------------------------------------

def test_alternating_observations_never_resolve():
    """Row 7/8: True/False alternating keeps both streaks below clean_confirm_n=3
    indefinitely; the table stays OCCUPIED (pending) until timeout or a run."""
    sm = make(cleaning_enabled=True, clean_confirm_n=3, classify_timeout_s=999)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 70, 0)
    sm.update(at(71), 0)   # enter pending
    # Alternate 10 times — no streak ever reaches 3.
    for i in range(10):
        obs = True if i % 2 == 0 else False
        events = sm.update(at(72 + i), 0, obs)
        assert events == [], f"unexpected events on frame {i}: {[e.type for e in events]}"
    assert sm.state == TableState.OCCUPIED
    assert sm.wants_observation


def test_double_vacate_cleaned_payload_uses_second_vacated_at():
    """Row 11 (A5): vacated_at in table_cleaned must reference the most recent vacate,
    not the first one.  Sequence: seated -> needs_cleaning -> re-seated (row 10) ->
    needs_cleaning again -> confirm_cleaned (row 11)."""
    sm = make(cleaning_enabled=False, seat_confirm_s=3, leave_confirm_s=5)

    # First cycle: seat at t=3, vacate at t=9 (absent since t=4, 5 s elapsed).
    feed(sm, 0, 3, 1)      # seated at t=3
    feed(sm, 4, 9, 0)      # absent; needs_cleaning fires at t=9 (occurred_at=t=4, 5 s)
    assert sm.state == TableState.NEEDS_CLEANING

    # Re-seat from NEEDS_CLEANING (row 10): present t=10..13 -> seated at t=13.
    feed(sm, 10, 13, 1)
    assert sm.state == TableState.OCCUPIED

    # Second cycle: absent t=14..19 -> needs_cleaning at t=19 (absent_since=t=14).
    feed(sm, 14, 19, 0)
    assert sm.state == TableState.NEEDS_CLEANING

    # Manual clean (row 11): vacated_at must be t=14, not t=4.
    events = sm.confirm_cleaned(at(30))
    assert [e.type for e in events] == ["table_cleaned"]
    p = events[0].payload
    assert p["vacated_at"] == at(14).isoformat(), (
        f"vacated_at should be second vacate (t=14), got {p['vacated_at']}"
    )
    assert p["vacated_to_clean_s"] == round((at(30) - at(14)).total_seconds(), 1)
    assert p["source"] == "manual"


def test_stateconfig_cleaning_defaults():
    """StateConfig defaults: clean_confirm_n=3, classify_timeout_s=15.0."""
    cfg = StateConfig()
    assert cfg.clean_confirm_n == 3
    assert cfg.classify_timeout_s == 15.0
    assert cfg.cleaning_enabled is True   # Phase 2 default on the class


# ---------------------------------------------------------------------------
# occurred_at schema — 6 new tests (Task 3 approval)
# ---------------------------------------------------------------------------

def test_table_seated_auto_occurred_at_equals_first_presence():
    """occurred_at on table_seated must be when the first presence frame arrived,
    not the confirmation time."""
    sm = make(cleaning_enabled=False)
    # First presence at t=0; seat confirmed at t=10.
    feed(sm, 0, 9, 1)
    events = sm.update(at(10), 1)
    assert events[0].type == "table_seated"
    assert events[0].payload["occurred_at"] == at(0).isoformat()
    # Confirmation time (timestamp) is t=10, occurred_at is t=0 — they differ.
    assert events[0].timestamp == at(10)
    assert events[0].payload["occurred_at"] != at(10).isoformat()


def test_table_vacated_occurred_at_equals_first_absence():
    """occurred_at on table_vacated must be when the last person left,
    not the confirmation time."""
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)        # seated at t=10
    feed(sm, 11, 70, 0)       # absent from t=11; vacated confirmed at t=71
    events = sm.update(at(71), 0)
    vacated = next(e for e in events if e.type == "table_vacated")
    assert vacated.payload["occurred_at"] == at(11).isoformat()
    assert vacated.timestamp == at(71)
    assert vacated.payload["occurred_at"] != at(71).isoformat()


def test_table_needs_cleaning_has_occurred_at():
    """table_needs_cleaning must carry occurred_at (the vacate time)."""
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)        # seated at t=10; absent from t=11
    # leave_confirm_s=60: vacate fires when absent for 60s, i.e. at t=71.
    # feed goes up to t=70 (59 s elapsed — no event yet).
    feed(sm, 11, 70, 0)
    events = sm.update(at(71), 0)  # 60 s elapsed → fires here
    nc = next((e for e in events if e.type == "table_needs_cleaning"), None)
    assert nc is not None
    assert "occurred_at" in nc.payload
    # occurred_at should equal the absent_since value (t=11)
    assert nc.payload["occurred_at"] == at(11).isoformat()


def test_table_cleaned_has_occurred_at_equal_to_confirmation():
    """occurred_at on table_cleaned is the confirmation time (cleaning is instantaneous)."""
    sm = make(cleaning_enabled=False)
    feed(sm, 0, 10, 1)
    feed(sm, 11, 71, 0)
    events = sm.confirm_cleaned(at(90))
    cleaned = events[0]
    assert "occurred_at" in cleaned.payload
    # For cleaned, occurred_at == the moment confirm_cleaned was called
    assert cleaned.payload["occurred_at"] == at(90).isoformat()
    # vacated_at is distinct — it records when the table was vacated
    assert cleaned.payload["vacated_at"] == at(11).isoformat()
    assert cleaned.payload["occurred_at"] != cleaned.payload["vacated_at"]


def test_manual_set_state_occurred_at_equals_now():
    """Manual set_state: occurred_at == now == timestamp (no earlier real start time)."""
    sm = make(cleaning_enabled=False)
    # set_state to OCCUPIED
    events = sm.set_state(TableState.OCCUPIED, at(5))
    seated = events[0]
    assert seated.payload["occurred_at"] == at(5).isoformat()
    assert seated.timestamp == at(5)
    assert seated.payload["source"] == "manual"

    # set_state to NEEDS_CLEANING
    events2 = sm.set_state(TableState.NEEDS_CLEANING, at(10))
    nc = events2[0]
    assert nc.payload["occurred_at"] == at(10).isoformat()
    assert nc.timestamp == at(10)
    assert nc.payload["source"] == "manual"


def test_manual_paths_source_is_manual():
    """confirm_cleaned and set_state must both emit source='manual'."""
    sm = make(cleaning_enabled=False)
    # Drive to NEEDS_CLEANING via auto path, then confirm_cleaned manually.
    feed(sm, 0, 10, 1)
    feed(sm, 11, 71, 0)
    cleaned_events = sm.confirm_cleaned(at(90))
    assert cleaned_events[0].payload["source"] == "manual"

    # set_state OCCUPIED
    seated_events = sm.set_state(TableState.OCCUPIED, at(100))
    assert seated_events[0].payload["source"] == "manual"

    # set_state NEEDS_CLEANING
    nc_events = sm.set_state(TableState.NEEDS_CLEANING, at(110))
    assert nc_events[0].payload["source"] == "manual"
