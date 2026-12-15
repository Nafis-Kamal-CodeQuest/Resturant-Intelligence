"""
Integration tests for the cleaning path: rows 7, 8, and 9 of the transition
table, exercised through TablePipeline with a StubCleaningClassifier.

No video, no detector, no model.  Time is synthetic.

Row 7: PENDING + clean_streak >= clean_confirm_n  -> VACANT
        events: table_vacated, table_cleaned

Row 8: PENDING + not_clean_streak >= clean_confirm_n -> NEEDS_CLEANING
        events: table_vacated, table_needs_cleaning

Row 9: PENDING + classify_timeout_s elapsed -> NEEDS_CLEANING
        events: table_vacated, table_needs_cleaning
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ris_edge.cleaning_classifier import StubCleaningClassifier
from ris_edge.extract_crops import mask_outside_polygon, polygon_crop_rect
from ris_edge.pipeline import TablePipeline
from ris_edge.state_machine import StateConfig
from ris_edge.zones import TableZone

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

T0 = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)

# A simple 100x100 square polygon for one table in a 400x300 frame.
_POLYGON = [(150, 100), (250, 100), (250, 200), (150, 200)]
_ZONE = TableZone("T1", _POLYGON)
_FRAME = np.full((300, 400, 3), 180, dtype=np.uint8)   # synthetic frame


def at(s: float) -> datetime:
    return T0 + timedelta(seconds=s)


def make_pipeline(
    seat_s: float = 5.0,
    leave_s: float = 10.0,
    clean_confirm_n: int = 3,
    classify_timeout_s: float = 15.0,
) -> TablePipeline:
    return TablePipeline(
        [_ZONE], "loc_001",
        StateConfig(
            seat_confirm_s=seat_s,
            leave_confirm_s=leave_s,
            cleaning_enabled=True,
            clean_confirm_n=clean_confirm_n,
            classify_timeout_s=classify_timeout_s,
        ),
    )


def _crop_obs(classifier, frame=_FRAME) -> bool | None:
    """Run the same crop-and-classify logic that run_video uses."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = polygon_crop_rect(_ZONE.polygon, w, h, padding=0.10)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = mask_outside_polygon(crop, _ZONE.polygon, x1, y1)
    result = classifier.predict(crop)
    if result is None:
        return None
    label, _ = result
    return label == "clean"


def _seat_then_vacate(pl: TablePipeline, seat_end: int = 5, leave_end: int = 21) -> int:
    """Drive the pipeline until PENDING is entered; return the last time fed."""
    # Present from t=0: seats at t=seat_end (seat_confirm_s=5)
    for t in range(0, seat_end + 1):
        pl.process(at(t), [_in_zone()])
    # Absent from t=seat_end+1: leave confirm fires at t=seat_end+1+leave_s
    for t in range(seat_end + 1, leave_end + 1):
        pl.process(at(t), [])
    return leave_end


def _in_zone():
    """A foot-point inside _POLYGON."""
    return (200.0, 150.0)


# ---------------------------------------------------------------------------
# Row 7 — clean streak resolves to VACANT
# ---------------------------------------------------------------------------

class TestRow7CleanStreak:
    def test_emits_table_vacated_and_table_cleaned(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        # Seat at t=5, absent from t=6, pending starts at t=16
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        assert pl.machines["T1"].wants_observation

        stub = StubCleaningClassifier(label="clean", confidence=0.95)
        # Feed 3 clean observations
        all_events = []
        for t in range(17, 20):
            obs = _crop_obs(stub)
            events = pl.process(at(t), [], {"T1": obs})
            all_events.extend(events)

        types = [e.type for e in all_events]
        assert "table_vacated" in types
        assert "table_cleaned" in types
        assert "table_needs_cleaning" not in types

    def test_state_becomes_vacant(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        stub = StubCleaningClassifier(label="clean", confidence=0.95)
        for t in range(17, 20):
            pl.process(at(t), [], {"T1": _crop_obs(stub)})
        assert pl.states()["T1"] == "vacant"

    def test_wants_observation_clears_after_clean_resolution(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        stub = StubCleaningClassifier(label="clean", confidence=0.95)
        for t in range(17, 20):
            pl.process(at(t), [], {"T1": _crop_obs(stub)})
        assert not pl.machines["T1"].wants_observation

    def test_table_cleaned_payload_has_vacated_at(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        stub = StubCleaningClassifier(label="clean", confidence=0.95)
        all_events = []
        for t in range(17, 20):
            all_events.extend(pl.process(at(t), [], {"T1": _crop_obs(stub)}))
        cleaned = next(e for e in all_events if e.type == "table_cleaned")
        assert "vacated_at" in cleaned.payload
        assert "vacated_to_clean_s" in cleaned.payload
        assert cleaned.payload["source"] == "auto"


# ---------------------------------------------------------------------------
# Row 8 — not-clean streak resolves to NEEDS_CLEANING
# ---------------------------------------------------------------------------

class TestRow8NotCleanStreak:
    def test_emits_table_vacated_and_table_needs_cleaning(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        assert pl.machines["T1"].wants_observation

        stub = StubCleaningClassifier(label="notclean", confidence=0.95)
        all_events = []
        for t in range(17, 20):
            all_events.extend(pl.process(at(t), [], {"T1": _crop_obs(stub)}))

        types = [e.type for e in all_events]
        assert "table_vacated" in types
        assert "table_needs_cleaning" in types
        assert "table_cleaned" not in types

    def test_state_becomes_needs_cleaning(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        stub = StubCleaningClassifier(label="notclean", confidence=0.95)
        for t in range(17, 20):
            pl.process(at(t), [], {"T1": _crop_obs(stub)})
        assert pl.states()["T1"] == "needs_cleaning"

    def test_needs_cleaning_source_is_auto(self):
        pl = make_pipeline(seat_s=5, leave_s=10, clean_confirm_n=3)
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        stub = StubCleaningClassifier(label="notclean", confidence=0.95)
        all_events = []
        for t in range(17, 20):
            all_events.extend(pl.process(at(t), [], {"T1": _crop_obs(stub)}))
        nc = next(e for e in all_events if e.type == "table_needs_cleaning")
        assert nc.payload["source"] == "auto"


# ---------------------------------------------------------------------------
# Row 9 — classify_timeout_s elapsed → NEEDS_CLEANING
# ---------------------------------------------------------------------------

class TestRow9Timeout:
    def test_timeout_emits_table_vacated_and_table_needs_cleaning(self):
        # classify_timeout_s=5: timeout fires 5 s after pending starts (at t=21)
        pl = make_pipeline(
            seat_s=5, leave_s=10, clean_confirm_n=99, classify_timeout_s=5
        )
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        assert pl.machines["T1"].wants_observation

        all_events = []
        # Feed None observations (no verdict each frame)
        for t in range(17, 22):
            all_events.extend(pl.process(at(t), [], {"T1": None}))

        types = [e.type for e in all_events]
        assert "table_vacated" in types
        assert "table_needs_cleaning" in types
        assert "table_cleaned" not in types

    def test_state_becomes_needs_cleaning_after_timeout(self):
        pl = make_pipeline(
            seat_s=5, leave_s=10, clean_confirm_n=99, classify_timeout_s=5
        )
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        for t in range(17, 22):
            pl.process(at(t), [], {"T1": None})
        assert pl.states()["T1"] == "needs_cleaning"

    def test_no_premature_resolution_before_timeout(self):
        """Frames before timeout_s elapses must not produce any events."""
        pl = make_pipeline(
            seat_s=5, leave_s=10, clean_confirm_n=99, classify_timeout_s=5
        )
        _seat_then_vacate(pl, seat_end=5, leave_end=16)
        # Feed 4 frames of None — timeout is 5 s, only 4 elapsed: no events
        events = []
        for t in range(17, 21):
            events.extend(pl.process(at(t), [], {"T1": None}))
        assert events == [], f"Expected no events before timeout, got {[e.type for e in events]}"

    def test_stub_none_classifier_triggers_timeout(self):
        """A stub returning None on every call should trigger the timeout path."""
        pl = make_pipeline(
            seat_s=5, leave_s=10, clean_confirm_n=99, classify_timeout_s=5
        )
        _seat_then_vacate(pl, seat_end=5, leave_end=16)

        # StubCleaningClassifier with confidence below threshold → always None
        stub = StubCleaningClassifier(label="clean", confidence=0.0, threshold=1.0)
        all_events = []
        for t in range(17, 22):
            obs = _crop_obs(stub)   # always returns None
            assert obs is None, "stub should return None"
            all_events.extend(pl.process(at(t), [], {"T1": obs}))

        types = [e.type for e in all_events]
        assert "table_needs_cleaning" in types


# ---------------------------------------------------------------------------
# Cross-row: observations not passed when pipeline does not want them
# ---------------------------------------------------------------------------

def test_observations_ignored_when_not_pending():
    """Passing clean_observations while the table is OCCUPIED (not pending)
    must have no effect."""
    pl = make_pipeline(seat_s=5, leave_s=10)
    # Seat the table but do not vacate
    for t in range(0, 6):
        pl.process(at(t), [_in_zone()])
    assert pl.states()["T1"] == "occupied"
    assert not pl.machines["T1"].wants_observation

    stub = StubCleaningClassifier(label="clean", confidence=0.95)
    events = pl.process(at(6), [_in_zone()], {"T1": True})
    assert events == []
    assert pl.states()["T1"] == "occupied"
