"""
Tests for footage_manifest.py pure logic.
No real video files are needed: scan_clips is tested via tmp_path stubs;
all check_* functions take plain dicts/lists.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ris_edge.footage_manifest import (
    MIN_SESSIONS,
    ValidationResult,
    build_counts,
    check_holdout_possible,
    check_missing_zones,
    check_session_count,
    check_single_class_tables,
    format_report,
    scan_clips,
    validate,
)


# ---------------------------------------------------------------------------
# scan_clips
# ---------------------------------------------------------------------------

def _touch(folder: Path, name: str) -> Path:
    p = folder / name
    p.touch()
    return p


def test_scan_clips_accepts_valid_names(tmp_path):
    _touch(tmp_path, "sess1_T1_clean_1.mp4")
    _touch(tmp_path, "sess1_T2_notclean_2.mp4")
    accepted, rejected = scan_clips(tmp_path)
    assert len(accepted) == 2
    assert rejected == []


def test_scan_clips_rejects_bad_names(tmp_path):
    _touch(tmp_path, "badname.mp4")
    _touch(tmp_path, "sess_T1_dirty_1.mp4")  # 'dirty' not a valid state
    accepted, rejected = scan_clips(tmp_path)
    assert accepted == []
    assert len(rejected) == 2


def test_scan_clips_rejection_message_is_informative(tmp_path):
    _touch(tmp_path, "oops.mp4")
    _, rejected = scan_clips(tmp_path)
    assert len(rejected) == 1
    _path, reason = rejected[0]
    assert "oops" in reason or "clean" in reason or "notclean" in reason


def test_scan_clips_ignores_non_mp4(tmp_path):
    _touch(tmp_path, "sess1_T1_clean_1.avi")
    _touch(tmp_path, "README.txt")
    accepted, rejected = scan_clips(tmp_path)
    assert accepted == [] and rejected == []


def test_scan_clips_mixed(tmp_path):
    _touch(tmp_path, "s1_T1_clean_1.mp4")
    _touch(tmp_path, "badname.mp4")
    accepted, rejected = scan_clips(tmp_path)
    assert len(accepted) == 1
    assert len(rejected) == 1


def test_scan_clips_parses_meta_correctly(tmp_path):
    _touch(tmp_path, "pilot_T3_notclean_5.mp4")
    accepted, _ = scan_clips(tmp_path)
    assert accepted[0].meta.session == "pilot"
    assert accepted[0].meta.table == "T3"
    assert accepted[0].meta.label == "notclean"


def test_scan_clips_empty_folder(tmp_path):
    accepted, rejected = scan_clips(tmp_path)
    assert accepted == [] and rejected == []


# ---------------------------------------------------------------------------
# build_counts
# ---------------------------------------------------------------------------

def _clips(tmp_path, specs):
    """specs: list of (session, table, label, n)"""
    from ris_edge.footage_manifest import ClipEntry
    from ris_edge.extract_crops import VideoMeta
    entries = []
    for sess, tbl, label, n in specs:
        name = f"{sess}_{tbl}_{label}_{n}.mp4"
        p = tmp_path / name
        p.touch()
        entries.append(ClipEntry(path=p, meta=VideoMeta(sess, tbl, label)))
    return entries


def test_build_counts_basic(tmp_path):
    clips = _clips(tmp_path, [
        ("s1", "T1", "clean", 1),
        ("s1", "T1", "clean", 2),
        ("s1", "T1", "notclean", 1),
        ("s2", "T2", "clean", 1),
    ])
    counts = build_counts(clips)
    assert counts["s1"]["T1"]["clean"] == 2
    assert counts["s1"]["T1"]["notclean"] == 1
    assert counts["s2"]["T2"]["clean"] == 1


def test_build_counts_empty():
    assert build_counts([]) == {}


# ---------------------------------------------------------------------------
# check_missing_zones
# ---------------------------------------------------------------------------

def test_check_missing_zones_no_zones_dir():
    # zones_dir=None → no warnings regardless
    warnings = check_missing_zones(["s1", "s2"], zones_dir=None)
    assert warnings == []


def test_check_missing_zones_all_present(tmp_path):
    (tmp_path / "s1.json").touch()
    (tmp_path / "s2.json").touch()
    warnings = check_missing_zones(["s1", "s2"], zones_dir=tmp_path)
    assert warnings == []


def test_check_missing_zones_one_missing(tmp_path):
    (tmp_path / "s1.json").touch()
    warnings = check_missing_zones(["s1", "s2"], zones_dir=tmp_path)
    assert len(warnings) == 1
    assert "s2" in warnings[0]


def test_check_missing_zones_all_missing(tmp_path):
    warnings = check_missing_zones(["s1", "s2"], zones_dir=tmp_path)
    assert len(warnings) == 2


# ---------------------------------------------------------------------------
# check_session_count
# ---------------------------------------------------------------------------

def test_check_session_count_enough():
    assert check_session_count(["s1", "s2", "s3"], min_sessions=3) == []


def test_check_session_count_too_few():
    warnings = check_session_count(["s1", "s2"], min_sessions=3)
    assert len(warnings) == 1
    assert "2" in warnings[0]


def test_check_session_count_zero():
    warnings = check_session_count([], min_sessions=3)
    assert len(warnings) == 1


def test_check_session_count_custom_min():
    assert check_session_count(["s1"], min_sessions=1) == []
    assert len(check_session_count(["s1"], min_sessions=2)) == 1


# ---------------------------------------------------------------------------
# check_single_class_tables
# ---------------------------------------------------------------------------

def test_check_single_class_tables_no_warning_when_balanced():
    counts = {
        "s1": {"T1": {"clean": 2, "notclean": 2}},
        "s2": {"T1": {"clean": 1, "notclean": 1}},
    }
    assert check_single_class_tables(counts) == []


def test_check_single_class_tables_warns_single_class():
    counts = {
        "s1": {"T1": {"clean": 3}},
        "s2": {"T1": {"clean": 2}},  # T1 only ever seen as clean
        "s1b": {"T2": {"notclean": 1}},
    }
    warnings = check_single_class_tables(counts)
    # T1 only clean, T2 only notclean → 2 warnings
    assert len(warnings) == 2
    table_ids = {w.split("'")[1] for w in warnings}
    assert table_ids == {"T1", "T2"}


def test_check_single_class_tables_cross_session_counts():
    """T1 clean in s1, T1 notclean in s2 → T1 is balanced globally → no warning."""
    counts = {
        "s1": {"T1": {"clean": 2}},
        "s2": {"T1": {"notclean": 2}},
    }
    assert check_single_class_tables(counts) == []


def test_check_single_class_tables_empty():
    assert check_single_class_tables({}) == []


# ---------------------------------------------------------------------------
# check_holdout_possible
# ---------------------------------------------------------------------------

def test_check_holdout_possible_at_least_one_balanced_session():
    counts = {
        "s1": {"T1": {"clean": 2}},                             # unbalanced
        "s2": {"T1": {"clean": 2}, "T2": {"notclean": 1}},     # balanced
    }
    assert check_holdout_possible(counts) == []


def test_check_holdout_possible_no_balanced_session_warns():
    counts = {
        "s1": {"T1": {"clean": 2}},
        "s2": {"T2": {"notclean": 3}},
    }
    warnings = check_holdout_possible(counts)
    assert len(warnings) == 1
    assert "holdout" in warnings[0].lower() or "balanced" in warnings[0].lower()


def test_check_holdout_possible_empty_counts():
    warnings = check_holdout_possible({})
    assert len(warnings) == 1   # no sessions at all → warn


# ---------------------------------------------------------------------------
# validate() end-to-end
# ---------------------------------------------------------------------------

def test_validate_happy_path(tmp_path):
    zones_dir = tmp_path / "zones"
    zones_dir.mkdir()
    for sess in ("s1", "s2", "s3"):
        (zones_dir / f"{sess}.json").touch()
        for tbl in ("T1",):
            for label in ("clean", "notclean"):
                (tmp_path / f"{sess}_{tbl}_{label}_1.mp4").touch()

    result = validate(tmp_path, zones_dir=zones_dir, min_sessions=3)
    assert result.rejected == []
    assert result.warnings == []
    assert len(result.clips) == 6


def test_validate_surfaces_rejections(tmp_path):
    _touch(tmp_path, "badname.mp4")
    result = validate(tmp_path)
    assert len(result.rejected) == 1


def test_validate_warns_missing_zones(tmp_path):
    zones_dir = tmp_path / "zones"
    zones_dir.mkdir()
    # No json files created
    for sess in ("s1", "s2", "s3"):
        for label in ("clean", "notclean"):
            (tmp_path / f"{sess}_T1_{label}_1.mp4").touch()
    result = validate(tmp_path, zones_dir=zones_dir)
    missing = [w for w in result.warnings if "zones file" in w]
    assert len(missing) == 3


def test_validate_warns_too_few_sessions(tmp_path):
    _touch(tmp_path, "s1_T1_clean_1.mp4")
    _touch(tmp_path, "s1_T1_notclean_1.mp4")
    result = validate(tmp_path, min_sessions=3)
    session_warn = [w for w in result.warnings if "session" in w.lower()]
    assert len(session_warn) >= 1


def test_validate_warns_single_class_table(tmp_path):
    # T1 always clean, never notclean
    for sess in ("s1", "s2", "s3"):
        (tmp_path / f"{sess}_T1_clean_1.mp4").touch()
        (tmp_path / f"{sess}_T2_clean_1.mp4").touch()
        (tmp_path / f"{sess}_T2_notclean_1.mp4").touch()
    result = validate(tmp_path)
    single = [w for w in result.warnings if "T1" in w and "only" in w]
    assert len(single) == 1


def test_validate_warns_no_holdout_possible(tmp_path):
    # s1 all clean, s2 all notclean, s3 all clean — no session has both
    _touch(tmp_path, "s1_T1_clean_1.mp4")
    _touch(tmp_path, "s2_T1_notclean_1.mp4")
    _touch(tmp_path, "s3_T1_clean_1.mp4")
    result = validate(tmp_path)
    holdout_warn = [w for w in result.warnings
                    if "holdout" in w.lower() or "balanced" in w.lower()]
    assert len(holdout_warn) >= 1


# ---------------------------------------------------------------------------
# format_report — smoke tests
# ---------------------------------------------------------------------------

def test_format_report_contains_session_names(tmp_path):
    _touch(tmp_path, "sess1_T1_clean_1.mp4")
    result = validate(tmp_path)
    report = format_report(result)
    assert "sess1" in report


def test_format_report_shows_rejection(tmp_path):
    _touch(tmp_path, "badname.mp4")
    result = validate(tmp_path)
    report = format_report(result)
    assert "REJECTED" in report or "badname" in report


def test_format_report_shows_warnings(tmp_path):
    _touch(tmp_path, "s1_T1_clean_1.mp4")  # only 1 session, only clean → multiple warns
    result = validate(tmp_path)
    report = format_report(result)
    assert "WARNINGS" in report or "⚠" in report


def test_format_report_no_warnings_message(tmp_path):
    zones_dir = tmp_path / "zones"
    zones_dir.mkdir()
    for sess in ("s1", "s2", "s3"):
        (zones_dir / f"{sess}.json").touch()
        for label in ("clean", "notclean"):
            (tmp_path / f"{sess}_T1_{label}_1.mp4").touch()
    result = validate(tmp_path, zones_dir=zones_dir, min_sessions=3)
    report = format_report(result)
    assert "No warnings" in report
