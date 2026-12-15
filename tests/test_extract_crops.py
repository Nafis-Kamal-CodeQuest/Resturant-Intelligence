"""
Tests for extract_crops.py pure-logic functions and process_video integration.

No model and no real video are needed: frames are synthetic numpy arrays and
video reading is monkeypatched via the sample_frames_fn parameter exposed by
process_video's helper.  The PersonDetector is replaced by a stub.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import cv2

from ris_edge.extract_crops import (
    CropRecord,
    ProcessStats,
    VideoMeta,
    _box_overlaps_rect,
    is_near_duplicate,
    parse_video_name,
    polygon_crop_rect,
    process_video,
)
from ris_edge.zones import TableZone

# ---------------------------------------------------------------------------
# parse_video_name
# ---------------------------------------------------------------------------

def test_parse_clean_label():
    m = parse_video_name("pilot01_T3_clean_1")
    assert m == VideoMeta(session="pilot01", table="T3", label="clean")


def test_parse_notclean_label():
    m = parse_video_name("site_a_T1_notclean_2")
    assert m == VideoMeta(session="site_a", table="T1", label="notclean")


def test_parse_label_case_insensitive():
    m = parse_video_name("sess_T2_Clean_3")
    assert m.label == "clean"


def test_parse_session_with_underscores():
    # session may contain underscores; table and state are taken from the end
    m = parse_video_name("my_long_session_T6_notclean_1")
    assert m.session == "my_long_session"
    assert m.table == "T6"
    assert m.label == "notclean"


def test_parse_bad_state_raises():
    with pytest.raises(ValueError, match="state must be"):
        parse_video_name("sess_T1_dirty_1")


def test_parse_missing_counter_raises():
    with pytest.raises(ValueError):
        parse_video_name("sess_T1_clean")   # no trailing _<n>


# ---------------------------------------------------------------------------
# polygon_crop_rect
# ---------------------------------------------------------------------------

def test_crop_rect_basic():
    # Square polygon 100..200 x 100..200 in a 400x400 frame, 10% padding.
    poly = [(100, 100), (200, 100), (200, 200), (100, 200)]
    x1, y1, x2, y2 = polygon_crop_rect(poly, 400, 400, padding=0.10)
    # 10% of 100 = 10px each side
    assert x1 == 90 and y1 == 90
    assert x2 == 210 and y2 == 210


def test_crop_rect_clamped_to_frame():
    # Polygon near the top-left corner — padding would go negative.
    poly = [(0, 0), (50, 0), (50, 50), (0, 50)]
    x1, y1, x2, y2 = polygon_crop_rect(poly, 400, 400, padding=0.10)
    assert x1 == 0 and y1 == 0   # clamped at 0


def test_crop_rect_clamped_at_right_bottom():
    # Polygon near the bottom-right corner — padding would exceed frame.
    poly = [(350, 350), (400, 350), (400, 400), (350, 400)]
    x1, y1, x2, y2 = polygon_crop_rect(poly, 400, 400, padding=0.10)
    assert x2 == 400 and y2 == 400


def test_crop_rect_zero_padding():
    poly = [(10, 20), (60, 20), (60, 80), (10, 80)]
    x1, y1, x2, y2 = polygon_crop_rect(poly, 400, 400, padding=0.0)
    assert x1 == 10 and y1 == 20 and x2 == 60 and y2 == 80


# ---------------------------------------------------------------------------
# is_near_duplicate
# ---------------------------------------------------------------------------

def _solid(h, w, value=128):
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_no_reference_is_never_duplicate():
    assert is_near_duplicate(_solid(10, 10), None, threshold=0.0) is False


def test_identical_frame_is_duplicate():
    ref = _solid(10, 10, 128)
    assert is_near_duplicate(_solid(10, 10, 128), ref, threshold=1.0) is True


def test_different_frame_not_duplicate():
    ref = _solid(10, 10, 0)
    frame = _solid(10, 10, 128)
    assert is_near_duplicate(frame, ref, threshold=1.0) is False


def test_slightly_different_below_threshold_is_duplicate():
    ref = _solid(10, 10, 100)
    frame = _solid(10, 10, 103)   # mean diff = 3.0 < threshold 4.0
    assert is_near_duplicate(frame, ref, threshold=4.0) is True


def test_slightly_different_above_threshold_not_duplicate():
    ref = _solid(10, 10, 100)
    frame = _solid(10, 10, 105)   # mean diff = 5.0 > threshold 4.0
    assert is_near_duplicate(frame, ref, threshold=4.0) is False


def test_zero_threshold_disables_filter():
    ref = _solid(10, 10, 100)
    frame = _solid(10, 10, 100)   # identical
    # threshold=0: diff (0.0) is NOT < 0, so not a duplicate
    assert is_near_duplicate(frame, ref, threshold=0.0) is False


# ---------------------------------------------------------------------------
# process_video — integration using synthetic frames + monkeypatched I/O
# ---------------------------------------------------------------------------

# A simple zone covering the central 100x100 of a 400x300 frame.
_POLYGON = [(150, 100), (250, 100), (250, 200), (150, 200)]
_ZONE = TableZone("T1", _POLYGON)
_META = VideoMeta(session="sess1", table="T1", label="clean")


class _NoPersonDetector:
    """Stub: never detects anyone."""
    def detect(self, frame_bgr):
        return np.zeros((0, 5), dtype=np.float32)


class _AlwaysPersonDetector:
    """Stub: always reports one person at the centre of the frame."""
    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        cx = w / 2
        return np.array([[cx - 10, 50, cx + 10, h / 2]], dtype=np.float32)


def _make_frames(n: int, vary: bool = True) -> list[tuple[float, np.ndarray]]:
    """Synthetic frames: solid-colour images, optionally varying by frame index."""
    frames = []
    for i in range(n):
        value = (i * 30) % 256 if vary else 128
        frame = np.full((300, 400, 3), value, dtype=np.uint8)
        frames.append((float(i * 2), frame))
    return frames


def test_process_video_saves_crops(tmp_path):
    frames = _make_frames(5)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,   # disable dup filter
            detector=_NoPersonDetector(),
            keep_people=False,
        )
    assert len(records) == 5
    assert stats.kept == 5
    for r in records:
        assert Path(tmp_path / r.path).exists()


def test_process_video_output_path_structure(tmp_path):
    frames = _make_frames(1)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, _ = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_NoPersonDetector(),
            keep_people=False,
        )
    assert len(records) == 1
    r = records[0]
    # Path should be <session>/<label>/<filename>
    parts = Path(r.path).parts
    assert parts[0] == "sess1"
    assert parts[1] == "clean"
    assert r.path.endswith(".jpg")


def test_process_video_skips_people(tmp_path):
    frames = _make_frames(5)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_AlwaysPersonDetector(),
            keep_people=False,
        )
    assert records == []
    assert stats.skipped_people == 5
    assert stats.kept == 0


def test_process_video_keep_people_ignores_detector(tmp_path):
    frames = _make_frames(5)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_AlwaysPersonDetector(),   # would block all frames
            keep_people=True,                    # but keep_people overrides
        )
    assert len(records) == 5
    assert stats.skipped_people == 0


def test_process_video_near_duplicate_filter(tmp_path):
    # 5 identical frames followed by 1 different frame.
    base = np.full((300, 400, 3), 100, dtype=np.uint8)
    different = np.full((300, 400, 3), 200, dtype=np.uint8)
    frames = [(float(i * 2), base.copy()) for i in range(5)]
    frames.append((10.0, different))
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=4.0,
            detector=_NoPersonDetector(),
            keep_people=False,
        )
    # Only frame 0 (first) and frame 5 (different) should be kept.
    assert len(records) == 2
    assert stats.kept == 2
    assert stats.skipped_dup == 4
    assert records[0].time_s == 0.0
    assert records[1].time_s == 10.0


def test_process_video_record_fields(tmp_path):
    frames = _make_frames(1)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, _ = process_video(
            video_path=Path("pilot_T1_clean_1.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_NoPersonDetector(),
            keep_people=False,
        )
    r = records[0]
    assert r.session == "sess1"
    assert r.table == "T1"
    assert r.label == "clean"
    assert r.source_video == "pilot_T1_clean_1.mp4"
    assert r.time_s == 0.0


def test_process_video_no_detector_skips_people_check(tmp_path):
    """When detector is None, people check is skipped regardless of keep_people."""
    frames = _make_frames(3)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=None,
            keep_people=False,
        )
    assert len(records) == 3
    assert stats.skipped_people == 0


# ---------------------------------------------------------------------------
# _box_overlaps_rect
# ---------------------------------------------------------------------------

def test_box_fully_inside_rect_overlaps():
    assert _box_overlaps_rect(np.array([100, 100, 150, 150]), (90, 90, 210, 210)) is True


def test_box_fully_outside_rect_no_overlap():
    assert _box_overlaps_rect(np.array([0, 0, 50, 50]), (90, 90, 210, 210)) is False


def test_box_partially_overlaps_left_edge():
    # box right edge is at 95, inside crop x1=90
    assert _box_overlaps_rect(np.array([50, 100, 95, 150]), (90, 90, 210, 210)) is True


def test_box_just_outside_right_edge():
    # box left edge exactly at crop x2 — adjacent but not overlapping
    assert _box_overlaps_rect(np.array([210, 100, 260, 150]), (90, 90, 210, 210)) is False


def test_box_just_outside_bottom_edge():
    assert _box_overlaps_rect(np.array([100, 210, 150, 260]), (90, 90, 210, 210)) is False


# ---------------------------------------------------------------------------
# process_video — feet outside polygon but box overlaps crop rect
# ---------------------------------------------------------------------------

class _PersonOutsidePolygonDetector:
    """Stub: person box straddles the crop's left boundary — feet (bottom-centre)
    are just outside the polygon, but the box overlaps the padded crop rect.

    _POLYGON covers x=150..250, y=100..200.
    polygon_crop_rect(padding=0.10) on a 100-wide box adds 10 px each side:
      crop rect = (140, 90, 260, 210).
    This detector places a person at x=100..155, y=90..160:
      - foot point: x=(100+155)/2=127.5, y=160  → outside polygon (x<150)
      - box right edge 155 > crop x1 140          → overlaps crop rect
    """
    def detect(self, frame_bgr):
        return np.array([[100.0, 90.0, 155.0, 160.0]], dtype=np.float32)


def test_person_feet_outside_polygon_but_box_overlaps_crop_is_skipped(tmp_path):
    """Regression: foot point outside polygon must NOT bypass the person filter
    when the detection box overlaps the crop rectangle."""
    frames = _make_frames(3)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, stats = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_PersonOutsidePolygonDetector(),
            keep_people=False,
        )
    assert records == [], (
        "Frame should be skipped: person box overlaps crop rect even though "
        "feet are outside the polygon"
    )
    assert stats.skipped_people == 3


# ---------------------------------------------------------------------------
# mask_outside_polygon
# ---------------------------------------------------------------------------

from ris_edge.extract_crops import mask_outside_polygon


def test_mask_outside_polygon_inside_pixels_unchanged():
    """Pixels clearly inside the polygon should not be altered."""
    crop = np.full((100, 100, 3), 200, dtype=np.uint8)
    # Polygon in full-frame coords; crop origin is at (10, 10) in the frame.
    polygon = [(30, 30), (70, 30), (70, 70), (30, 70)]
    result = mask_outside_polygon(crop, polygon, crop_x1=10, crop_y1=10)
    # crop-local centre of polygon = (40, 40)
    assert result[40, 40, 0] == 200


def test_mask_outside_polygon_corner_pixels_become_gray():
    """Corners of a crop that lie outside the polygon should become 128."""
    crop = np.full((100, 100, 3), 200, dtype=np.uint8)
    # Diamond: crop_x1=crop_y1=0, so frame and crop coords are the same.
    polygon = [(50, 0), (100, 50), (50, 100), (0, 50)]
    result = mask_outside_polygon(crop, polygon, crop_x1=0, crop_y1=0)
    assert result[0, 0, 0] == 128


def test_mask_outside_polygon_does_not_modify_input():
    crop = np.full((50, 50, 3), 77, dtype=np.uint8)
    polygon = [(10, 10), (40, 10), (40, 40), (10, 40)]
    _ = mask_outside_polygon(crop, polygon, crop_x1=0, crop_y1=0)
    assert crop[0, 0, 0] == 77


def test_mask_outside_polygon_custom_fill():
    crop = np.full((50, 50, 3), 200, dtype=np.uint8)
    polygon = [(20, 20), (30, 20), (30, 30), (20, 30)]
    result = mask_outside_polygon(crop, polygon, crop_x1=0, crop_y1=0, fill=0)
    assert result[0, 0, 0] == 0


def test_process_video_mask_outside_applied(tmp_path):
    """With mask_outside=True the saved crop has mid-gray corners when the
    polygon does not cover the full bounding rectangle (diamond polygon)."""
    diamond = [(100, 60), (140, 100), (100, 140), (60, 100)]
    zone = TableZone("T1", diamond)
    meta = VideoMeta(session="s", table="T1", label="clean")
    frame = np.full((200, 200, 3), 200, dtype=np.uint8)

    with patch("ris_edge.extract_crops.sample_video_frames",
               return_value=iter([(0.0, frame)])):
        records, _ = process_video(
            video_path=Path("dummy.mp4"),
            zone=zone, out_dir=tmp_path, meta=meta,
            every_s=1.0, dup_threshold=0.0, detector=None,
            keep_people=False, mask_outside=True,
        )

    assert len(records) == 1
    saved = cv2.imread(str(tmp_path / records[0].path))
    assert saved is not None
    # Top-left corner of the crop is outside the diamond — must be ~128.
    # Allow ±10 for JPEG compression artefacts.
    assert abs(int(saved[0, 0, 0]) - 128) <= 10, \
        f"Expected ~128 at corner, got {saved[0, 0, 0]}"


def test_process_video_no_mask_outside_corner_not_gray(tmp_path):
    """With mask_outside=False corners stay at their original pixel value."""
    diamond = [(100, 60), (140, 100), (100, 140), (60, 100)]
    zone = TableZone("T1", diamond)
    meta = VideoMeta(session="s", table="T1", label="clean")
    frame = np.full((200, 200, 3), 200, dtype=np.uint8)

    with patch("ris_edge.extract_crops.sample_video_frames",
               return_value=iter([(0.0, frame)])):
        records, _ = process_video(
            video_path=Path("dummy.mp4"),
            zone=zone, out_dir=tmp_path, meta=meta,
            every_s=1.0, dup_threshold=0.0, detector=None,
            keep_people=False, mask_outside=False,
        )

    assert len(records) == 1
    saved = cv2.imread(str(tmp_path / records[0].path))
    assert abs(int(saved[0, 0, 0]) - 200) <= 10


# ---------------------------------------------------------------------------

def test_manifest_csv_columns(tmp_path):
    frames = _make_frames(2)
    with patch("ris_edge.extract_crops.sample_video_frames", return_value=iter(frames)):
        records, _ = process_video(
            video_path=Path("dummy.mp4"),
            zone=_ZONE,
            out_dir=tmp_path,
            meta=_META,
            every_s=2.0,
            dup_threshold=0.0,
            detector=_NoPersonDetector(),
            keep_people=False,
        )

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        import csv as _csv
        writer = _csv.DictWriter(
            f, fieldnames=["path", "session", "table", "label", "source_video", "time_s"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow({
                "path": r.path, "session": r.session, "table": r.table,
                "label": r.label, "source_video": r.source_video,
                "time_s": f"{r.time_s:.3f}",
            })

    rows = list(_csv.DictReader(manifest.open(encoding="utf-8")))
    assert len(rows) == 2
    assert set(rows[0].keys()) == {"path", "session", "table", "label", "source_video", "time_s"}
    assert rows[0]["label"] == "clean"
    assert rows[0]["session"] == "sess1"
