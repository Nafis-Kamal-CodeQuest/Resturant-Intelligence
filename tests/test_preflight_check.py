"""
Tests for preflight_check.py pure logic.
No real video is needed: synthetic frames are injected via the _frames parameter.
"""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np
import pytest

from ris_edge.preflight_check import (
    BRIGHTNESS_DRIFT_WARN,
    SHARPNESS_BLUR_WARN,
    WIDTH_PROCEED,
    WIDTH_USABLE,
    PreflightResult,
    ZoneReport,
    analyse,
    brightness_drift_warning,
    format_report,
    frame_brightness,
    frame_sharpness,
    sharpness_blur_warning,
    width_verdict,
)
from ris_edge.zones import TableZone

# ---------------------------------------------------------------------------
# width_verdict
# ---------------------------------------------------------------------------

def test_width_verdict_proceed():
    assert width_verdict(WIDTH_PROCEED) == "PROCEED"
    assert width_verdict(WIDTH_PROCEED + 50) == "PROCEED"


def test_width_verdict_usable():
    assert width_verdict(WIDTH_USABLE) == "USABLE (expect lower accuracy on small mess)"
    assert width_verdict(WIDTH_PROCEED - 1) == "USABLE (expect lower accuracy on small mess)"


def test_width_verdict_move_closer():
    assert width_verdict(WIDTH_USABLE - 1) == "MOVE_CLOSER (or fewer tables per shot)"
    assert width_verdict(0) == "MOVE_CLOSER (or fewer tables per shot)"


def test_width_verdict_custom_thresholds():
    assert width_verdict(300, proceed_threshold=300, usable_threshold=200) == "PROCEED"
    assert width_verdict(250, proceed_threshold=300, usable_threshold=200) == "USABLE (expect lower accuracy on small mess)"
    assert width_verdict(100, proceed_threshold=300, usable_threshold=200) == "MOVE_CLOSER (or fewer tables per shot)"


# ---------------------------------------------------------------------------
# brightness_drift_warning
# ---------------------------------------------------------------------------

def test_brightness_drift_no_warning_when_stable():
    vals = [100.0, 105.0, 102.0, 98.0]
    assert brightness_drift_warning(vals, threshold=60.0) is None


def test_brightness_drift_warning_when_drifting():
    vals = [50.0, 150.0]  # range = 100 > 60
    result = brightness_drift_warning(vals, threshold=60.0)
    assert result is not None
    assert "lock camera exposure" in result


def test_brightness_drift_exactly_at_threshold_no_warning():
    vals = [100.0, 160.0]  # range = 60 == threshold, not strictly greater
    assert brightness_drift_warning(vals, threshold=60.0) is None


def test_brightness_drift_single_value_no_warning():
    assert brightness_drift_warning([128.0], threshold=60.0) is None


def test_brightness_drift_empty_no_warning():
    assert brightness_drift_warning([], threshold=60.0) is None


# ---------------------------------------------------------------------------
# sharpness_blur_warning
# ---------------------------------------------------------------------------

def test_sharpness_no_warning_when_sharp():
    vals = [200.0, 300.0, 250.0]
    assert sharpness_blur_warning(vals, threshold=50.0) is None


def test_sharpness_warning_when_blurry():
    vals = [10.0, 20.0, 15.0]  # median=15 < 50
    result = sharpness_blur_warning(vals, threshold=50.0)
    assert result is not None
    assert "sharpness" in result.lower()


def test_sharpness_warning_exactly_at_threshold_no_warning():
    vals = [50.0]  # median=50 == threshold, not strictly less
    assert sharpness_blur_warning(vals, threshold=50.0) is None


def test_sharpness_empty_no_warning():
    assert sharpness_blur_warning([], threshold=50.0) is None


# ---------------------------------------------------------------------------
# frame_sharpness and frame_brightness
# ---------------------------------------------------------------------------

def test_frame_sharpness_sharp_image_higher_than_blurry():
    # Sharp: a checkerboard pattern has high-frequency content
    checker = np.zeros((64, 64, 3), dtype=np.uint8)
    checker[::2, ::2] = 255   # alternating pixels
    # Blurry: uniform solid colour
    blurry = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert frame_sharpness(checker) > frame_sharpness(blurry)


def test_frame_sharpness_uniform_image_is_zero():
    uniform = np.full((64, 64, 3), 100, dtype=np.uint8)
    assert frame_sharpness(uniform) == pytest.approx(0.0, abs=1e-6)


def test_frame_brightness_dark_vs_bright():
    dark = np.zeros((64, 64, 3), dtype=np.uint8)
    bright = np.full((64, 64, 3), 200, dtype=np.uint8)
    assert frame_brightness(dark) == pytest.approx(0.0)
    assert frame_brightness(bright) == pytest.approx(200.0)


def test_frame_brightness_known_value():
    img = np.full((10, 10, 3), 77, dtype=np.uint8)
    assert frame_brightness(img) == pytest.approx(77.0)


# ---------------------------------------------------------------------------
# ZoneReport verdicts
# ---------------------------------------------------------------------------

def test_zone_report_verdict_no_frames():
    zr = ZoneReport(table_id="T1")
    assert zr.verdict() == "NO_FRAMES"


def test_zone_report_verdict_uses_width_min():
    zr = ZoneReport(table_id="T1", crop_widths=[300, 400, 350])
    # min=300 >= WIDTH_PROCEED=250 → PROCEED
    assert zr.verdict() == "PROCEED"


def test_zone_report_width_min_median():
    zr = ZoneReport(table_id="T1", crop_widths=[100, 200, 300])
    assert zr.width_min == 100
    assert zr.width_median == 200.0


# ---------------------------------------------------------------------------
# analyse() — injected synthetic frames, no real video
# ---------------------------------------------------------------------------

# A simple 100x100 square polygon placed in a 400x300 frame.
_POLYGON = [(100, 80), (220, 80), (220, 200), (100, 200)]
_ZONE = TableZone("T1", _POLYGON)
_VIDEO = Path("dummy_video.mp4")


def _make_frame(h: int = 300, w: int = 400, value: int = 128) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_analyse_counts_frames():
    frames = [(float(i), _make_frame()) for i in range(5)]
    result = analyse(
        video_path=_VIDEO,
        zones=[_ZONE],
        _frames=iter(frames),
    )
    assert result.frames_sampled == 5


def test_analyse_one_zone_report():
    frames = [(float(i), _make_frame()) for i in range(3)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    assert len(result.zones) == 1
    assert result.zones[0].table_id == "T1"


def test_analyse_crop_width_consistent_across_frames():
    # All frames are the same size, so crop width should be identical each time.
    frames = [(float(i), _make_frame(300, 400)) for i in range(4)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    zr = result.zones[0]
    assert len(set(zr.crop_widths)) == 1   # all identical


def test_analyse_brightness_recorded():
    dark = _make_frame(value=10)
    bright = _make_frame(value=200)
    frames = [(0.0, dark), (1.0, bright)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    assert len(result.brightness_values) == 2
    assert min(result.brightness_values) < max(result.brightness_values)


def test_analyse_brightness_drift_warning_fires():
    dark = _make_frame(value=10)
    bright = _make_frame(value=250)
    frames = [(0.0, dark), (1.0, bright)]
    result = analyse(
        video_path=_VIDEO,
        zones=[_ZONE],
        brightness_drift_threshold=60.0,
        _frames=iter(frames),
    )
    assert result.brightness_warning is not None


def test_analyse_no_brightness_warning_when_stable():
    frames = [(float(i), _make_frame(value=120)) for i in range(5)]
    result = analyse(
        video_path=_VIDEO,
        zones=[_ZONE],
        brightness_drift_threshold=60.0,
        _frames=iter(frames),
    )
    assert result.brightness_warning is None


def test_analyse_sharpness_blur_warning_fires_on_uniform_frames():
    # Uniform colour → sharpness=0, well below any threshold
    frames = [(float(i), _make_frame(value=128)) for i in range(5)]
    result = analyse(
        video_path=_VIDEO,
        zones=[_ZONE],
        sharpness_blur_threshold=50.0,
        _frames=iter(frames),
    )
    assert result.sharpness_warning is not None


def test_analyse_sharpest_frame_is_stored():
    frames = [(float(i), _make_frame(value=128)) for i in range(3)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    assert result.zones[0].sharpest_frame is not None


def test_analyse_multiple_zones_all_reported():
    poly_b = [(220, 80), (340, 80), (340, 200), (220, 200)]
    zone_b = TableZone("T2", poly_b)
    frames = [(float(i), _make_frame(300, 400)) for i in range(3)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE, zone_b], _frames=iter(frames))
    assert len(result.zones) == 2
    ids = {zr.table_id for zr in result.zones}
    assert ids == {"T1", "T2"}


# ---------------------------------------------------------------------------
# format_report — basic smoke test (checks it runs and contains expected text)
# ---------------------------------------------------------------------------

def test_format_report_contains_table_id():
    frames = [(float(i), _make_frame()) for i in range(3)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    report = format_report(result)
    assert "T1" in report


def test_format_report_contains_verdict():
    frames = [(float(i), _make_frame()) for i in range(3)]
    result = analyse(video_path=_VIDEO, zones=[_ZONE], _frames=iter(frames))
    report = format_report(result)
    # Any valid verdict string should be present
    assert any(v in report for v in ("PROCEED", "USABLE", "MOVE_CLOSER", "NO_FRAMES"))


def test_format_report_shows_warning_when_drifting():
    dark = _make_frame(value=10)
    bright = _make_frame(value=250)
    result = analyse(
        video_path=_VIDEO, zones=[_ZONE],
        brightness_drift_threshold=60.0,
        _frames=iter([(0.0, dark), (1.0, bright)]),
    )
    report = format_report(result)
    assert "WARNINGS" in report or "lock camera" in report
