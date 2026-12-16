"""
preflight_check.py — check whether a footage clip is usable for classifier training.

Usage
-----
    python -m ris_edge.preflight_check data/sample.mp4 data/zones.json
    python -m ris_edge.preflight_check data/sample.mp4 data/zones.json --save-crops data/out/preflight

Checks performed
----------------
  - Video resolution and fps.
  - Per-zone crop width / height (min and median across sampled frames).
  - Width verdict: PROCEED / USABLE / MOVE_CLOSER (thresholds are constants, overridable via CLI).
  - Per-frame sharpness (variance of Laplacian) and mean brightness.
  - Drift warning if brightness range > BRIGHTNESS_DRIFT_WARN across sampled frames.
  - Blur warning if median sharpness < SHARPNESS_BLUR_WARN.
  - Optional: save one sample crop per zone (the sharpest frame kept).

Dependencies: OpenCV (already present), numpy (already present). No new libraries.
"""

from __future__ import annotations

import argparse
import logging
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .extract_crops import polygon_crop_rect, sample_video_frames
from .zones import TableZone, load_zones

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds — all in one place, overridable via CLI
# ---------------------------------------------------------------------------

WIDTH_PROCEED: int = 250        # px: crop width >= this → PROCEED
WIDTH_USABLE: int = 150         # px: crop width >= this → USABLE, else MOVE_CLOSER
BRIGHTNESS_DRIFT_WARN: float = 60.0   # range (max−min) of per-frame mean brightness
SHARPNESS_BLUR_WARN: float = 50.0     # median variance-of-Laplacian below this → blur warning


# ---------------------------------------------------------------------------
# Pure verdict and analysis logic (tested without video)
# ---------------------------------------------------------------------------

def width_verdict(width_px: int,
                  proceed_threshold: int = WIDTH_PROCEED,
                  usable_threshold: int = WIDTH_USABLE) -> str:
    """Return one of PROCEED / USABLE / MOVE_CLOSER based on crop width."""
    if width_px >= proceed_threshold:
        return "PROCEED"
    if width_px >= usable_threshold:
        return "USABLE (expect lower accuracy on small mess)"
    return "MOVE_CLOSER (or fewer tables per shot)"


def brightness_drift_warning(brightness_values: list[float],
                              threshold: float = BRIGHTNESS_DRIFT_WARN) -> str | None:
    """Return a warning string if brightness range exceeds threshold, else None."""
    if len(brightness_values) < 2:
        return None
    lo, hi = min(brightness_values), max(brightness_values)
    drift = hi - lo
    if drift > threshold:
        return (f"Brightness drift {drift:.1f} (min={lo:.1f} max={hi:.1f}) "
                f"> {threshold} — lock camera exposure before filming")
    return None


def sharpness_blur_warning(sharpness_values: list[float],
                            threshold: float = SHARPNESS_BLUR_WARN) -> str | None:
    """Return a warning string if median sharpness is below threshold, else None."""
    if not sharpness_values:
        return None
    med = statistics.median(sharpness_values)
    if med < threshold:
        return (f"Median sharpness {med:.1f} < {threshold} "
                "— check focus or reduce motion blur (slower shutter / higher fps)")
    return None


def frame_sharpness(frame_bgr: np.ndarray) -> float:
    """Return variance of Laplacian for a BGR frame (higher = sharper)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def frame_brightness(frame_bgr: np.ndarray) -> float:
    """Return mean pixel value across the frame (0–255)."""
    return float(np.mean(frame_bgr))


# ---------------------------------------------------------------------------
# Per-zone measurement
# ---------------------------------------------------------------------------

@dataclass
class ZoneReport:
    table_id: str
    crop_widths: list[int] = field(default_factory=list)
    crop_heights: list[int] = field(default_factory=list)
    sharpest_frame: np.ndarray | None = field(default=None, repr=False)
    sharpest_frame_time_s: float = 0.0

    @property
    def width_min(self) -> int | None:
        return min(self.crop_widths) if self.crop_widths else None

    @property
    def width_median(self) -> float | None:
        return statistics.median(self.crop_widths) if self.crop_widths else None

    @property
    def height_min(self) -> int | None:
        return min(self.crop_heights) if self.crop_heights else None

    @property
    def height_median(self) -> float | None:
        return statistics.median(self.crop_heights) if self.crop_heights else None

    def verdict(self, proceed_threshold: int = WIDTH_PROCEED,
                usable_threshold: int = WIDTH_USABLE) -> str:
        if self.width_min is None:
            return "NO_FRAMES"
        return width_verdict(self.width_min, proceed_threshold, usable_threshold)


@dataclass
class PreflightResult:
    video_path: Path
    frame_width: int
    frame_height: int
    fps: float
    frames_sampled: int
    zones: list[ZoneReport] = field(default_factory=list)
    brightness_values: list[float] = field(default_factory=list)
    sharpness_values: list[float] = field(default_factory=list)
    brightness_warning: str | None = None
    sharpness_warning: str | None = None

    def finalise(self, brightness_drift_threshold: float = BRIGHTNESS_DRIFT_WARN,
                 sharpness_blur_threshold: float = SHARPNESS_BLUR_WARN) -> None:
        """Compute derived warnings after all frames have been processed."""
        self.brightness_warning = brightness_drift_warning(
            self.brightness_values, brightness_drift_threshold)
        self.sharpness_warning = sharpness_blur_warning(
            self.sharpness_values, sharpness_blur_threshold)


# ---------------------------------------------------------------------------
# Main analysis function (injectable frame source for tests)
# ---------------------------------------------------------------------------

def analyse(
    video_path: Path,
    zones: list[TableZone],
    every_s: float = 2.0,
    padding: float = 0.10,
    proceed_threshold: int = WIDTH_PROCEED,
    usable_threshold: int = WIDTH_USABLE,
    brightness_drift_threshold: float = BRIGHTNESS_DRIFT_WARN,
    sharpness_blur_threshold: float = SHARPNESS_BLUR_WARN,
    _frames: Iterator[tuple[float, np.ndarray]] | None = None,  # injectable for tests
) -> PreflightResult:
    """Analyse a video clip against the given zones.

    _frames: if provided, used instead of sample_video_frames (allows tests to
    inject synthetic frames without touching disk or the real video reader).
    """
    zone_reports = {z.table_id: ZoneReport(table_id=z.table_id) for z in zones}
    zone_sharpness: dict[str, list[float]] = {z.table_id: [] for z in zones}

    # Read video metadata. When synthetic frames are injected (_frames is not None),
    # skip opening the real file and defer resolution to the first frame.
    if _frames is None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        fps = 25.0      # placeholder; overwritten from first frame below
        frame_w = 0
        frame_h = 0

    result = PreflightResult(
        video_path=video_path,
        frame_width=frame_w,
        frame_height=frame_h,
        fps=fps,
        frames_sampled=0,
    )

    frames = _frames if _frames is not None else sample_video_frames(video_path, every_s)

    for time_s, frame in frames:
        result.frames_sampled += 1
        h, w = frame.shape[:2]
        # Fill in resolution from the first frame when injected
        if result.frame_width == 0:
            result.frame_width = w
            result.frame_height = h
        result.brightness_values.append(frame_brightness(frame))
        sharpness = frame_sharpness(frame)
        result.sharpness_values.append(sharpness)

        for zone in zones:
            x1, y1, x2, y2 = polygon_crop_rect(zone.polygon, w, h, padding)
            crop_w = x2 - x1
            crop_h = y2 - y1
            rpt = zone_reports[zone.table_id]
            rpt.crop_widths.append(crop_w)
            rpt.crop_heights.append(crop_h)
            # Track the sharpest frame per zone for the optional crop save
            zs = zone_sharpness[zone.table_id]
            if not zs or sharpness > max(zs):
                crop = frame[y1:y2, x1:x2]
                rpt.sharpest_frame = crop
                rpt.sharpest_frame_time_s = time_s
            zs.append(sharpness)

    result.zones = list(zone_reports.values())
    result.finalise(brightness_drift_threshold, sharpness_blur_threshold)
    return result


# ---------------------------------------------------------------------------
# Formatting — pure, tested separately
# ---------------------------------------------------------------------------

def format_report(result: PreflightResult,
                  proceed_threshold: int = WIDTH_PROCEED,
                  usable_threshold: int = WIDTH_USABLE) -> str:
    """Return the full preflight report as a human-readable string."""
    lines: list[str] = []
    lines.append("=" * 62)
    lines.append(f"  Preflight: {result.video_path.name}")
    lines.append("=" * 62)
    lines.append(f"  Resolution : {result.frame_width}x{result.frame_height}")
    lines.append(f"  FPS        : {result.fps:.2f}")
    lines.append(f"  Frames sampled: {result.frames_sampled}")
    if result.sharpness_values:
        lines.append(f"  Sharpness  : median={statistics.median(result.sharpness_values):.1f}"
                     f"  min={min(result.sharpness_values):.1f}"
                     f"  max={max(result.sharpness_values):.1f}")
    if result.brightness_values:
        lines.append(f"  Brightness : mean={statistics.mean(result.brightness_values):.1f}"
                     f"  range={max(result.brightness_values)-min(result.brightness_values):.1f}")
    lines.append("")
    lines.append(f"  {'Table':<8} {'W-min':>6} {'W-med':>6} {'H-min':>6} {'H-med':>6}  Verdict")
    lines.append("  " + "-" * 58)
    for zr in result.zones:
        w_min  = f"{zr.width_min}"  if zr.width_min  is not None else "—"
        w_med  = f"{zr.width_median:.0f}" if zr.width_median is not None else "—"
        h_min  = f"{zr.height_min}" if zr.height_min is not None else "—"
        h_med  = f"{zr.height_median:.0f}" if zr.height_median is not None else "—"
        v = zr.verdict(proceed_threshold, usable_threshold)
        lines.append(f"  {zr.table_id:<8} {w_min:>6} {w_med:>6} {h_min:>6} {h_med:>6}  {v}")
    lines.append("")
    warnings = [w for w in (result.brightness_warning, result.sharpness_warning) if w]
    if warnings:
        lines.append("  WARNINGS:")
        for w in warnings:
            lines.append(f"    ⚠  {w}")
    else:
        lines.append("  No warnings.")
    lines.append("=" * 62)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(
        description="Preflight check: is a clip suitable for classifier training?")
    p.add_argument("video", help="video file to inspect")
    p.add_argument("zones", help="zones.json file for this clip")
    p.add_argument("--every-s", type=float, default=2.0,
                   help="sample one frame every N seconds (default 2)")
    p.add_argument("--padding", type=float, default=0.10,
                   help="crop padding fraction (default 0.10, same as extract_crops)")
    p.add_argument("--proceed-px", type=int, default=WIDTH_PROCEED,
                   help=f"crop width >= this → PROCEED (default {WIDTH_PROCEED})")
    p.add_argument("--usable-px", type=int, default=WIDTH_USABLE,
                   help=f"crop width >= this → USABLE (default {WIDTH_USABLE})")
    p.add_argument("--brightness-drift", type=float, default=BRIGHTNESS_DRIFT_WARN,
                   help=f"brightness range warning threshold (default {BRIGHTNESS_DRIFT_WARN})")
    p.add_argument("--sharpness-blur", type=float, default=SHARPNESS_BLUR_WARN,
                   help=f"median sharpness warning threshold (default {SHARPNESS_BLUR_WARN})")
    p.add_argument("--save-crops", default=None, metavar="DIR",
                   help="save one sample crop per zone (the sharpest frame) to this directory")
    args = p.parse_args()

    video_path = Path(args.video)
    zones = load_zones(args.zones)

    result = analyse(
        video_path=video_path,
        zones=zones,
        every_s=args.every_s,
        padding=args.padding,
        proceed_threshold=args.proceed_px,
        usable_threshold=args.usable_px,
        brightness_drift_threshold=args.brightness_drift,
        sharpness_blur_threshold=args.sharpness_blur,
    )

    print(format_report(result, args.proceed_px, args.usable_px))

    if args.save_crops:
        out_dir = Path(args.save_crops)
        out_dir.mkdir(parents=True, exist_ok=True)
        for zr in result.zones:
            if zr.sharpest_frame is not None:
                fname = out_dir / f"{zr.table_id}_sample.jpg"
                cv2.imwrite(str(fname), zr.sharpest_frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                log.info("Saved sample crop: %s", fname)


if __name__ == "__main__":
    main()
