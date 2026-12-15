"""
extract_crops.py — extract labelled table crops from training videos.

Usage
-----
    python -m ris_edge.extract_crops data/raw \\
        --zones-dir data/zones \\
        --out data/cleaning \\
        --every-s 2

Input video naming convention
------------------------------
    <session>_<table>_<state>_<n>.mp4
    state must be "clean" or "notclean"

Zones
-----
    <zones-dir>/<session>.json  — standard zones.json format

Crop
----
    Bounding rectangle of the table polygon + 10 % padding on each side.
    With --mask-outside (default on): pixels inside the rectangle but outside
    the polygon are filled with mid-gray (128) so the classifier sees only the
    table surface.

Person filtering
----------------
    Frames are skipped if any detected person box overlaps the padded crop
    rectangle (not just foot points inside the polygon).  This catches people
    whose feet are outside the polygon but whose body is over the table area.
    Pass --keep-people to disable.  PersonDetector is injectable so tests
    never load the model.

Near-duplicate filtering
------------------------
    A frame is skipped if its mean absolute pixel difference from the last
    kept frame (for the same video) is below --dup-threshold (default 4.0).
    The mask is applied before the dup-check, so masking is part of the
    similarity hash.

Output
------
    <out>/<session>/<label>/<session>_<table>_<t:.1f>s.jpg   JPEG quality 95
    <out>/manifest.csv   path, session, table, label, source_video, time_s

Libraries used
--------------
    OpenCV (Apache 2.0) — video reading, image crop, JPEG encode.
    numpy  (BSD-3)       — pixel difference calculation.
    No new libraries introduced.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from .zones import TableZone, load_zones

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pure logic — no model, no I/O (tested without the model)
# ---------------------------------------------------------------------------

@dataclass
class VideoMeta:
    session: str
    table: str
    label: str   # "clean" or "notclean"


_NAME_RE = re.compile(
    r"^(?P<session>.+?)_(?P<table>[^_]+)_(?P<state>clean|notclean)_\d+$",
    re.IGNORECASE,
)


def parse_video_name(stem: str) -> VideoMeta:
    """Parse '<session>_<table>_<state>_<n>' from a video file stem.

    Raises ValueError if the name does not match the convention.
    """
    m = _NAME_RE.match(stem)
    if m is None:
        raise ValueError(
            f"Video name {stem!r} does not match <session>_<table>_<state>_<n>. "
            "state must be 'clean' or 'notclean'."
        )
    return VideoMeta(
        session=m.group("session"),
        table=m.group("table"),
        label=m.group("state").lower(),
    )


def polygon_crop_rect(
    polygon: list[tuple[float, float]],
    frame_w: int,
    frame_h: int,
    padding: float = 0.10,
) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for the padded bounding box of a polygon,
    clamped to the frame dimensions.

    padding=0.10 means 10 % of the bounding-box width/height on each side.
    """
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    bx1, by1, bx2, by2 = min(xs), min(ys), max(xs), max(ys)
    pw = (bx2 - bx1) * padding
    ph = (by2 - by1) * padding
    x1 = max(0, int(bx1 - pw))
    y1 = max(0, int(by1 - ph))
    x2 = min(frame_w, int(bx2 + pw + 0.5))
    y2 = min(frame_h, int(by2 + ph + 0.5))
    return x1, y1, x2, y2


def mask_outside_polygon(
    crop: np.ndarray,
    polygon: list[tuple[float, float]],
    crop_x1: int,
    crop_y1: int,
    fill: int = 128,
) -> np.ndarray:
    """Return a copy of crop with pixels outside the polygon set to fill (mid-gray).

    polygon coords are in full-frame space; crop_x1/y1 are the top-left corner
    of the crop within the frame, used to translate them to crop-local space.
    """
    out = crop.copy()
    local_pts = np.array(
        [(x - crop_x1, y - crop_y1) for x, y in polygon],
        dtype=np.int32,
    )
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_pts], 255)
    out[mask == 0] = fill
    return out


def is_near_duplicate(
    frame: np.ndarray,
    reference: np.ndarray | None,
    threshold: float,
) -> bool:
    """True if mean absolute pixel difference between frame and reference is
    below threshold.  Returns False when reference is None (first frame kept).
    """
    if reference is None:
        return False
    diff = np.mean(np.abs(frame.astype(np.float32) - reference.astype(np.float32)))
    return float(diff) < threshold


def sample_video_frames(
    path: Path,
    every_s: float,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_s, frame_bgr) sampled at approximately every_s intervals."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_s))
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                yield frame_idx / fps, frame
            frame_idx += 1
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Detector protocol — injectable so tests never touch the model
# ---------------------------------------------------------------------------

class _DetectorProtocol:
    """Structural type: any object with detect(frame_bgr) -> ndarray."""
    def detect(self, frame_bgr: np.ndarray) -> np.ndarray: ...  # pragma: no cover


def _box_overlaps_rect(
    box: np.ndarray,
    crop_rect: tuple[int, int, int, int],
) -> bool:
    """True if detection box [x1,y1,x2,y2,...] overlaps the crop rectangle."""
    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    rx1, ry1, rx2, ry2 = crop_rect
    return bx1 < rx2 and bx2 > rx1 and by1 < ry2 and by2 > ry1


def _any_person_overlaps_crop(
    detector: _DetectorProtocol,
    frame_bgr: np.ndarray,
    crop_rect: tuple[int, int, int, int],
) -> bool:
    """True if any detected person box overlaps the padded crop rectangle."""
    boxes = detector.detect(frame_bgr)
    if len(boxes) == 0:
        return False
    return any(_box_overlaps_rect(b, crop_rect) for b in boxes)


# ---------------------------------------------------------------------------
# Per-video processing
# ---------------------------------------------------------------------------

@dataclass
class CropRecord:
    path: str          # relative to out_dir
    session: str
    table: str
    label: str
    source_video: str  # filename only
    time_s: float


@dataclass
class ProcessStats:
    kept: int = 0
    skipped_people: int = 0
    skipped_dup: int = 0
    crop_sizes: list = field(default_factory=list)   # list of (h, w) for kept crops
    source_frame_size: tuple[int, int] | None = None  # (h, w) of first seen frame


def process_video(
    video_path: Path,
    zone: TableZone,
    out_dir: Path,
    meta: VideoMeta,
    every_s: float,
    dup_threshold: float,
    detector: _DetectorProtocol | None,
    keep_people: bool,
    padding: float = 0.10,
    mask_outside: bool = True,
) -> tuple[list[CropRecord], ProcessStats]:
    """Sample one video, skip people/duplicates, save crops, return (records, stats)."""
    dest = out_dir / meta.session / meta.label
    dest.mkdir(parents=True, exist_ok=True)

    records: list[CropRecord] = []
    stats = ProcessStats()
    last_kept: np.ndarray | None = None

    for time_s, frame in sample_video_frames(video_path, every_s):
        h, w = frame.shape[:2]
        if stats.source_frame_size is None:
            stats.source_frame_size = (h, w)

        x1, y1, x2, y2 = polygon_crop_rect(zone.polygon, w, h, padding)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            log.warning("Empty crop at %.1fs in %s — skipping", time_s, video_path.name)
            continue

        # Person filter — skip if any box overlaps the padded crop rectangle
        if not keep_people and detector is not None:
            if _any_person_overlaps_crop(detector, frame, (x1, y1, x2, y2)):
                log.debug("Person overlaps crop at %.1fs — skipping", time_s)
                stats.skipped_people += 1
                continue

        # Apply polygon mask before dup-check so the mask is part of the similarity hash
        if mask_outside:
            crop = mask_outside_polygon(crop, zone.polygon, x1, y1)

        # Near-duplicate filter
        if is_near_duplicate(crop, last_kept, dup_threshold):
            log.debug("Near-duplicate at %.1fs — skipping", time_s)
            stats.skipped_dup += 1
            continue

        # Save
        fname = f"{meta.session}_{meta.table}_{time_s:.1f}s.jpg"
        fpath = dest / fname
        cv2.imwrite(str(fpath), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        last_kept = crop
        stats.kept += 1
        stats.crop_sizes.append((crop.shape[0], crop.shape[1]))

        rel = str(fpath.relative_to(out_dir))
        records.append(CropRecord(
            path=rel,
            session=meta.session,
            table=meta.table,
            label=meta.label,
            source_video=video_path.name,
            time_s=time_s,
        ))

    return records, stats


# ---------------------------------------------------------------------------
# Contact sheet
# ---------------------------------------------------------------------------

def make_contact_sheet(
    image_paths: list[Path],
    out_path: Path,
    max_crops: int = 30,
    tile_w: int = 240,
    tile_h: int = 180,
    cols: int | None = None,
    border: int = 4,
    bg: tuple[int, int, int] = (30, 30, 30),
    jpeg_quality: int = 90,
) -> Path:
    """Arrange up to max_crops images in a grid and save to out_path."""
    paths = image_paths[:max_crops]
    if not paths:
        raise ValueError("No images to arrange in contact sheet.")

    n = len(paths)
    if cols is None:
        cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    cell_w = tile_w + border
    cell_h = tile_h + border + 16   # 16 px for the label strip
    sheet_w = cols * cell_w + border
    sheet_h = rows * cell_h + border

    sheet = np.full((sheet_h, sheet_w, 3), bg, dtype=np.uint8)

    for idx, path in enumerate(paths):
        img = cv2.imread(str(path))
        if img is None:
            log.warning("Could not read %s for contact sheet — using blank tile", path)
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        row, col = divmod(idx, cols)
        x = border + col * cell_w
        y = border + row * cell_h

        sheet[y:y + tile_h, x:x + tile_w] = img
        label = path.stem[-22:] if len(path.stem) > 22 else path.stem
        cv2.putText(
            sheet, label,
            (x, y + tile_h + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1, cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    log.info("Contact sheet (%dx%d, %d tiles) -> %s", sheet_w, sheet_h, n, out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(
        description="Extract labelled table crops from training videos."
    )
    p.add_argument("raw_dir", help="directory of input .mp4 files")
    p.add_argument("--zones-dir", required=True,
                   help="directory containing <session>.json zone files")
    p.add_argument("--out", required=True, help="output root directory")
    p.add_argument("--every-s", type=float, default=2.0,
                   help="sample one frame every N video seconds (default 2)")
    p.add_argument("--dup-threshold", type=float, default=4.0,
                   help="skip frame if mean abs pixel diff from last kept is below this "
                        "(default 4.0; 0 disables)")
    p.add_argument("--keep-people", action="store_true",
                   help="do not skip frames that contain a person in the zone")
    p.add_argument("--label", default=None,
                   help="override the label for all videos (useful with sample.mp4)")
    p.add_argument("--padding", type=float, default=0.10,
                   help="fractional padding around the polygon bounding box (default 0.10)")
    p.add_argument("--mask-outside", dest="mask_outside", action="store_true", default=True,
                   help="fill pixels outside the table polygon with mid-gray (default: on)")
    p.add_argument("--no-mask-outside", dest="mask_outside", action="store_false",
                   help="disable polygon masking (save raw crop rectangle)")
    p.add_argument("--contact-sheet", default=None, metavar="PATH",
                   help="save a contact sheet of up to 30 crops to this path")
    args = p.parse_args()

    raw_dir = Path(args.raw_dir)
    zones_dir = Path(args.zones_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(raw_dir.glob("*.mp4"))
    if not videos:
        log.warning("No .mp4 files found in %s", raw_dir)
        return

    detector: _DetectorProtocol | None = None
    if not args.keep_people:
        from .detector import PersonDetector
        detector = PersonDetector()

    all_records: list[CropRecord] = []
    counts: dict[str, dict[str, int]] = {}
    total_skipped_people = 0
    total_skipped_dup = 0
    all_crop_sizes: list[tuple[int, int]] = []
    first_frame_size: tuple[int, int] | None = None

    for video_path in videos:
        try:
            meta = parse_video_name(video_path.stem)
        except ValueError as e:
            log.warning("Skipping %s: %s", video_path.name, e)
            continue

        if args.label:
            meta = VideoMeta(meta.session, meta.table, args.label)

        zone_file = zones_dir / f"{meta.session}.json"
        if not zone_file.exists():
            log.warning("No zone file for session %r (%s) — skipping %s",
                        meta.session, zone_file, video_path.name)
            continue

        zones = load_zones(zone_file)
        zone_map = {z.table_id: z for z in zones}
        if meta.table not in zone_map:
            log.warning("Table %r not found in %s — skipping %s",
                        meta.table, zone_file, video_path.name)
            continue

        log.info("Processing %s  session=%s table=%s label=%s",
                 video_path.name, meta.session, meta.table, meta.label)
        records, stats = process_video(
            video_path=video_path,
            zone=zone_map[meta.table],
            out_dir=out_dir,
            meta=meta,
            every_s=args.every_s,
            dup_threshold=args.dup_threshold,
            detector=detector,
            keep_people=args.keep_people,
            padding=args.padding,
            mask_outside=args.mask_outside,
        )
        log.info("  kept=%d  skipped_people=%d  skipped_dup=%d",
                 stats.kept, stats.skipped_people, stats.skipped_dup)
        all_records.extend(records)
        all_crop_sizes.extend(stats.crop_sizes)
        if first_frame_size is None:
            first_frame_size = stats.source_frame_size
        counts.setdefault(meta.session, {})
        counts[meta.session][meta.label] = (
            counts[meta.session].get(meta.label, 0) + len(records)
        )
        total_skipped_people += stats.skipped_people
        total_skipped_dup += stats.skipped_dup

    # Write manifest
    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["path", "session", "table", "label", "source_video", "time_s"]
        )
        writer.writeheader()
        for r in all_records:
            writer.writerow({
                "path": r.path,
                "session": r.session,
                "table": r.table,
                "label": r.label,
                "source_video": r.source_video,
                "time_s": f"{r.time_s:.3f}",
            })

    # Summary
    print(f"\n{len(all_records)} crops kept"
          f"  |  {total_skipped_people} skipped (people)"
          f"  |  {total_skipped_dup} skipped (near-dup)")
    print(f"Manifest: {manifest_path}")
    for session, labels in sorted(counts.items()):
        total = sum(labels.values())
        breakdown = "  ".join(f"{lbl}={n}" for lbl, n in sorted(labels.items()))
        print(f"  {session}: {total} ({breakdown})")

    # Crop size report (task B2)
    if all_crop_sizes:
        areas = sorted(h * w for h, w in all_crop_sizes)
        n = len(areas)
        median_area = areas[n // 2] if n % 2 else (areas[n // 2 - 1] + areas[n // 2]) // 2
        fh, fw = first_frame_size if first_frame_size else (0, 0)
        print(f"\nCrop sizes (px²): min={areas[0]}  median={median_area}  max={areas[-1]}"
              f"  |  source frame: {fw}×{fh}")

    if args.contact_sheet and all_records:
        sheet_path = Path(args.contact_sheet)
        crop_paths = [out_dir / r.path for r in all_records]
        make_contact_sheet(crop_paths, sheet_path)
        print(f"Contact sheet: {sheet_path}")


if __name__ == "__main__":
    main()
