import argparse
import logging
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .detector import PersonDetector, foot_points
from .event_log import JsonlEventLog
from .extract_crops import mask_outside_polygon, polygon_crop_rect
from .pipeline import TablePipeline
from .state_machine import StateConfig
from .tracking import PersonTracker
from .video import FrameSource
from .zones import load_zones, TableZone

log = logging.getLogger(__name__)


def _build_classifier(args):
    """Return a classifier object or None, based on CLI flags."""
    if not args.cleaning:
        return None
    if args.classifier_stub:
        from .cleaning_classifier import StubCleaningClassifier
        label, _, conf_str = args.classifier_stub.partition(":")
        confidence = float(conf_str) if conf_str else 0.9
        if label == "none":
            # Stub that always returns None (no verdict) — exercises timeout path
            return StubCleaningClassifier(label="clean", confidence=0.0, threshold=1.0)
        return StubCleaningClassifier(label=label, confidence=confidence)
    if args.classifier_model:
        from .cleaning_classifier import CleaningClassifier
        return CleaningClassifier(Path(args.classifier_model))
    warnings.warn(
        "--cleaning is enabled but no classifier was given "
        "(--classifier-model or --classifier-stub).  Every pending table will "
        "wait for classify_timeout_s then fall through to needs_cleaning.",
        stacklevel=2,
    )
    return None


def _crop_and_classify(classifier, frame, zone: TableZone, padding: float = 0.10):
    """Return predict() result for the table crop, or None if no classifier."""
    if classifier is None:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = polygon_crop_rect(zone.polygon, w, h, padding)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = mask_outside_polygon(crop, zone.polygon, x1, y1)
    result = classifier.predict(crop)
    # result is (label, confidence) or None
    if result is None:
        return None
    label, _ = result
    return label == "clean"   # True = clean, False = notclean


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?", default="data/sample.mp4",
                   help="video file, or an rtsp:// URL")
    p.add_argument("--zones", default="data/zones.json")
    p.add_argument("--out", default="data/out/events.jsonl")
    p.add_argument("--sample-fps", type=float, default=1.0)
    p.add_argument("--seat-s", type=float, default=10.0)
    p.add_argument("--leave-s", type=float, default=60.0)
    p.add_argument("--location", default="loc_001")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--max-retries", type=int, default=None,
                   help="RTSP: consecutive failed connects before giving up "
                        "(default: retry forever)")
    p.add_argument("--track", action="store_true",
                   help="count tracked people (ByteTrack) instead of raw detections")
    p.add_argument("--reverse", action="store_true",
                   help="replay the clip's detections backwards (tests the leave path)")
    p.add_argument("--cleaning", action="store_true", default=False,
                   help="enable cleaning detection (pending-verdict sub-state)")
    p.add_argument("--classifier-model", default=None, metavar="PATH",
                   help="path to cleaning_head.joblib produced by train_cleaning.py")
    p.add_argument("--classifier-stub", default=None,
                   metavar="clean|notclean|none[:CONF]",
                   help="use a stub classifier for testing: 'clean', 'notclean', "
                        "'none' (always returns no verdict), optionally with "
                        "confidence e.g. 'clean:0.95'")
    p.add_argument("--verbose", action="store_true",
                   help="print people count per table at every sample")
    args = p.parse_args()
    if args.reverse and args.track:
        p.error("--reverse cannot be combined with --track")
    if args.classifier_model and args.classifier_stub:
        p.error("--classifier-model and --classifier-stub are mutually exclusive")

    zones = load_zones(args.zones)
    zone_map = {z.table_id: z for z in zones}

    Path(args.out).unlink(missing_ok=True)  # fresh log each run
    event_log = JsonlEventLog(args.out)
    pipeline = TablePipeline(
        zones, args.location,
        StateConfig(
            seat_confirm_s=args.seat_s,
            leave_confirm_s=args.leave_s,
            cleaning_enabled=args.cleaning,
        ),
    )

    classifier = _build_classifier(args)

    # Load the person detector before opening the camera so the stream isn't
    # running unread during the ~6 s model initialisation.
    detector = PersonDetector()
    tracker = PersonTracker() if args.track else None
    source = FrameSource(
        args.video, args.sample_fps,
        max_retries=args.max_retries,
        on_online=lambda t, outage_s: pipeline.reset_pending(),
    )

    def frames_stream():
        for t, frame in source.frames():
            if args.max_seconds is not None and t > args.max_seconds:
                break
            yield t, frame

    def points_from_frame(frame):
        boxes = detector.detect(frame)
        if tracker is not None:
            return [feet for _, feet in tracker.update(boxes)]
        return foot_points(boxes)

    raw_stream = frames_stream()
    if args.reverse:
        all_frames = list(raw_stream)
        if not all_frames:
            raise SystemExit("No frames were read from the video")
        t_max = all_frames[-1][0]
        raw_stream = ((t_max - t, frame) for t, frame in reversed(all_frames))

    start = datetime.now(timezone.utc)
    total = 0
    last_t = 0.0

    try:
        for t, frame in raw_stream:
            last_t = t
            pts = points_from_frame(frame)

            if args.verbose:
                counts = {z.table_id: z.count_inside(pts) for z in zones}
                print(f"[{t:7.1f}s] people={len(pts):2d}  per table: {counts}")

            # Build clean_observations only for tables the pipeline is waiting on
            clean_observations: dict[str, bool | None] = {}
            if classifier is not None:
                for tid in pipeline.wants_observations():
                    zone = zone_map.get(tid)
                    if zone is not None:
                        clean_observations[tid] = _crop_and_classify(
                            classifier, frame, zone
                        )

            now = start + timedelta(seconds=t)
            events = pipeline.process(now, pts, clean_observations or None)
            event_log.append(events)
            total += len(events)
            for e in events:
                extra = f" {e.payload}" if e.payload else ""
                print(f"[{t:7.1f}s] {e.table_id:>3}  {e.type}{extra}")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    except ConnectionError as exc:
        print(f"\nStopped: {exc}")

    print(f"\n{total} events written to {args.out}")
    print("final states:", pipeline.states())
    now = start + timedelta(seconds=last_t)
    for tid, (state, secs) in pipeline.status(now).items():
        print(f"  {tid:>3}: {state:<14} for {secs:6.1f}s")


if __name__ == "__main__":
    main()
