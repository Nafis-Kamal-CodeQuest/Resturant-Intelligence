import argparse
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .detector import PersonDetector, foot_points
from .event_log import JsonlEventLog
from .pipeline import TablePipeline
from .state_machine import StateConfig
from .tracking import PersonTracker
from .video import FrameSource
from .zones import load_zones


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
                   help="RTSP: consecutive failed connects before giving up (default: retry forever)")
    p.add_argument("--track", action="store_true",
                   help="count tracked people (ByteTrack) instead of raw detections")
    p.add_argument("--reverse", action="store_true",
                   help="replay the clip's detections backwards (tests the leave path)")
    p.add_argument("--cleaning", action="store_true", default=False,
                   help="enable cleaning detection (pending-verdict sub-state); "
                        "requires a classifier to pass clean_observations to the pipeline")
    p.add_argument("--verbose", action="store_true",
                   help="print people count per table at every sample")
    args = p.parse_args()
    if args.reverse and args.track:
        p.error("--reverse cannot be combined with --track")

    Path(args.out).unlink(missing_ok=True)  # fresh log each run
    log = JsonlEventLog(args.out)
    pipeline = TablePipeline(
        load_zones(args.zones), args.location,
        StateConfig(
            seat_confirm_s=args.seat_s,
            leave_confirm_s=args.leave_s,
            cleaning_enabled=args.cleaning,
        ),
    )
    # Load the model before opening the camera so the stream isn't running
    # unread during the ~6 s model initialisation.
    detector = PersonDetector()
    tracker = PersonTracker() if args.track else None
    source = FrameSource(
        args.video, args.sample_fps,
        max_retries=args.max_retries,
        on_online=lambda t, outage_s: pipeline.reset_pending(),  # no timers across an outage
    )

    def points_stream():
        for t, frame in source.frames():
            if args.max_seconds is not None and t > args.max_seconds:
                break
            boxes = detector.detect(frame)
            if tracker is not None:
                pts = [feet for _, feet in tracker.update(boxes)]
            else:
                pts = foot_points(boxes)
            yield t, pts

    stream = points_stream()
    if args.reverse:
        samples = list(stream)
        if not samples:
            raise SystemExit("No frames were read from the video")
        t_max = samples[-1][0]
        stream = ((t_max - t, pts) for t, pts in reversed(samples))

    start = datetime.now(timezone.utc)
    total = 0
    last_t = 0.0
    try:
        for t, pts in stream:
            last_t = t
            if args.verbose:
                counts = {z.table_id: z.count_inside(pts) for z in pipeline.zones}
                print(f"[{t:7.1f}s] people={len(pts):2d}  per table: {counts}")
            events = pipeline.process(start + timedelta(seconds=t), pts)
            log.append(events)
            total += len(events)
            for e in events:
                extra = f" {e.payload}" if e.payload else ""
                print(f"[{t:7.1f}s] {e.table_id:>3}  {e.type}{extra}")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except ConnectionError as e:
        print(f"\nStopped: {e}")

    print(f"\n{total} events written to {args.out}")
    print("final states:", pipeline.states())
    now = start + timedelta(seconds=last_t)
    for tid, (state, secs) in pipeline.status(now).items():
        print(f"  {tid:>3}: {state:<14} for {secs:6.1f}s")


if __name__ == "__main__":
    main()