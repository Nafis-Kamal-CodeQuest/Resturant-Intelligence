import sys

from .detector import PersonDetector
from .tracking import PersonTracker
from .video import FrameSource
from .zones import load_zones, point_in_polygon


def main() -> None:
    video = sys.argv[1] if len(sys.argv) > 1 else "data/sample.mp4"
    fps = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    max_s = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0

    zones = load_zones("data/zones.json")

    def zone_of(p):
        return next((z.table_id for z in zones if point_in_polygon(p, z.polygon)), "-")

    detector, tracker = PersonDetector(), PersonTracker()
    seen: set[int] = set()
    for t, frame in FrameSource(video, sample_fps=fps).frames():
        if t > max_s:
            break
        for tid, (x, y) in tracker.update(detector.detect(frame)):
            if tid not in seen:
                seen.add(tid)
                print(f"t={t:6.1f}s  new id {tid:3d}  feet=({x:4.0f},{y:4.0f})  table={zone_of((x, y))}")
    print("unique track ids over the clip:", len(seen))


if __name__ == "__main__":
    main()