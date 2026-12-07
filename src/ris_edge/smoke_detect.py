import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import PersonDetector, foot_points
from .video import FrameSource


def main() -> None:
    video = sys.argv[1] if len(sys.argv) > 1 else "data/sample.mp4"
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    out_dir = Path("data/out")
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = PersonDetector()
    raw = detector.model.predict  # for the class-id check below
    seen_ids: set[int] = set()

    for i, (t, frame) in enumerate(FrameSource(video, sample_fps=1.0).frames()):
        if i >= max_frames:
            break
        start = time.perf_counter()
        boxes = detector.detect(frame)
        dt = time.perf_counter() - start

        all_det = raw(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=0.5)
        seen_ids.update(int(c) for c in np.unique(all_det.class_id))

        print(f"t={t:6.1f}s  people={len(boxes):2d}  {dt:.2f}s/frame")
        if i == 0:
            for x1, y1, x2, y2, conf in boxes:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            for fx, fy in foot_points(boxes):
                cv2.circle(frame, (int(fx), int(fy)), 5, (0, 0, 255), -1)
            cv2.imwrite(str(out_dir / "frame0.jpg"), frame)

    print("class ids seen in all detections:", sorted(seen_ids))


if __name__ == "__main__":
    main()