from __future__ import annotations

import numpy as np
import supervision as sv

from .detector import foot_points


class PersonTracker:
    """Gives each detected person a persistent id within one camera view."""

    def __init__(self):
        from trackers import ByteTrackTracker  # imported here so tests don't need it

        self._tracker = ByteTrackTracker()

    def update(self, boxes: np.ndarray) -> list[tuple[int, tuple[float, float]]]:
        """boxes: (N, 5) [x1, y1, x2, y2, conf]. Returns [(track_id, (foot_x, foot_y))]."""
        if len(boxes) == 0:
            dets = sv.Detections.empty()
        else:
            dets = sv.Detections(
                xyxy=boxes[:, :4].astype(float),
                confidence=boxes[:, 4].astype(float),
                class_id=np.zeros(len(boxes), dtype=int),
            )
        tracked = self._tracker.update(dets)  # call every sample, even when empty
        if tracked.tracker_id is None or len(tracked) == 0:
            return []
        feet = foot_points(tracked.xyxy)
        return [(int(tid), f) for tid, f in zip(tracked.tracker_id, feet)]