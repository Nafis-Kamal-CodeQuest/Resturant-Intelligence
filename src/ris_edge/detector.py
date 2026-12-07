from __future__ import annotations

import cv2
import numpy as np

# Person class id in RF-DETR's COCO labels. Unverified: the smoke script prints
# the class ids it sees so you can confirm.
PERSON_CLASS_ID = 1


def foot_points(boxes: np.ndarray) -> list[tuple[float, float]]:
    """Bottom-center of each (x1, y1, x2, y2, ...) box: where a person touches the floor."""
    return [((float(b[0]) + float(b[2])) / 2, float(b[3])) for b in boxes]


class PersonDetector:
    def __init__(self, threshold: float = 0.5):
        from rfdetr import RFDETRNano  # imported here so tests don't load the model

        self.model = RFDETRNano()  # downloads pretrained weights on first run
        self.threshold = threshold

    def detect(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Returns an (N, 5) array of [x1, y1, x2, y2, confidence] for people."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        det = self.model.predict(rgb, threshold=self.threshold)
        keep = det.class_id == PERSON_CLASS_ID
        return np.hstack([det.xyxy[keep], det.confidence[keep][:, None]])