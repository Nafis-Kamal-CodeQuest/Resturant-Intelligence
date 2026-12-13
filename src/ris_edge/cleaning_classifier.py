"""
cleaning_classifier.py — inference wrapper for the trained cleaning classifier.

The CleaningClassifier loads the joblib model saved by train_cleaning.py and
exposes a single predict() method that returns (label, confidence) or None
when confidence is below the threshold.

A StubCleaningClassifier with the same interface is provided for tests and
for the pipeline when no trained model is available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .train_cleaning import FEATURE_DIM, IMG_SIZE, LABEL_NAMES


def _preprocess_single(image_bgr: np.ndarray) -> np.ndarray:
    """BGR image -> (1, 3, 224, 224) float32 batch ready for the backbone."""
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = cv2.resize(image_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - mean) / std          # (H, W, 3)
    return img.transpose(2, 0, 1)[np.newaxis]   # (1, 3, H, W)


class CleaningClassifier:
    """Load a saved cleaning model and classify single crop images.

    Parameters
    ----------
    model_path:
        Path to the ``cleaning_head.joblib`` file saved by train_cleaning.py.
    threshold:
        Minimum confidence for a verdict.  predict() returns None when the
        winning class probability is below this value.
    backbone_fn:
        Injectable feature extractor: (N, 3, 224, 224) float32 -> (N, D)
        float32.  Defaults to the same MobileNetV3-Small used during
        training.  Pass a stub in tests to avoid loading the model.
    """

    def __init__(
        self,
        model_path: Path,
        threshold: float = 0.7,
        backbone_fn: Callable | None = None,
    ):
        import joblib
        self._clf = joblib.load(model_path)
        self.threshold = threshold
        self._backbone_fn: Callable | None = backbone_fn

    def _get_backbone(self) -> Callable:
        if self._backbone_fn is None:
            from .train_cleaning import _default_backbone_fn
            self._backbone_fn = _default_backbone_fn()
        return self._backbone_fn

    def predict(self, image_bgr: np.ndarray) -> tuple[str, float] | None:
        """Classify one BGR image.

        Returns
        -------
        (label, confidence)  if confidence >= threshold
        None                 if no confident verdict (pass to state machine as None)
        """
        batch = _preprocess_single(image_bgr)              # (1, 3, 224, 224)
        feats = self._get_backbone()(batch)                 # (1, D)
        d = min(feats.shape[1], FEATURE_DIM)
        feat_vec = np.zeros((1, FEATURE_DIM), dtype=np.float32)
        feat_vec[0, :d] = feats[0, :d]

        proba = self._clf.predict_proba(feat_vec)[0]        # (2,)
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
        if confidence < self.threshold:
            return None
        return LABEL_NAMES[idx], confidence


# ---------------------------------------------------------------------------
# Stub — same interface, no model, for tests and pipeline smoke runs
# ---------------------------------------------------------------------------

class StubCleaningClassifier:
    """Returns a fixed label and confidence.  No model needed.

    Parameters
    ----------
    label:      always-returned label ("clean" or "notclean").
    confidence: always-returned confidence.
    threshold:  if confidence < threshold, predict() returns None.
    """

    def __init__(
        self,
        label: str = "clean",
        confidence: float = 0.9,
        threshold: float = 0.7,
    ):
        if label not in LABEL_NAMES:
            raise ValueError(f"label must be one of {LABEL_NAMES}, got {label!r}")
        self._label = label
        self._confidence = confidence
        self.threshold = threshold

    def predict(self, image_bgr: np.ndarray) -> tuple[str, float] | None:
        """Return (label, confidence) or None when below threshold."""
        if self._confidence < self.threshold:
            return None
        return self._label, self._confidence
