"""
Tests for train_cleaning.py and cleaning_classifier.py.

No real model is loaded anywhere in this file.
- The backbone is replaced by a stub that returns random fixed-seed vectors.
- Images are tiny solid-colour JPEGs created in tmp_path.
- The CleaningClassifier is tested by injecting the same stub backbone and
  a minimal joblib-compatible sklearn Pipeline fit on the stub features.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ris_edge.train_cleaning import (
    FEATURE_DIM,
    LABEL_NAMES,
    extract_features,
    load_manifest,
    main,
    preprocess_single,
    session_split,
    train_head,
)
from ris_edge.cleaning_classifier import (
    StubCleaningClassifier,
    CleaningClassifier,
    _preprocess_single,   # alias kept for backward-compat; points to preprocess_single
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)


def _stub_backbone(batch: np.ndarray) -> np.ndarray:
    """Return deterministic pseudo-random features; never loads torchvision."""
    n = batch.shape[0]
    rng = np.random.default_rng(42)
    return rng.random((n, FEATURE_DIM)).astype(np.float32)


def _make_image(path: Path, color: tuple[int, int, int] = (128, 64, 32)) -> None:
    """Save a tiny solid-colour BGR JPEG to path."""
    img = np.full((32, 32, 3), color, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _make_manifest(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a manifest.csv with the given rows; create the image files too."""
    manifest = tmp_path / "manifest.csv"
    fieldnames = ["path", "session", "table", "label", "source_video", "time_s"]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            img_path = tmp_path / r["path"]
            _make_image(img_path)
            writer.writerow(r)
    return manifest


def _default_rows(tmp_path: Path, n_per_session: int = 6) -> list[dict]:
    """Three sessions (s1 clean, s2 notclean, s3 mixed) with n_per_session rows each."""
    rows = []
    for sess, label in [("s1", "clean"), ("s2", "notclean")]:
        for i in range(n_per_session):
            rows.append({
                "path": f"{sess}/clean/{sess}_T1_{i}.jpg",
                "session": sess,
                "table": "T1",
                "label": label,
                "source_video": f"{sess}_T1_clean_1.mp4",
                "time_s": str(float(i * 2)),
            })
    # s3 is the holdout — has both labels
    for i in range(n_per_session // 2):
        rows.append({
            "path": f"s3/clean/s3_T1_{i}.jpg",
            "session": "s3", "table": "T1", "label": "clean",
            "source_video": "s3_T1_clean_1.mp4", "time_s": str(float(i * 2)),
        })
    for i in range(n_per_session // 2):
        rows.append({
            "path": f"s3/notclean/s3_T1_{i}.jpg",
            "session": "s3", "table": "T1", "label": "notclean",
            "source_video": "s3_T1_notclean_1.mp4", "time_s": str(float(i * 2)),
        })
    return rows


# ---------------------------------------------------------------------------
# load_manifest
# ---------------------------------------------------------------------------

def test_load_manifest_reads_all_valid_rows(tmp_path):
    rows = _default_rows(tmp_path)
    manifest = _make_manifest(tmp_path, rows)
    loaded = load_manifest(manifest)
    assert len(loaded) == len(rows)


def test_load_manifest_skips_unknown_labels(tmp_path):
    rows = _default_rows(tmp_path)
    rows[0]["label"] = "ambiguous"   # should be skipped
    manifest = _make_manifest(tmp_path, rows)
    loaded = load_manifest(manifest)
    assert len(loaded) == len(rows) - 1


# ---------------------------------------------------------------------------
# session_split
# ---------------------------------------------------------------------------

def test_session_split_separates_correctly(tmp_path):
    rows = _default_rows(tmp_path)
    manifest = _make_manifest(tmp_path, rows)
    all_rows = load_manifest(manifest)
    train, test = session_split(all_rows, ["s3"])
    train_sessions = {r["session"] for r in train}
    test_sessions  = {r["session"] for r in test}
    assert train_sessions == {"s1", "s2"}
    assert test_sessions  == {"s3"}


def test_session_split_no_overlap(tmp_path):
    rows = _default_rows(tmp_path)
    manifest = _make_manifest(tmp_path, rows)
    all_rows = load_manifest(manifest)
    train, test = session_split(all_rows, ["s3"])
    train_ids = {id(r) for r in train}
    test_ids  = {id(r) for r in test}
    assert train_ids.isdisjoint(test_ids)


def test_session_split_leakage_raises(tmp_path):
    """If the same image path appears under both a train session and a holdout
    session, session_split must fail loudly."""
    rows = _default_rows(tmp_path)
    # Duplicate one s1 path under s3 (the holdout) — same file, two sessions.
    s1_row = next(r for r in rows if r["session"] == "s1")
    duplicate = {**s1_row, "session": "s3"}
    rows.append(duplicate)
    manifest = _make_manifest(tmp_path, rows)
    all_rows = load_manifest(manifest)
    with pytest.raises(ValueError, match="leakage"):
        session_split(all_rows, ["s3"])


def test_session_split_empty_train_raises(tmp_path):
    rows = _default_rows(tmp_path)
    manifest = _make_manifest(tmp_path, rows)
    all_rows = load_manifest(manifest)
    with pytest.raises(ValueError, match="No training rows"):
        session_split(all_rows, ["s1", "s2", "s3"])


def test_session_split_missing_holdout_raises(tmp_path):
    rows = _default_rows(tmp_path)
    manifest = _make_manifest(tmp_path, rows)
    all_rows = load_manifest(manifest)
    with pytest.raises(ValueError, match="No test rows"):
        session_split(all_rows, ["s99"])


# ---------------------------------------------------------------------------
# extract_features (stub backbone — no torchvision)
# ---------------------------------------------------------------------------

def test_extract_features_shape(tmp_path):
    paths = []
    for i in range(5):
        p = tmp_path / f"img_{i}.jpg"
        _make_image(p)
        paths.append(p)
    feats = extract_features(paths, batch_size=3, backbone_fn=_stub_backbone)
    assert feats.shape == (5, FEATURE_DIM)
    assert feats.dtype == np.float32


def test_extract_features_batches_correctly(tmp_path):
    """batch_size < n must still return all rows."""
    paths = []
    for i in range(7):
        p = tmp_path / f"img_{i}.jpg"
        _make_image(p)
        paths.append(p)
    feats = extract_features(paths, batch_size=2, backbone_fn=_stub_backbone)
    assert feats.shape[0] == 7


# ---------------------------------------------------------------------------
# Full main() pipeline — stub backbone, synthetic manifest
# ---------------------------------------------------------------------------

def test_main_runs_and_saves_artifacts(tmp_path):
    rows = _default_rows(tmp_path, n_per_session=8)
    manifest = _make_manifest(tmp_path, rows)
    out_dir = tmp_path / "models"

    metrics = main(
        manifest_path=manifest,
        holdout_sessions=["s3"],
        out_dir=out_dir,
        batch_size=4,
        backbone_fn=_stub_backbone,
    )

    assert (out_dir / "cleaning_head.joblib").exists()
    assert (out_dir / "metrics.json").exists()


def test_main_metrics_json_shape(tmp_path):
    rows = _default_rows(tmp_path, n_per_session=8)
    manifest = _make_manifest(tmp_path, rows)
    out_dir = tmp_path / "models"

    main(
        manifest_path=manifest,
        holdout_sessions=["s3"],
        out_dir=out_dir,
        batch_size=4,
        backbone_fn=_stub_backbone,
    )

    data = json.loads((out_dir / "metrics.json").read_text())
    for split in ("train", "test"):
        m = data[split]
        assert "accuracy" in m
        assert "per_class" in m
        assert set(m["per_class"].keys()) == {"clean", "notclean"}
        assert "confusion_matrix" in m
        assert "per_session_accuracy" in m
        for cls_m in m["per_class"].values():
            assert set(cls_m.keys()) == {"precision", "recall", "f1", "support"}


def test_main_test_metrics_cover_holdout_sessions(tmp_path):
    rows = _default_rows(tmp_path, n_per_session=8)
    manifest = _make_manifest(tmp_path, rows)
    out_dir = tmp_path / "models"

    metrics = main(
        manifest_path=manifest,
        holdout_sessions=["s3"],
        out_dir=out_dir,
        batch_size=4,
        backbone_fn=_stub_backbone,
    )

    # per_session_accuracy must contain exactly the holdout session(s)
    per_sess = metrics["test"]["per_session_accuracy"]
    assert set(per_sess.keys()) == {"s3"}


def test_main_leakage_raises(tmp_path):
    """main() must propagate the leakage error from session_split."""
    rows = _default_rows(tmp_path, n_per_session=6)
    # Inject a path that appears in both s1 (train) and s3 (holdout).
    s1_row = next(r for r in rows if r["session"] == "s1")
    duplicate = {**s1_row, "session": "s3"}
    rows.append(duplicate)
    manifest = _make_manifest(tmp_path, rows)
    out_dir = tmp_path / "models"
    with pytest.raises(ValueError, match="leakage"):
        main(
            manifest_path=manifest,
            holdout_sessions=["s3"],
            out_dir=out_dir,
            batch_size=4,
            backbone_fn=_stub_backbone,
        )


# ---------------------------------------------------------------------------
# StubCleaningClassifier
# ---------------------------------------------------------------------------

_DUMMY_IMG = np.zeros((64, 64, 3), dtype=np.uint8)


def test_stub_returns_label_and_confidence():
    stub = StubCleaningClassifier(label="clean", confidence=0.95, threshold=0.7)
    result = stub.predict(_DUMMY_IMG)
    assert result == ("clean", 0.95)


def test_stub_returns_notclean():
    stub = StubCleaningClassifier(label="notclean", confidence=0.85)
    result = stub.predict(_DUMMY_IMG)
    assert result is not None
    assert result[0] == "notclean"


def test_stub_returns_none_below_threshold():
    stub = StubCleaningClassifier(label="clean", confidence=0.5, threshold=0.7)
    assert stub.predict(_DUMMY_IMG) is None


def test_stub_returns_none_exactly_at_threshold_boundary():
    # confidence < threshold → None; confidence == threshold → result
    stub_below = StubCleaningClassifier(confidence=0.699, threshold=0.7)
    stub_equal = StubCleaningClassifier(confidence=0.700, threshold=0.7)
    assert stub_below.predict(_DUMMY_IMG) is None
    assert stub_equal.predict(_DUMMY_IMG) is not None


def test_stub_rejects_invalid_label():
    with pytest.raises(ValueError, match="label must be one of"):
        StubCleaningClassifier(label="dirty")


# ---------------------------------------------------------------------------
# CleaningClassifier with injected stub backbone + pre-fit model
# ---------------------------------------------------------------------------

def _build_saved_model(tmp_path: Path, n: int = 20) -> Path:
    """Fit a LogisticRegression on stub features and save it; return the path."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    rng = np.random.default_rng(42)
    X = rng.random((n, FEATURE_DIM)).astype(np.float32)
    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int32)

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=200, random_state=42)),
    ])
    clf.fit(X, y)

    model_path = tmp_path / "cleaning_head.joblib"
    joblib.dump(clf, model_path)
    return model_path


def test_cleaning_classifier_returns_label_and_confidence(tmp_path):
    model_path = _build_saved_model(tmp_path)
    clf = CleaningClassifier(
        model_path=model_path,
        threshold=0.0,          # accept any confidence
        backbone_fn=_stub_backbone,
    )
    result = clf.predict(_DUMMY_IMG)
    assert result is not None
    label, conf = result
    assert label in LABEL_NAMES
    assert 0.0 <= conf <= 1.0


def test_cleaning_classifier_returns_none_below_threshold(tmp_path):
    model_path = _build_saved_model(tmp_path)
    clf = CleaningClassifier(
        model_path=model_path,
        threshold=1.1,          # impossible to satisfy
        backbone_fn=_stub_backbone,
    )
    assert clf.predict(_DUMMY_IMG) is None


def test_cleaning_classifier_confidence_sum_to_one(tmp_path):
    """The two class probabilities must sum to 1 (sklearn guarantee)."""
    model_path = _build_saved_model(tmp_path)

    # Capture both probabilities by probing the clf directly
    import joblib
    saved_clf = joblib.load(model_path)
    rng = np.random.default_rng(42)
    X = rng.random((1, FEATURE_DIM)).astype(np.float32)
    proba = saved_clf.predict_proba(X)[0]
    assert abs(proba.sum() - 1.0) < 1e-6


def test_cleaning_classifier_deterministic(tmp_path):
    """Same image → same result (no random state in inference)."""
    model_path = _build_saved_model(tmp_path)
    clf = CleaningClassifier(
        model_path=model_path,
        threshold=0.0,
        backbone_fn=_stub_backbone,
    )
    r1 = clf.predict(_DUMMY_IMG)
    r2 = clf.predict(_DUMMY_IMG)
    assert r1 == r2


# ---------------------------------------------------------------------------
# _preprocess_single
# ---------------------------------------------------------------------------

def test_preprocess_single_shape():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    out = _preprocess_single(img)
    assert out.shape == (1, 3, 224, 224)
    assert out.dtype == np.float32


def test_preprocess_single_normalised():
    """Output values should be roughly in the normalised ImageNet range [-3, 3]."""
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    out = _preprocess_single(img)
    assert out.min() > -4.0
    assert out.max() <  4.0


def test_train_and_inference_preprocessing_identical():
    """_preprocess_images (training path) and preprocess_single (inference path)
    must produce bit-for-bit identical output for the same input image."""
    from ris_edge.train_cleaning import _preprocess_images, preprocess_single

    img = np.arange(300 * 400 * 3, dtype=np.uint8).reshape(300, 400, 3)

    # training path: via _preprocess_images (loads from disk via cv2.imread,
    # but we can test the transform by writing to a temp file first)
    import tempfile, cv2 as _cv2
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = Path(f.name)
    _cv2.imwrite(str(tmp), img)
    try:
        train_out = _preprocess_images([tmp])   # (1, 3, 224, 224)
    finally:
        tmp.unlink(missing_ok=True)

    # inference path
    infer_out = preprocess_single(img)          # (1, 3, 224, 224)

    np.testing.assert_array_equal(
        train_out, infer_out,
        err_msg="Training and inference preprocessing must produce identical output",
    )
