"""
train_cleaning.py — train a cleaning classifier from a manifest CSV.

Usage
-----
    python -m ris_edge.train_cleaning data/cleaning/manifest.csv \\
        --holdout-sessions s3 \\
        --out models/cleaning

Pipeline
--------
    1. Load manifest, map label -> 0 (clean) / 1 (notclean).
    2. Split by session.  Fail loudly if any session appears in both sets.
    3. Extract features with a frozen MobileNetV3-Small backbone.
    4. Fit LogisticRegression head on training features.
    5. Evaluate on held-out sessions.
    6. Save model (joblib) + metrics.json.

Libraries
---------
    scikit-learn 1.9.1  — BSD-3  (LogisticRegression, metrics, joblib)
    torchvision         — BSD-3  (MobileNetV3-Small code + IMAGENET1K_V1 weights)
    PyTorch             — BSD-3
    OpenCV              — Apache 2.0
    numpy               — BSD-3
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

LABELS = {"clean": 0, "notclean": 1}
LABEL_NAMES = ["clean", "notclean"]   # index -> name
IMG_SIZE = (224, 224)
FEATURE_DIM = 576   # MobileNetV3-Small avgpool output


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_manifest(csv_path: Path) -> list[dict]:
    """Return rows from manifest.csv that have a recognised label."""
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["label"] not in LABELS:
                log.warning("Unknown label %r in %s — skipping", row["label"], row["path"])
                continue
            rows.append(row)
    return rows


def session_split(
    rows: list[dict],
    holdout_sessions: list[str],
) -> tuple[list[dict], list[dict]]:
    """Split rows into (train, test) by session name.

    Raises ValueError if any session appears in both sets (leakage check).
    """
    holdout_set = set(holdout_sessions)
    train, test = [], []
    for row in rows:
        if row["session"] in holdout_set:
            test.append(row)
        else:
            train.append(row)

    train_sessions = {r["session"] for r in train}
    # Path-level leakage: same image file listed under a train session AND a
    # holdout session.  This catches duplicated crops mislabeled across sessions.
    train_paths = {r["path"] for r in train}
    test_paths  = {r["path"] for r in test}
    leaked_paths = train_paths & test_paths
    if leaked_paths:
        raise ValueError(
            f"Session leakage detected: {len(leaked_paths)} image path(s) appear "
            f"in both train and holdout sets. First few: "
            f"{sorted(leaked_paths)[:3]}. Check your manifest."
        )
    if not train:
        raise ValueError("No training rows after session split. Check --holdout-sessions.")
    if not test:
        raise ValueError(
            f"No test rows found for holdout sessions {holdout_sessions}. "
            "Check that session names match the manifest."
        )
    return train, test


# ---------------------------------------------------------------------------
# Feature extraction — injectable backbone_fn for tests
# ---------------------------------------------------------------------------

def _default_backbone_fn() -> Callable[[np.ndarray], np.ndarray]:
    """Return a function (N, 3, 224, 224) float32 -> (N, 576) float32.

    Loads MobileNetV3-Small with IMAGENET1K_V1 weights, strips the classifier,
    and returns a CPU feature-extraction callable.  Lazy import keeps module
    load fast and tests import-safe.
    """
    import torch
    import torchvision.models as tvm

    model = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier = torch.nn.Identity()   # remove the 1000-class head
    model.eval()

    @torch.no_grad()
    def _extract(batch: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(batch)   # already float32, (N,3,224,224)
        feats = model(t)              # (N, 576) after avgpool
        return feats.numpy()

    return _extract


def preprocess_single(image_bgr: np.ndarray) -> np.ndarray:
    """BGR image (H, W, 3) uint8 -> (1, 3, 224, 224) float32.

    Canonical preprocessing: resize to IMG_SIZE, BGR→RGB, /255, ImageNet normalise.
    Used by both training (via _preprocess_images) and inference (CleaningClassifier).
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = cv2.resize(image_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - mean) / std            # (H, W, 3)
    return img.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)


def _preprocess_images(paths: list[Path]) -> np.ndarray:
    """Load images from disk and preprocess each via preprocess_single.

    Returns float32 array of shape (N, 3, 224, 224).
    """
    out = np.empty((len(paths), 3, IMG_SIZE[0], IMG_SIZE[1]), dtype=np.float32)
    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {p}")
        out[i] = preprocess_single(img)[0]
    return out


def extract_features(
    paths: list[Path],
    batch_size: int = 32,
    backbone_fn: Callable | None = None,
) -> np.ndarray:
    """Return (N, FEATURE_DIM) float32 feature matrix for a list of image paths.

    backbone_fn: callable (N, 3, 224, 224) -> (N, D).  Defaults to
    _default_backbone_fn().  Pass a stub in tests to avoid loading the model.
    """
    if backbone_fn is None:
        backbone_fn = _default_backbone_fn()

    n = len(paths)
    features = np.empty((n, FEATURE_DIM), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_paths = paths[start:end]
        batch = _preprocess_images(batch_paths)
        feats = backbone_fn(batch)
        # backbone_fn may return varying width if injected; trim/pad to FEATURE_DIM
        d = min(feats.shape[1], FEATURE_DIM)
        features[start:end, :d] = feats[:, :d]
        if d < FEATURE_DIM:
            features[start:end, d:] = 0.0
    return features


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_head(X_train: np.ndarray, y_train: np.ndarray) -> object:
    """Fit and return a LogisticRegression on the training features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    clf.fit(X_train, y_train)
    return clf


def evaluate(
    clf,
    X: np.ndarray,
    y: np.ndarray,
    rows: list[dict],
    split_name: str,
) -> dict:
    """Return a metrics dict: accuracy, per-class precision/recall/f1,
    confusion matrix, and per-session accuracy."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
    )

    y_pred = clf.predict(X)
    acc = float(accuracy_score(y, y_pred))
    report = classification_report(
        y, y_pred, target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, y_pred, labels=[0, 1]).tolist()

    # Per-session accuracy
    sessions: dict[str, dict] = {}
    for row, true, pred in zip(rows, y, y_pred):
        s = row["session"]
        if s not in sessions:
            sessions[s] = {"correct": 0, "total": 0}
        sessions[s]["total"] += 1
        if true == pred:
            sessions[s]["correct"] += 1
    per_session = {
        s: round(v["correct"] / v["total"], 4)
        for s, v in sessions.items()
    }

    return {
        "split": split_name,
        "n": int(len(y)),
        "accuracy": round(acc, 4),
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall":    round(report[name]["recall"], 4),
                "f1":        round(report[name]["f1-score"], 4),
                "support":   int(report[name]["support"]),
            }
            for name in LABEL_NAMES
        },
        "confusion_matrix": {
            "labels": LABEL_NAMES,
            "matrix": cm,
        },
        "per_session_accuracy": per_session,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(
    manifest_path: Path | None = None,
    holdout_sessions: list[str] | None = None,
    out_dir: Path | None = None,
    batch_size: int = 32,
    backbone_fn: Callable | None = None,   # injectable for tests
) -> dict:
    """Train and evaluate the cleaning classifier.

    Can be called programmatically (backbone_fn injected) or via __main__.
    Returns the metrics dict.
    """
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    rows = load_manifest(manifest_path)
    log.info("Loaded %d labelled rows from %s", len(rows), manifest_path)

    train_rows, test_rows = session_split(rows, holdout_sessions)
    log.info(
        "Split: %d train (%s)  |  %d test (%s)",
        len(train_rows),
        sorted({r["session"] for r in train_rows}),
        len(test_rows),
        sorted({r["session"] for r in test_rows}),
    )

    # Resolve image paths relative to the manifest's directory
    manifest_dir = manifest_path.parent

    def _resolve(r: dict) -> Path:
        p = Path(r["path"])
        return p if p.is_absolute() else manifest_dir / p

    train_paths = [_resolve(r) for r in train_rows]
    test_paths  = [_resolve(r) for r in test_rows]
    y_train = np.array([LABELS[r["label"]] for r in train_rows], dtype=np.int32)
    y_test  = np.array([LABELS[r["label"]] for r in test_rows],  dtype=np.int32)

    log.info("Extracting training features (%d images)...", len(train_paths))
    X_train = extract_features(train_paths, batch_size=batch_size,
                                backbone_fn=backbone_fn)
    log.info("Extracting test features (%d images)...", len(test_paths))
    X_test  = extract_features(test_paths, batch_size=batch_size,
                                backbone_fn=backbone_fn)

    log.info("Fitting classifier head...")
    clf = train_head(X_train, y_train)

    train_metrics = evaluate(clf, X_train, y_train, train_rows, "train")
    test_metrics  = evaluate(clf, X_test,  y_test,  test_rows,  "test")

    log.info("Train accuracy: %.4f", train_metrics["accuracy"])
    log.info("Test  accuracy: %.4f", test_metrics["accuracy"])
    log.info("Test  per-session: %s", test_metrics["per_session_accuracy"])

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)

    import joblib
    model_path = out_dir / "cleaning_head.joblib"
    joblib.dump(clf, model_path)
    log.info("Saved model -> %s", model_path)

    metrics = {"train": train_metrics, "test": test_metrics}
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("Saved metrics -> %s", metrics_path)

    # Print summary table
    print(f"\n{'':=<60}")
    print(f"  {'SPLIT':<8} {'ACC':>6}  {'clean P/R':>12}  {'notclean P/R':>14}")
    print(f"{'':=<60}")
    for m in (train_metrics, test_metrics):
        c  = m["per_class"]["clean"]
        nc = m["per_class"]["notclean"]
        print(
            f"  {m['split']:<8} {m['accuracy']:>6.4f}"
            f"  {c['precision']:.2f}/{c['recall']:.2f}"
            f"       {nc['precision']:.2f}/{nc['recall']:.2f}"
        )
    print(f"{'':=<60}")
    print(f"\nConfusion matrix ({' / '.join(LABEL_NAMES)}):")
    for row_name, row_vals in zip(LABEL_NAMES, test_metrics["confusion_matrix"]["matrix"]):
        print(f"  actual {row_name:<10} {row_vals}")
    print()

    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Train the cleaning classifier from a manifest CSV."
    )
    p.add_argument("manifest", help="path to manifest.csv")
    p.add_argument(
        "--holdout-sessions", required=True, nargs="+",
        help="session name(s) reserved for testing (never trained on)",
    )
    p.add_argument("--out", required=True, help="output directory for model + metrics")
    p.add_argument("--batch-size", type=int, default=32,
                   help="images per feature-extraction batch (default 32)")
    args = p.parse_args()
    main(
        manifest_path=Path(args.manifest),
        holdout_sessions=args.holdout_sessions,
        out_dir=Path(args.out),
        batch_size=args.batch_size,
    )
