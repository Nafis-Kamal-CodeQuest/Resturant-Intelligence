"""
footage_manifest.py — validate a footage folder before training.

Usage
-----
    python -m ris_edge.footage_manifest data/raw --zones-dir data/zones_dir

Checks
------
  - Rejects badly-named files (must match <session>_<table>_<clean|notclean>_<n>.mp4).
  - Reports a table: session × table × clean/notclean clip counts.
  - Warns if a session has no matching zones file in --zones-dir.
  - Warns if fewer than MIN_SESSIONS sessions exist.
  - Warns if any table appears in only one label class overall (classifier
    could learn the table identity instead of the mess).
  - Warns if no session is holdout-safe (i.e. every session has only one label,
    making it impossible to hold out a balanced session for testing).

No new dependencies. Reuses parse_video_name from extract_crops.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .extract_crops import VideoMeta, parse_video_name

log = logging.getLogger(__name__)

MIN_SESSIONS: int = 3   # warn if fewer sessions found


# ---------------------------------------------------------------------------
# Pure data types
# ---------------------------------------------------------------------------

@dataclass
class ClipEntry:
    path: Path
    meta: VideoMeta


@dataclass
class ValidationResult:
    clips: list[ClipEntry] = field(default_factory=list)
    rejected: list[tuple[Path, str]] = field(default_factory=list)   # (path, reason)
    warnings: list[str] = field(default_factory=list)

    # Derived counts populated by validate()
    # session -> table -> label -> count
    counts: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------

def scan_clips(folder: Path) -> tuple[list[ClipEntry], list[tuple[Path, str]]]:
    """Walk folder for .mp4 files. Return (accepted, rejected).

    rejected entries are (path, reason_string).
    """
    accepted: list[ClipEntry] = []
    rejected: list[tuple[Path, str]] = []
    for p in sorted(folder.glob("*.mp4")):
        try:
            meta = parse_video_name(p.stem)
            accepted.append(ClipEntry(path=p, meta=meta))
        except ValueError as exc:
            rejected.append((p, str(exc)))
    return accepted, rejected


def build_counts(
    clips: list[ClipEntry],
) -> dict[str, dict[str, dict[str, int]]]:
    """Return session -> table -> label -> clip count."""
    counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for c in clips:
        counts[c.meta.session][c.meta.table][c.meta.label] += 1
    # Convert to plain dicts for a cleaner repr / JSON
    return {
        sess: {
            tbl: dict(labels)
            for tbl, labels in tables.items()
        }
        for sess, tables in counts.items()
    }


def check_missing_zones(
    sessions: list[str],
    zones_dir: Path | None,
) -> list[str]:
    """Return warning strings for sessions without a zones file."""
    if zones_dir is None:
        return []
    warnings = []
    for sess in sorted(sessions):
        zf = zones_dir / f"{sess}.json"
        if not zf.exists():
            warnings.append(
                f"Session '{sess}' has no zones file ({zf}). "
                "Run draw_zones and save it there before extracting crops."
            )
    return warnings


def check_session_count(sessions: list[str], min_sessions: int = MIN_SESSIONS) -> list[str]:
    """Warn if fewer than min_sessions sessions exist."""
    n = len(sessions)
    if n < min_sessions:
        return [
            f"Only {n} session(s) found (minimum recommended: {min_sessions}). "
            "Add more sessions so you can hold one out for testing."
        ]
    return []


def check_single_class_tables(
    counts: dict[str, dict[str, dict[str, int]]],
) -> list[str]:
    """Warn if any table appears in only one label class across all sessions.

    'table' here means the table_id string (e.g. 'T1'), regardless of session.
    """
    # Accumulate all labels seen per table_id across sessions
    table_labels: dict[str, set[str]] = defaultdict(set)
    for tables in counts.values():
        for tbl, labels in tables.items():
            table_labels[tbl].update(labels.keys())

    warnings = []
    for tbl, labels in sorted(table_labels.items()):
        if len(labels) == 1:
            only = next(iter(labels))
            warnings.append(
                f"Table '{tbl}' only has '{only}' clips. "
                "Add the other class so the classifier cannot learn the table's appearance."
            )
    return warnings


def check_holdout_possible(
    counts: dict[str, dict[str, dict[str, int]]],
) -> list[str]:
    """Warn if no session has both clean and notclean clips across its tables.

    A session is holdout-safe if it contains at least one clip of each label.
    """
    holdout_safe = []
    for sess, tables in counts.items():
        all_labels: set[str] = set()
        for labels in tables.values():
            all_labels.update(labels.keys())
        if "clean" in all_labels and "notclean" in all_labels:
            holdout_safe.append(sess)

    if not holdout_safe:
        return [
            "No session has both 'clean' and 'notclean' clips. "
            "At least one balanced session is needed as a holdout for evaluation."
        ]
    return []


def validate(
    folder: Path,
    zones_dir: Path | None = None,
    min_sessions: int = MIN_SESSIONS,
) -> ValidationResult:
    """Scan folder and return a fully-populated ValidationResult."""
    result = ValidationResult()
    result.clips, result.rejected = scan_clips(folder)

    result.counts = build_counts(result.clips)
    sessions = list(result.counts.keys())

    result.warnings += check_missing_zones(sessions, zones_dir)
    result.warnings += check_session_count(sessions, min_sessions)
    result.warnings += check_single_class_tables(result.counts)
    result.warnings += check_holdout_possible(result.counts)

    return result


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def format_report(result: ValidationResult, zones_dir: Path | None = None) -> str:
    lines: list[str] = []
    lines.append("=" * 64)
    lines.append("  Footage manifest")
    lines.append("=" * 64)

    if result.rejected:
        lines.append(f"\n  REJECTED ({len(result.rejected)} file(s)):")
        for p, reason in result.rejected:
            lines.append(f"    {p.name}")
            lines.append(f"      {reason}")

    lines.append(f"\n  Accepted: {len(result.clips)} clip(s)\n")

    if result.counts:
        # Header
        lines.append(f"  {'Session':<16} {'Table':<8} {'clean':>6} {'notclean':>9}")
        lines.append("  " + "-" * 42)
        for sess in sorted(result.counts):
            for tbl in sorted(result.counts[sess]):
                labels = result.counts[sess][tbl]
                clean = labels.get("clean", 0)
                notclean = labels.get("notclean", 0)
                lines.append(f"  {sess:<16} {tbl:<8} {clean:>6} {notclean:>9}")
    else:
        lines.append("  (no valid clips found)")

    if result.warnings:
        lines.append(f"\n  WARNINGS ({len(result.warnings)}):")
        for w in result.warnings:
            lines.append(f"    ⚠  {w}")
    else:
        lines.append("\n  No warnings.")

    lines.append("=" * 64)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(
        description="Validate a footage folder before training.")
    p.add_argument("folder", help="folder containing .mp4 footage clips")
    p.add_argument("--zones-dir", default=None,
                   help="directory where <session>.json zone files live")
    p.add_argument("--min-sessions", type=int, default=MIN_SESSIONS,
                   help=f"minimum recommended sessions (default {MIN_SESSIONS})")
    args = p.parse_args()

    folder = Path(args.folder)
    zones_dir = Path(args.zones_dir) if args.zones_dir else None

    result = validate(folder, zones_dir=zones_dir, min_sessions=args.min_sessions)
    print(format_report(result, zones_dir))

    # Exit non-zero if there are rejections or warnings so CI can catch it
    if result.rejected or result.warnings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
