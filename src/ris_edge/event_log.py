from __future__ import annotations

import json
from pathlib import Path

from .events import Event


class JsonlEventLog:
    """Appends events as one JSON object per line."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, events: list[Event]) -> None:
        if not events:
            return
        with self.path.open("a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(e.to_dict()) + "\n")