from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Event:
    type: str
    table_id: str
    location_id: str
    timestamp: datetime
    payload: dict = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> dict:
        ts = self.timestamp.astimezone(timezone.utc)
        return {
            "event_id": self.event_id,
            "type": self.type,
            "location_id": self.location_id,
            "table_id": self.table_id,
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "payload": self.payload,
        }