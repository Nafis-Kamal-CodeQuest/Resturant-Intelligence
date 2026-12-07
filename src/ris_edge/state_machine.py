from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from .events import Event


class TableState(str, Enum):
    VACANT = "vacant"
    OCCUPIED = "occupied"
    NEEDS_CLEANING = "needs_cleaning"


@dataclass(frozen=True)
class StateConfig:
    seat_confirm_s: float = 10.0    # presence must hold this long -> occupied
    leave_confirm_s: float = 60.0   # absence must hold this long -> vacated
    cleaning_enabled: bool = False  # Phase 2: True


class TableStateMachine:
    def __init__(self, table_id: str, location_id: str, config: StateConfig | None = None):
        self.table_id = table_id
        self.location_id = location_id
        self.config = config or StateConfig()
        self.state = TableState.VACANT
        self.state_since: datetime | None = None
        self._present_since: datetime | None = None
        self._absent_since: datetime | None = None
        self._last_count = 0

    def update(self, now: datetime, person_count: int) -> list[Event]:
        """Feed one observation (people currently in the zone). Returns new events."""
        present = person_count > 0
        if self.state_since is None:
            self.state_since = now
        events: list[Event] = []

        if self.state == TableState.VACANT:
            if present:
                if self._present_since is None:
                    self._present_since = now
                if (now - self._present_since).total_seconds() >= self.config.seat_confirm_s:
                    self._set_state(TableState.OCCUPIED, now)
                    self._last_count = person_count
                    events.append(self._event("table_seated", now, {"people_count": person_count}))
            else:
                self._present_since = None

        elif self.state == TableState.OCCUPIED:
            if present:
                self._absent_since = None
                self._last_count = person_count
            else:
                if self._absent_since is None:
                    self._absent_since = now
                if (now - self._absent_since).total_seconds() >= self.config.leave_confirm_s:
                    occupied_s = round((self._absent_since - self.state_since).total_seconds(), 1)
                    events.append(self._event("table_vacated", now, {"occupied_s": occupied_s}))
                    if self.config.cleaning_enabled:
                        self._set_state(TableState.NEEDS_CLEANING, now)
                        events.append(self._event("table_needs_cleaning", now))
                    else:
                        self._set_state(TableState.VACANT, now)

        # NEEDS_CLEANING is left only via mark_clean() (Phase 2).
        return events

    def mark_clean(self, now: datetime) -> list[Event]:
        if self.state != TableState.NEEDS_CLEANING:
            return []
        self._set_state(TableState.VACANT, now)
        return [self._event("table_cleaned", now)]

    def reset_pending(self) -> None:
        """Forget in-progress debounce timers (e.g. after a camera outage). State is kept."""
        self._present_since = None
        self._absent_since = None

    def seconds_in_state(self, now: datetime) -> float:
        return (now - self.state_since).total_seconds() if self.state_since else 0.0

    def _set_state(self, new: TableState, now: datetime) -> None:
        self.state = new
        self.state_since = now
        self._present_since = None
        self._absent_since = None

    def _event(self, type_: str, now: datetime, payload: dict | None = None) -> Event:
        return Event(type_, self.table_id, self.location_id, now, payload or {})