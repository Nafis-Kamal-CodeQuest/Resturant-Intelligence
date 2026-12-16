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
    seat_confirm_s: float = 10.0     # presence must hold this long -> occupied
    leave_confirm_s: float = 60.0    # absence must hold this long -> vacated / pending
    cleaning_enabled: bool = True    # Phase 2 default; set False to skip auto-classification
    clean_confirm_n: int = 3         # consecutive agreeing observations needed for a verdict
    classify_timeout_s: float = 15.0 # max seconds in PENDING before giving up -> NEEDS_CLEANING


class TableStateMachine:
    """
    Public states: vacant, occupied, needs_cleaning.

    Internal sub-state _pending (bool) is active while cleaning_enabled=True and the
    table has just been confirmed vacated.  The public state stays OCCUPIED during
    pending so that the pipeline knows not to count it as free.

    Time is always passed in; the machine never reads the clock.

    Timestamp conventions
    ---------------------
    Event.timestamp  — confirmation time: the instant the debounce timer completes
                       and the transition fires.  This is what the SRS event clock
                       records (always UTC, second precision in to_dict()).
    payload["occurred_at"] — the real start time: when the underlying condition
                             actually began (diner arrived, last person left, etc.).
                             For manual overrides occurred_at == timestamp because
                             the override is the event itself.
    payload["vacated_at"]  — on table_cleaned only: the moment the table was vacated
                             (same value as the occurred_at on the matching
                             table_vacated).  Kept as a separate named field because
                             it is semantically distinct from "when cleaning was
                             confirmed".
    """

    def __init__(self, table_id: str, location_id: str, config: StateConfig | None = None):
        self.table_id = table_id
        self.location_id = location_id
        self.config = config or StateConfig()
        self.state = TableState.VACANT
        self.state_since: datetime | None = None

        # Debounce timers
        self._present_since: datetime | None = None   # start of current presence run
        self._absent_since: datetime | None = None    # start of current absence run

        # Preserved across the OCCUPIED -> NEEDS_CLEANING transition so confirm_cleaned
        # can report when the table was actually vacated (FR-5.4).
        self._vacated_at: datetime | None = None

        # Pending-verdict sub-state (only when cleaning_enabled=True)
        self._pending: bool = False
        self._pending_since: datetime | None = None   # when PENDING started
        self._clean_streak: int = 0
        self._not_clean_streak: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def wants_observation(self) -> bool:
        """True while the machine is in the pending-verdict sub-state."""
        return self._pending

    def update(
        self,
        now: datetime,
        person_count: int,
        clean_observation: bool | None = None,
    ) -> list[Event]:
        """
        Feed one frame.  Returns any new events.

        clean_observation: True = clean, False = not clean, None = no verdict this frame.
        Ignored unless wants_observation is True.
        """
        present = person_count > 0
        if self.state_since is None:
            self.state_since = now
        events: list[Event] = []

        if self.state == TableState.VACANT:
            events += self._handle_vacant(now, present, person_count)

        elif self.state == TableState.OCCUPIED:
            if self._pending:
                events += self._handle_pending(now, present, clean_observation)
            else:
                events += self._handle_occupied(now, present)

        elif self.state == TableState.NEEDS_CLEANING:
            events += self._handle_needs_cleaning(now, present, person_count)

        return events

    def confirm_cleaned(self, now: datetime) -> list[Event]:
        """Manual override: mark the table clean from NEEDS_CLEANING -> VACANT."""
        if self.state != TableState.NEEDS_CLEANING:
            return []
        payload = self._cleaned_payload(now, source="manual")
        self._set_state(TableState.VACANT, now)
        return [self._event("table_cleaned", now, payload)]

    def set_state(self, new_state: TableState, now: datetime) -> list[Event]:
        """
        Manual override to any state.  Emits the normal arrival event for that
        state with source='manual'.  Clears pending sub-state.

        For manual overrides occurred_at == now == timestamp because the override
        is instantaneous — there is no prior real-world start time to record.
        """
        self._pending = False
        self._pending_since = None
        self._clean_streak = 0
        self._not_clean_streak = 0

        events: list[Event] = []
        if new_state == TableState.OCCUPIED:
            self._set_state(TableState.OCCUPIED, now)
            events.append(self._event("table_seated", now, {
                "people_count": 0,
                "occurred_at": now.isoformat(),
                "source": "manual",
            }))
        elif new_state == TableState.NEEDS_CLEANING:
            self._set_state(TableState.NEEDS_CLEANING, now)
            events.append(self._event("table_needs_cleaning", now, {
                "occurred_at": now.isoformat(),
                "source": "manual",
            }))
        elif new_state == TableState.VACANT:
            self._set_state(TableState.VACANT, now)
            # No table_cleaned emitted here — there is no clean act to record.
        return events

    def reset_pending(self) -> None:
        """Forget in-progress debounce timers (e.g. after a camera outage). State kept."""
        self._present_since = None
        self._absent_since = None
        # Also cancel PENDING: a gap in frames means we can't trust the streak.
        if self._pending:
            self._cancel_pending()

    def seconds_in_state(self, now: datetime) -> float:
        return (now - self.state_since).total_seconds() if self.state_since else 0.0

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_vacant(self, now: datetime, present: bool, person_count: int) -> list[Event]:
        events: list[Event] = []
        if present:
            if self._present_since is None:
                self._present_since = now
            if (now - self._present_since).total_seconds() >= self.config.seat_confirm_s:
                payload = {
                    "people_count": person_count,
                    "occurred_at": self._present_since.isoformat(),
                    "source": "auto",
                }
                self._set_state(TableState.OCCUPIED, now)
                events.append(self._event("table_seated", now, payload))
        else:
            self._present_since = None
        return events

    def _handle_occupied(self, now: datetime, present: bool) -> list[Event]:
        events: list[Event] = []
        if present:
            self._absent_since = None
        else:
            if self._absent_since is None:
                self._absent_since = now
            elapsed = (now - self._absent_since).total_seconds()
            if elapsed >= self.config.leave_confirm_s:
                if self.config.cleaning_enabled:
                    # Enter PENDING sub-state; public state stays OCCUPIED.
                    self._pending = True
                    self._pending_since = now
                    self._clean_streak = 0
                    self._not_clean_streak = 0
                else:
                    # Row 4: straight to NEEDS_CLEANING, manual clear only.
                    occupied_s = round((self._absent_since - self.state_since).total_seconds(), 1)
                    vacated_payload = {
                        "occupied_s": occupied_s,
                        "occurred_at": self._absent_since.isoformat(),
                        "source": "auto",
                    }
                    self._vacated_at = self._absent_since
                    self._set_state(TableState.NEEDS_CLEANING, now)
                    events.append(self._event("table_vacated", now, vacated_payload))
                    events.append(self._event("table_needs_cleaning", now, {
                        "occurred_at": self._vacated_at.isoformat(),
                        "source": "auto",
                    }))
        return events

    def _handle_pending(
        self,
        now: datetime,
        present: bool,
        clean_observation: bool | None,
    ) -> list[Event]:
        events: list[Event] = []

        # Row 6: someone appears -> cancel pending, back to normal OCCUPIED.
        if present:
            self._cancel_pending()
            self._absent_since = None
            return events

        # Update streaks (None is ignored per A7).
        if clean_observation is True:
            self._clean_streak += 1
            self._not_clean_streak = 0
        elif clean_observation is False:
            self._not_clean_streak += 1
            self._clean_streak = 0

        n = self.config.clean_confirm_n
        timeout = (now - self._pending_since).total_seconds() >= self.config.classify_timeout_s

        if self._clean_streak >= n:
            # Row 7: table confirmed clean -> VACANT.
            events += self._resolve_pending(now, clean=True)
        elif self._not_clean_streak >= n or timeout:
            # Row 8/9: not clean or timeout -> NEEDS_CLEANING.
            events += self._resolve_pending(now, clean=False)

        return events

    def _handle_needs_cleaning(self, now: datetime, present: bool, person_count: int) -> list[Event]:
        events: list[Event] = []
        if present:
            if self._present_since is None:
                self._present_since = now
            if (now - self._present_since).total_seconds() >= self.config.seat_confirm_s:
                payload = {
                    "people_count": person_count,
                    "occurred_at": self._present_since.isoformat(),
                    "from_state": "needs_cleaning",
                    "source": "auto",
                }
                self._set_state(TableState.OCCUPIED, now)
                events.append(self._event("table_seated", now, payload))
        else:
            self._present_since = None
        return events

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_pending(self, now: datetime, *, clean: bool) -> list[Event]:
        """Emit table_vacated and then table_cleaned or table_needs_cleaning."""
        occupied_s = round((self._absent_since - self.state_since).total_seconds(), 1)
        vacated_payload = {
            "occupied_s": occupied_s,
            "occurred_at": self._absent_since.isoformat(),
            "source": "auto",
        }
        events = [self._event("table_vacated", now, vacated_payload)]

        if clean:
            payload = self._cleaned_payload(now, source="auto")
            self._cancel_pending()
            self._set_state(TableState.VACANT, now)
            events.append(self._event("table_cleaned", now, payload))
        else:
            self._vacated_at = self._absent_since
            self._cancel_pending()
            self._set_state(TableState.NEEDS_CLEANING, now)
            events.append(self._event("table_needs_cleaning", now, {
                "occurred_at": self._vacated_at.isoformat(),
                "source": "auto",
            }))

        return events

    def _cleaned_payload(self, now: datetime, *, source: str) -> dict:
        ref = self._vacated_at or self._absent_since
        vacated_at = ref.isoformat() if ref else now.isoformat()
        vacated_to_clean_s = round((now - ref).total_seconds(), 1) if ref else 0.0
        return {
            "vacated_to_clean_s": vacated_to_clean_s,
            "vacated_at": vacated_at,
            "occurred_at": now.isoformat(),   # cleaning confirmed right now
            "source": source,
        }

    def _cancel_pending(self) -> None:
        self._pending = False
        self._pending_since = None
        self._clean_streak = 0
        self._not_clean_streak = 0

    def _set_state(self, new: TableState, now: datetime) -> None:
        self.state = new
        self.state_since = now
        self._present_since = None
        self._absent_since = None
        if new not in (TableState.NEEDS_CLEANING,):
            self._vacated_at = None

    def _event(self, type_: str, now: datetime, payload: dict | None = None) -> Event:
        return Event(type_, self.table_id, self.location_id, now, payload or {})
