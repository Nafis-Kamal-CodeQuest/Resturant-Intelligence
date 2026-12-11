from __future__ import annotations

from datetime import datetime

from .events import Event
from .state_machine import StateConfig, TableStateMachine
from .zones import Point, TableZone


class TablePipeline:
    """Zones + one state machine per table. No video or model code."""

    def __init__(self, zones: list[TableZone], location_id: str,
                 config: StateConfig | None = None):
        self.zones = zones
        self.machines = {
            z.table_id: TableStateMachine(z.table_id, location_id, config) for z in zones
        }

    def process(
        self,
        now: datetime,
        foot_points: list[Point],
        clean_observations: dict[str, bool | None] | None = None,
    ) -> list[Event]:
        """
        Feed one frame.

        clean_observations: optional mapping of table_id -> bool | None.
        Only consulted for tables where machine.wants_observation is True.
        Missing table ids are treated as None (no verdict this frame).
        """
        obs = clean_observations or {}
        events: list[Event] = []
        for zone in self.zones:
            tid = zone.table_id
            count = zone.count_inside(foot_points)
            machine = self.machines[tid]
            observation = obs.get(tid) if machine.wants_observation else None
            events += machine.update(now, count, observation)
        return events

    def wants_observations(self) -> dict[str, bool]:
        """Return {table_id: True} for every table currently in the pending-verdict sub-state."""
        return {tid: m.wants_observation for tid, m in self.machines.items() if m.wants_observation}

    def states(self) -> dict[str, str]:
        return {tid: m.state.value for tid, m in self.machines.items()}

    def status(self, now: datetime) -> dict[str, tuple[str, float]]:
        return {tid: (m.state.value, m.seconds_in_state(now)) for tid, m in self.machines.items()}

    def reset_pending(self) -> None:
        """Clear in-progress debounce timers on every table (call after a camera outage)."""
        for m in self.machines.values():
            m.reset_pending()
