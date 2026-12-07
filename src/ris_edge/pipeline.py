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

    def process(self, now: datetime, foot_points: list[Point]) -> list[Event]:
        events: list[Event] = []
        for zone in self.zones:
            count = zone.count_inside(foot_points)
            events += self.machines[zone.table_id].update(now, count)
        return events

    def states(self) -> dict[str, str]:
        return {tid: m.state.value for tid, m in self.machines.items()}

    def status(self, now: datetime) -> dict[str, tuple[str, float]]:
        return {tid: (m.state.value, m.seconds_in_state(now)) for tid, m in self.machines.items()}

    def reset_pending(self) -> None:
        """Clear in-progress debounce timers on every table (call after a camera outage)."""
        for m in self.machines.values():
            m.reset_pending()