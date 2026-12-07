from __future__ import annotations

Point = tuple[float, float]


class PolygonBuilder:
    """Collects clicked points into table polygons (no GUI code, so it is testable)."""

    def __init__(self, id_prefix: str = "T", camera_id: str = "cam_1"):
        self.id_prefix = id_prefix
        self.camera_id = camera_id
        self.current: list[Point] = []
        self.finished: list[tuple[str, list[Point]]] = []

    def add_point(self, x: float, y: float) -> None:
        self.current.append((float(x), float(y)))

    def undo(self) -> None:
        if self.current:
            self.current.pop()

    def finish(self) -> str | None:
        """Close the current polygon. Returns its table id, or None if < 3 points."""
        if len(self.current) < 3:
            return None
        table_id = f"{self.id_prefix}{len(self.finished) + 1}"
        self.finished.append((table_id, self.current))
        self.current = []
        return table_id

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "tables": [
                {"id": tid, "camera_id": self.camera_id, "capacity": 0,
                 "polygon": [[round(x, 1), round(y, 1)] for x, y in pts]}
                for tid, pts in self.finished
            ],
        }