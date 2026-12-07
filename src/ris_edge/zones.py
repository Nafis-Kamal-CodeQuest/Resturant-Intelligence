from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

Point = tuple[float, float]
DEFAULT_CAMERA_ID = "cam_1"


def point_in_polygon(point: Point, polygon: list[Point]) -> bool:
    """Ray casting. Points exactly on an edge may count either way."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


@dataclass(frozen=True)
class TableZone:
    table_id: str
    polygon: list[Point]
    capacity: int = 0
    camera_id: str = DEFAULT_CAMERA_ID

    def count_inside(self, points: list[Point]) -> int:
        return sum(1 for p in points if point_in_polygon(p, self.polygon))


def load_zones(path: str | Path) -> list[TableZone]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    default_camera = data.get("camera_id", DEFAULT_CAMERA_ID)
    zones = []
    for t in data["tables"]:
        poly = [(float(x), float(y)) for x, y in t["polygon"]]
        if len(poly) < 3:
            raise ValueError(f"Table {t['id']}: polygon needs at least 3 points")
        zones.append(TableZone(
            t["id"], poly, t.get("capacity", 0), t.get("camera_id", default_camera)
        ))
    ids = [z.table_id for z in zones]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate table ids in zone file")
    return zones