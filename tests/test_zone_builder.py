import json

from ris_edge.zone_builder import PolygonBuilder
from ris_edge.zones import load_zones


def test_finish_needs_three_points():
    b = PolygonBuilder()
    b.add_point(0, 0)
    b.add_point(1, 1)
    assert b.finish() is None
    assert b.finished == []


def test_ids_are_sequential_and_current_resets():
    b = PolygonBuilder()
    for _ in range(2):
        for p in [(0, 0), (10, 0), (10, 10)]:
            b.add_point(*p)
        b.finish()
    assert [t for t, _ in b.finished] == ["T1", "T2"]
    assert b.current == []


def test_undo_removes_last_point():
    b = PolygonBuilder()
    b.add_point(0, 0)
    b.add_point(5, 5)
    b.undo()
    assert b.current == [(0.0, 0.0)]
    b.undo()
    b.undo()  # no error when empty
    assert b.current == []


def test_output_loads_with_load_zones(tmp_path):
    b = PolygonBuilder()
    for p in [(0, 0), (10, 0), (10, 10), (0, 10)]:
        b.add_point(*p)
    b.finish()
    f = tmp_path / "zones.json"
    f.write_text(json.dumps(b.to_dict()))
    zones = load_zones(f)
    assert zones[0].table_id == "T1" and len(zones[0].polygon) == 4


def test_camera_id_is_saved_and_loaded(tmp_path):
    b = PolygonBuilder(camera_id="cam_3")
    for p in [(0, 0), (10, 0), (10, 10)]:
        b.add_point(*p)
    b.finish()
    d = b.to_dict()
    assert d["camera_id"] == "cam_3" and d["tables"][0]["camera_id"] == "cam_3"
    f = tmp_path / "zones.json"
    f.write_text(json.dumps(d))
    assert load_zones(f)[0].camera_id == "cam_3"