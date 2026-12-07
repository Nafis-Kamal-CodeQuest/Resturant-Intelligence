import json

import pytest

from ris_edge.zones import TableZone, load_zones, point_in_polygon

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
SQUARE_B = [(20, 0), (30, 0), (30, 10), (20, 10)]
L_SHAPE = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]


def test_inside_and_outside_square():
    assert point_in_polygon((5, 5), SQUARE)
    assert not point_in_polygon((15, 5), SQUARE)
    assert not point_in_polygon((-1, 5), SQUARE)


def test_concave_polygon():
    assert point_in_polygon((2, 8), L_SHAPE)       # in the vertical arm
    assert not point_in_polygon((8, 8), L_SHAPE)   # in the notch


def test_count_inside():
    zone = TableZone("T1", SQUARE)
    assert zone.count_inside([(1, 1), (5, 5), (20, 20)]) == 2
    assert zone.count_inside([]) == 0


def test_load_zones(tmp_path):
    f = tmp_path / "zones.json"
    f.write_text(json.dumps({"tables": [
        {"id": "T1", "capacity": 4, "polygon": SQUARE},
        {"id": "T2", "polygon": [[20, 0], [30, 0], [30, 10]]},
    ]}))
    zones = load_zones(f)
    assert [z.table_id for z in zones] == ["T1", "T2"]
    assert zones[0].capacity == 4 and zones[1].capacity == 0


def test_load_rejects_bad_polygon_and_duplicates(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"tables": [{"id": "T1", "polygon": [[0, 0], [1, 1]]}]}))
    with pytest.raises(ValueError):
        load_zones(f)
    f.write_text(json.dumps({"tables": [
        {"id": "T1", "polygon": SQUARE}, {"id": "T1", "polygon": SQUARE}]}))
    with pytest.raises(ValueError):
        load_zones(f)


def test_camera_id_defaults_to_cam_1(tmp_path):
    f = tmp_path / "zones.json"
    f.write_text(json.dumps({"tables": [{"id": "T1", "polygon": SQUARE}]}))
    assert load_zones(f)[0].camera_id == "cam_1"


def test_camera_id_file_level_and_per_table_override(tmp_path):
    f = tmp_path / "zones.json"
    f.write_text(json.dumps({"camera_id": "cam_9", "tables": [
        {"id": "T1", "polygon": SQUARE},
        {"id": "T2", "polygon": SQUARE_B, "camera_id": "cam_2"},
    ]}))
    zones = load_zones(f)
    assert [z.camera_id for z in zones] == ["cam_9", "cam_2"]