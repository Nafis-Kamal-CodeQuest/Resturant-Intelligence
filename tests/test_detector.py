import numpy as np

from ris_edge.detector import foot_points


def test_foot_points_bottom_center():
    boxes = np.array([[0, 0, 10, 20, 0.9], [10, 10, 30, 50, 0.8]])
    assert foot_points(boxes) == [(5.0, 20.0), (20.0, 50.0)]


def test_foot_points_empty():
    assert foot_points(np.zeros((0, 5))) == []