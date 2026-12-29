"""The metrics on cases small enough to work out by hand.

They were also compared with TrackEval (the HOTA authors' code) on three benchmark
clips and eight random sequences: HOTA, DetA, AssA, IDF1, MOTA and switch counts agree.
"""
import numpy as np
import pytest

from benchmark.metrics import evaluate


def sequence(tracker_ids, iou=1.0):
    """One vehicle; the tracker reports the given id in each frame, or nothing for None."""
    return [([1], [] if t is None else [t], np.full((1, 0 if t is None else 1), iou)) for t in tracker_ids]


def test_perfect_tracking_scores_one():
    m = evaluate(sequence([7] * 10))
    assert m == {"HOTA": 1, "DetA": 1, "AssA": 1, "IDF1": 1, "MOTA": 1, "id_switches": 0}


def test_identity_switch_halfway():
    m = evaluate(sequence([1] * 5 + [2] * 5))
    assert m["id_switches"] == 1
    assert m["MOTA"] == pytest.approx(0.9)      # one error in ten frames
    assert m["IDF1"] == pytest.approx(0.5)      # only half the frames can keep one identity
    assert m["DetA"] == 1
    assert m["AssA"] == pytest.approx(0.5)      # each half overlaps 5 of the 10 frames
    assert m["HOTA"] == pytest.approx(0.5 ** 0.5)


def test_missed_frames_cost_detection_but_are_not_switches():
    m = evaluate(sequence([1] * 4 + [None] * 2 + [1] * 4))
    assert m["id_switches"] == 0
    assert m["MOTA"] == pytest.approx(0.8)
    assert m["DetA"] == pytest.approx(0.8)
    assert m["IDF1"] == pytest.approx(16 / 18)


def test_false_boxes_can_push_mota_below_zero():
    frames = [([1], [10, 20 + f, 40 + f], np.array([[1.0, 0.0, 0.0]])) for f in range(5)]
    assert evaluate(frames)["MOTA"] == pytest.approx(-1.0)


def test_loose_boxes_lower_hota_but_not_mota():
    m = evaluate(sequence([1] * 10, iou=0.72))
    assert m["MOTA"] == 1
    assert m["HOTA"] == pytest.approx(14 / 19)  # passes the thresholds 0.05 to 0.70


def test_two_vehicles_swapping_ids():
    frames = [([1, 2], [1, 2] if f < 5 else [2, 1], np.eye(2)) for f in range(10)]
    m = evaluate(frames)
    assert m["id_switches"] == 2
    assert m["IDF1"] == pytest.approx(0.5)
