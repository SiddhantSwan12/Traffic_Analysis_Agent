"""Tracking accuracy must not regress.

Limits sit a little under the measured values, so a real loss fails the build and
harmless numerical differences between platforms do not.
"""
import pytest

from benchmark.run import run, summarise
from benchmark.scenes import frames


@pytest.fixture(scope="module")
def summary():
    rows = run(seeds=2, variants=("full", "IoU + Kalman only"))
    return summarise(rows)


@pytest.mark.parametrize("scene, hota", [
    ("crossing", 0.78), ("occlusion", 0.82), ("queue", 0.82), ("gimbal", 0.78), ("clutter", 0.62)])
def test_accuracy_by_scene(summary, scene, hota):
    assert summary["full"][scene]["HOTA"] > hota


def test_identity_is_held(summary):
    assert summary["full"]["overall"]["IDF1"] > 0.90
    assert summary["full"]["overall"]["id_switches"] < 4


def test_design_beats_the_plain_baseline_when_the_camera_moves(summary):
    assert summary["full"]["gimbal"]["HOTA"] > summary["IoU + Kalman only"]["gimbal"]["HOTA"] + 0.15


def test_scenes_are_reproducible():
    a, b = (next(iter(frames("clutter", 3))) for _ in range(2))
    assert all((x == y).all() for x, y in zip(a, b))
