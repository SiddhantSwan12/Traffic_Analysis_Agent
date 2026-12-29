"""The command line, end to end on a real video file, with cached detections instead of YOLO."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from benchmark.scenes import CLASSES, FPS, H, W, frames

ROOT = Path(__file__).resolve().parents[1]
N = 150


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clip")
    video = cv2.VideoWriter(str(folder / "crossing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rows, truth = [], set()
    for f, (image, ids, _, boxes, scores, classes) in enumerate(frames("crossing", 1)):
        if f == N:
            break
        video.write(image)
        truth |= {int(i) for i in ids}
        rows += [(f, *map(float, b), float(s), int(c), CLASSES[int(c)]) for b, s, c in zip(boxes, scores, classes)]
    video.release()
    columns = ["frame", "x1", "y1", "x2", "y2", "conf", "cls_id", "cls_name"]
    pd.DataFrame(rows, columns=columns).to_parquet(folder / "crossing_detections.parquet", index=False)
    return folder, len(truth)


def pipeline(folder, *extra):
    return subprocess.run(
        [sys.executable, "run.py", "--video", str(folder / "crossing.mp4"), "--outdir", str(folder), *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_tracks_report_and_video(clip):
    folder, vehicles = clip
    done = pipeline(folder, "--from-detections", "--encoder", "libx264")
    assert done.returncode == 0, done.stderr

    tracks = pd.read_parquet(folder / "crossing_l2_tracks.parquet")
    assert not tracks.duplicated(["frame", "track_id"]).any()
    assert tracks["frame"].between(0, N - 1).all()
    assert abs(tracks["track_id"].nunique() - vehicles) <= 3
    speed = tracks["speed_kmh"].dropna()
    assert len(speed) and np.isfinite(speed).all() and (speed >= 0).all()

    report = json.loads((folder / "crossing_report.json").read_text())
    assert report["counts_by_mode"]

    out = cv2.VideoCapture(str(folder / "crossing_annotated.mp4"))
    assert int(out.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    assert (int(out.get(3)), int(out.get(4))) == (W, H)


def test_missing_cache_is_a_clear_error(clip, tmp_path):
    folder, _ = clip
    done = pipeline(folder, "--from-tracks", "--outdir", str(tmp_path))
    assert done.returncode != 0
    assert "no raw tracks found" in done.stderr


def test_failed_render_is_not_reported_as_done(clip):
    folder, _ = clip
    done = pipeline(folder, "--render-only", "--encoder", "no_such_encoder")
    assert done.returncode != 0
    assert "ffmpeg (no_such_encoder) failed" in done.stderr
    assert "DONE" not in done.stdout


def test_auto_encoder_is_one_that_works(tmp_path):
    from vtrack.render import VideoPipe

    pipe = VideoPipe(tmp_path / "a.mp4", 64, 64, 30)
    for _ in range(5):
        pipe.write(np.zeros((64, 64, 3), np.uint8))
    pipe.close()
    assert int(cv2.VideoCapture(str(tmp_path / "a.mp4")).get(cv2.CAP_PROP_FRAME_COUNT)) == 5


def test_failed_save_stops_the_run(monkeypatch, tmp_path):
    from vtrack import analytics

    def full_disk(*_, **__):
        raise OSError("no space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", full_disk)
    frame = pd.DataFrame({"frame": [0], "display_id": [1]})
    with pytest.raises(OSError, match="no space"):
        analytics.save(frame, {}, None, {"final": tmp_path / "x.parquet"})
