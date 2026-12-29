"""Score the tracker and each design choice in it.

    python -m benchmark.run                    all scenes, all variants (about a minute)
    python -m benchmark.run --seeds 1 --variants full
    python -m benchmark.run --write            also update docs/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import evaluate
from benchmark.scenes import CLASSES, SCENES, frames
from vtrack.config import TrackCfg
from vtrack.tracker import Tracker, iou_matrix

BASE = TrackCfg()
NO_APPEARANCE = {"w_appearance": 0.0, "app_gate": 9.0}
VARIANTS = {
    "full": {},
    "no appearance": NO_APPEARANCE,
    "no camera compensation": {"use_cmc": False},
    "no weak detections": {"low_thresh": BASE.high_thresh},
    "no re-identification": {"reid_max_age": 0},
    "IoU + Kalman only": {**NO_APPEARANCE, "use_cmc": False, "low_thresh": BASE.high_thresh, "reid_max_age": 0},
}
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "MOTA", "id_switches")


def run_one(job) -> dict:
    scene, seed, variant = job
    cv2.setNumThreads(1)                # the pool already uses every core
    tracker = Tracker(replace(BASE, **VARIANTS[variant]), CLASSES, m_per_px_hint=0.1)
    history, busy = [], 0.0
    for image, ids, truth, boxes, scores, classes in frames(scene, seed):
        t0 = time.perf_counter()
        out = tracker.update(image, boxes, scores, classes)
        busy += time.perf_counter() - t0
        found = np.array([o[1:5] for o in out], np.float32).reshape(-1, 4)
        history.append((ids, [o[0] for o in out], iou_matrix(truth.astype(np.float32), found)))
    return {"scene": scene, "seed": seed, "variant": variant,
            "fps": len(history) / busy, **evaluate(history)}


def run(scenes=tuple(SCENES), seeds=4, variants=tuple(VARIANTS), workers=None) -> list[dict]:
    jobs = [(s, k, v) for v in variants for s in scenes for k in range(seeds)]
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
        return list(pool.map(run_one, jobs))


def summarise(rows: list[dict]) -> dict:
    def average(selected):
        return {m: round(float(np.mean([r[m] for r in selected])), 3) for m in METRICS}

    variants = list(dict.fromkeys(r["variant"] for r in rows))
    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    return {v: {"overall": average([r for r in rows if r["variant"] == v]),
                **{s: average([r for r in rows if r["variant"] == v and r["scene"] == s]) for s in scenes}}
            for v in variants}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    summary = summarise(run(seeds=args.seeds, variants=args.variants))
    scenes = [s for s in next(iter(summary.values())) if s != "overall"]
    print(f"{'':<24}" + "".join(f"{m:>12}" for m in METRICS))
    for v, table in summary.items():
        print(f"{v:<24}" + "".join(f"{table['overall'][m]:>12}" for m in METRICS))
    print(f"\n{'HOTA by scene':<24}" + "".join(f"{s:>12}" for s in scenes))
    for v, table in summary.items():
        print(f"{v:<24}" + "".join(f"{table[s]['HOTA']:>12}" for s in scenes))
    if args.write:
        path = Path(__file__).resolve().parents[1] / "docs" / "benchmark.json"
        path.write_text(json.dumps({"seeds": args.seeds, "results": summary}, indent=1) + "\n")
        print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
