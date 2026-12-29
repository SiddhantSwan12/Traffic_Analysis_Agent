"""Synthetic drone footage with exact ground truth.

Each scene isolates one thing that breaks trackers. Frames are really drawn, so the
appearance descriptor and the optical flow see pixels, and detections are made from
the ground truth with the faults a small-object detector has: jitter, misses, weak
scores on part-hidden vehicles, wrong classes and false alarms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

W, H, FPS, FRAMES = 960, 540, 30, 360
CLASSES = {0: "pedestrian", 3: "car", 4: "van", 9: "motor"}
# Traffic is mostly white, silver, grey and black, so colour alone rarely settles identity.
PAINT = np.array([[235, 235, 235], [190, 190, 190], [120, 120, 120], [45, 45, 45],
                  [225, 225, 230], [60, 60, 65], [40, 40, 170], [150, 80, 30]])
MIN_VISIBLE = 0.30       # less than this and even a person would not label it


@dataclass
class Vehicle:
    id: int
    path: np.ndarray                  # (frames, 2) centre in world pixels; NaN when absent
    size: tuple[int, int]             # drawn width and height
    colour: np.ndarray
    cls: int = 3


@dataclass
class Scene:
    vehicles: list[Vehicle]
    buildings: list[tuple[int, int, int, int]] = field(default_factory=list)
    camera: np.ndarray = field(default_factory=lambda: np.zeros((FRAMES, 2)))
    miss: float = 0.05
    confidence: float = 0.80          # typical score of a fully visible vehicle
    false_alarms: float = 0.3         # expected per frame


def _vehicle(rng, i, path, horizontal=True, cls=3):
    length, width = (24, 11) if cls == 9 else (int(rng.integers(38, 48)), int(rng.integers(18, 23)))
    colour = PAINT[rng.integers(len(PAINT))] + rng.integers(-12, 13, 3)
    return Vehicle(i, path, (length, width) if horizontal else (width, length),
                   np.clip(colour, 0, 255), cls)


def _drive(start, velocity, enter=0):
    t = np.arange(FRAMES)[:, None] - enter
    path = np.asarray(start, float) + np.asarray(velocity, float) * t
    path[:max(enter, 0)] = np.nan
    return path


def crossing(rng):
    """Two streams cross at a junction, so boxes overlap and separate again."""
    vehicles = []
    for k in range(22):
        if k % 2:
            lane, direction = divmod(k // 2, 2)
            speed = rng.uniform(3.0, 5.0) * (1 if direction else -1)
            path = _drive((-30 if speed > 0 else W + 30, 215 + 28 * (lane % 4)), (speed, 0), int(rng.integers(0, 200)))
            vehicles.append(_vehicle(rng, k, path))
        else:
            speed = rng.uniform(2.5, 4.5) * (1 if k % 4 else -1)
            path = _drive((430 + 28 * (k // 2 % 4), -30 if speed > 0 else H + 30), (0, speed), int(rng.integers(0, 220)))
            vehicles.append(_vehicle(rng, k, path, horizontal=False))
    return Scene(vehicles)


def occlusion(rng):
    """Vehicles pass behind buildings: most for one to three seconds, some for longer."""
    vehicles = []
    for k in range(14):
        speed = rng.uniform(1.6, 4.2)
        path = _drive((rng.uniform(-60, 240), 60 + 32 * k), (speed, 0))
        vehicles.append(_vehicle(rng, k, path))
    return Scene(vehicles, buildings=[(380, 40, 590, 280), (420, 300, 570, 520)])


def queue(rng):
    """Vehicles brake behind each other, wait bumper to bumper, then pull away."""
    vehicles, green = [], 230
    for lane in range(5):
        stop = 640.0
        for k in range(6):
            v = _vehicle(rng, len(vehicles), None)
            x, speed, path = -60.0 - 120 * k, 5.0, []
            go = green + 14 * k
            for f in range(FRAMES):
                gap = stop - x
                target = 5.0 if f >= go or gap > 90 else max(0.0, gap / 18)
                speed += np.clip(target - speed, -0.5, 0.18)
                x += max(speed, 0)
                path.append((x, 170 + 34 * lane))
            stop -= v.size[0] + 7
            v.path = np.array(path, float)
            vehicles.append(v)
    return Scene(vehicles)


def gimbal(rng):
    """A dense stream filmed while the camera sways and twitches."""
    scene = crossing(rng)
    t = np.arange(FRAMES)
    sway = np.stack([26 * np.sin(t / 17), 18 * np.sin(t / 11 + 1)], 1)
    twitch = np.zeros((FRAMES, 2))
    for f in rng.choice(np.arange(20, FRAMES), 14, replace=False):
        twitch[f:] += rng.uniform(-16, 16, 2)
    scene.camera = sway + twitch - (sway + twitch)[0]
    return scene


def clutter(rng):
    """Small motorcycles weaving through each other, seen by a poor detector."""
    vehicles = []
    for k in range(26):
        speed = rng.uniform(1.8, 4.0) * (1 if k % 2 else -1)
        path = _drive((rng.uniform(0, W), 180 + 7 * k), (speed, 0))
        path[:, 1] += 9 * np.sin(np.arange(FRAMES) / rng.uniform(14, 30) + rng.uniform(0, 6))
        vehicles.append(_vehicle(rng, k, path, cls=9))
    return Scene(vehicles, miss=0.25, confidence=0.55, false_alarms=2.0)


SCENES = {f.__name__: f for f in (crossing, occlusion, queue, gimbal, clutter)}


def _background(rng, margin):
    h, w = H + 2 * margin, W + 2 * margin
    coarse = cv2.resize(rng.integers(70, 130, (h // 24, w // 24), np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.integers(0, 60, (h, w), np.uint8), (0, 0), 1.2)
    return cv2.cvtColor(cv2.addWeighted(coarse, 0.9, fine, 0.9, 0), cv2.COLOR_GRAY2BGR)


def frames(name: str, seed: int):
    """Yield (image, gt_ids, gt_boxes, det_boxes, det_scores, det_classes) per frame."""
    rng = np.random.default_rng([seed, list(SCENES).index(name)])
    scene = SCENES[name](rng)
    margin = int(np.abs(scene.camera).max()) + 8
    world = _background(rng, margin)

    for f in range(FRAMES):
        shift = scene.camera[f]
        ox, oy = (int(round(margin + s)) for s in shift)
        image = world[oy:oy + H, ox:ox + W].copy()
        dx, dy = margin - ox, margin - oy
        owner = np.full((H, W), -1, np.int32)          # which vehicle each pixel shows
        boxes = {}
        for v in scene.vehicles:
            cx, cy = v.path[f]
            if not np.isfinite(cx):
                continue
            w, h = v.size
            box = np.array([cx - w / 2 + dx, cy - h / 2 + dy, cx + w / 2 + dx, cy + h / 2 + dy])
            x1, y1, x2, y2 = np.round(np.clip(box, 0, [W, H, W, H])).astype(int)
            if x2 - x1 < 3 or y2 - y1 < 3:
                continue
            boxes[v.id] = (box, w * h)
            image[y1:y2, x1:x2] = v.colour
            wx, wy = (x2 - x1) // 4, (y2 - y1) // 4     # windscreen
            image[y1 + wy:y2 - wy, x1 + wx:x1 + 2 * wx] = v.colour // 3
            owner[y1:y2, x1:x2] = v.id
        for bx1, by1, bx2, by2 in scene.buildings:
            a, b = max(by1 + dy, 0), max(bx1 + dx, 0)
            image[a:by2 + dy, b:bx2 + dx] = (96, 104, 112)
            owner[a:by2 + dy, b:bx2 + dx] = -1

        ids, truth, det, scores, classes = [], [], [], [], []
        for v in scene.vehicles:
            if v.id not in boxes:
                continue
            box, area = boxes[v.id]
            visible = float((owner == v.id).sum()) / area
            box = np.clip(box, 0, [W, H, W, H])
            if visible >= MIN_VISIBLE:
                ids.append(v.id)
                truth.append(box)
            if visible < 0.2 or rng.random() < scene.miss:
                continue
            size = np.array([box[2] - box[0], box[3] - box[1]] * 2)
            det.append(box + rng.normal(0, 0.035, 4) * size)
            scores.append(np.clip(rng.normal(scene.confidence, 0.08) * min(1.0, 0.35 + 0.65 * visible), 0.05, 0.98))
            classes.append(4 if v.cls == 3 and rng.random() < 0.08 else v.cls)
        for _ in range(rng.poisson(scene.false_alarms)):
            x, y = rng.uniform(0, W - 40), rng.uniform(0, H - 20)
            det.append(np.array([x, y, x + rng.uniform(15, 45), y + rng.uniform(10, 25)]))
            scores.append(rng.uniform(0.15, 0.62))
            classes.append(3)
        yield (image, np.array(ids, int), np.array(truth, float).reshape(-1, 4),
               np.array(det, np.float32).reshape(-1, 4), np.array(scores, np.float32), np.array(classes, np.int32))
