# Drone Traffic Detection & Tracking

[![CI](https://github.com/SiddhantSwan12/Traffic_Analysis_Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/SiddhantSwan12/Traffic_Analysis_Agent/actions/workflows/ci.yml)

*Built for the FlytBase Visual Hackathon.*

Detects, classifies and tracks every road user in drone footage, holding a
stable identity through occlusion, crossing paths and long dwell times.
Stationary vehicles are identified and suppressed. Output is an annotated
H.264 video with persistent IDs and motion trails, plus a per-frame CSV.

**Live demo: [traffic-analysis-agent.vercel.app](https://traffic-analysis-agent.vercel.app/)**

[![Live video view: tracked road users with persistent IDs, speeds and motion trails](docs/screenshots/live-video.jpg)](https://traffic-analysis-agent.vercel.app/)

## Dashboard

The [live dashboard](https://traffic-analysis-agent.vercel.app/) lets you explore
the finished analysis of a 6 min 39 s intersection capture. It shows existing
results; running the pipeline on new footage needs the local setup below. See
[DEPLOYMENT.md](DEPLOYMENT.md) for how it is hosted.

**Overview** - headline metrics, traffic volume by approach and the strongest signals in the capture.

![Overview: 947 road users tracked, 195 complete journeys, traffic volume chart](docs/screenshots/overview.jpg)

| Network map | Analytics |
|---|---|
| ![Network map: movements between approaches drawn on a street map](docs/screenshots/network-map.jpg) | ![Analytics: origin-destination matrix, turning movements and modal split](docs/screenshots/analytics.jpg) |
| Georeferenced movements, approaches and queues | Origin-destination matrix, turning movements, modal split |

| Traffic flow | Findings |
|---|---|
| ![Traffic flow: time-space diagram with one line per vehicle, coloured by speed](docs/screenshots/traffic-flow.jpg) | ![Findings: congestion origination and signal performance panels](docs/screenshots/findings.jpg) |
| Time-space diagram, one line per vehicle | Where congestion began, and whether the junction behaves as signal-controlled |

## Tracking accuracy

The real footage has no hand-labelled ground truth, so accuracy is measured on
synthetic drone scenes where every position is known. Each scene isolates one
thing that breaks trackers. The frames are really drawn, so appearance matching
and camera compensation work on pixels, and the detections carry the faults of a
small-object detector: jitter, misses, weak scores, wrong classes, false alarms.

```bash
python -m benchmark.run        # 5 scenes x 4 seeds x 6 variants
```

| Variant | HOTA | IDF1 | MOTA | ID switches per clip |
|---|---|---|---|---|
| **Full tracker** | 0.798 | 0.931 | 0.879 | 1.9 |
| No appearance | 0.793 | 0.923 | 0.878 | 3.4 |
| No camera compensation | 0.787 | 0.921 | 0.878 | 1.9 |
| No weak detections | 0.785 | 0.919 | 0.866 | 1.1 |
| No re-identification | 0.796 | 0.928 | 0.879 | 1.9 |
| IoU + Kalman only | 0.740 | 0.854 | 0.860 | 13.1 |

HOTA per scene shows where each part earns its place:

| Variant | crossing | occlusion | queue | moving camera | clutter |
|---|---|---|---|---|---|
| **Full tracker** | 0.812 | 0.852 | 0.851 | 0.821 | 0.653 |
| No appearance | 0.807 | 0.849 | 0.851 | 0.805 | 0.654 |
| No camera compensation | 0.812 | 0.852 | 0.851 | 0.768 | 0.653 |
| No weak detections | 0.811 | 0.848 | 0.851 | 0.820 | 0.595 |
| No re-identification | 0.812 | 0.844 | 0.851 | 0.821 | 0.653 |
| IoU + Kalman only | 0.811 | 0.840 | 0.851 | 0.600 | 0.597 |

What this says about the design:

- **Camera compensation matters when the camera moves.** Without it, HOTA on the moving-camera
  scene falls from 0.821 to 0.768.
- **Weak detections matter when the detector is poor.** They lift the clutter
  scene from 0.595 to 0.653 and do almost nothing elsewhere. They also cost a
  few extra ID switches.
- **Appearance and re-identification help only a little here.** Kalman
  prediction already carries most vehicles through a crossing or a short
  occlusion.

The limits of the benchmark: vehicles are simple shapes on smooth paths, so these
scores compare versions of this tracker. They do not predict accuracy on real
video and cannot be compared with published results on VisDrone or MOT17. YOLO
itself is not part of the test. The metric code gives the same HOTA, IDF1, MOTA
and switch counts as [TrackEval](https://github.com/JonathonLuiten/TrackEval) on
eleven sequences.

## What it produces

| Output | Contents |
|---|---|
| `output/<name>_annotated.mp4` | boxes + persistent ID + mode + speed + motion trail + live HUD |
| `output/<name>_tracks.csv` | one row per object per frame: id, mode, box, centre, km/h, length, parked flag |
| `output/<name>_report.json` | unique road users per mode, track-duration stats, scale calibration |
| `output/<name>_detections.parquet` | raw detections, cached so tracking can be re-tuned without re-running YOLO |

## Install

Python 3.11 or newer.

```bash
pip install -r requirements-detect.txt     # everything, including YOLO
pip install -r requirements.txt            # analysis and dashboard only
```

For an NVIDIA card, install the matching torch build first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

The `cu128` index matters: an RTX 50-series card is Blackwell (`sm_120`) and the
default PyPI wheels do not carry kernels for it. The device is picked
automatically (CUDA, then Apple GPU, then CPU); `--device` overrides it.

YOLO weights come from Hugging Face, and loading a `.pt` file can run code inside
it. The three models named in `vtrack/config.py` are therefore pinned to a fixed
commit. For any other model, use a source you trust and pin it:
`--model owner/repo@commit`.

## Run

```bash
# 20-second preview first - always. Judge quality before spending the full run.
python run.py --video Dataset_Video/Intersection_1080p.MP4 --preview 20

# full pass
python run.py --video Dataset_Video/Intersection_1080p.MP4

# re-tune tracking without re-running YOLO (the expensive stage)
python run.py --video Dataset_Video/Intersection_1080p.MP4 --from-detections

# re-render only: trails, labels, parked visibility
python run.py --video Dataset_Video/Intersection_1080p.MP4 --render-only --show-parked
python run.py --video Dataset_Video/Intersection_1080p.MP4 --render-only --labels id
```

The three stages cache to disk, so iteration is cheap: `--from-detections`
skips YOLO (the expensive part, ~8 f/s) and re-runs tracking onward at ~40 f/s;
`--render-only` re-draws from the finished tracks in seconds.

Labels: `--labels full` (`12 motorcycle 34`), `compact` (`12 m/c 34`, default)
or `id` (`12`, class shown by the box's coloured cap). Labels are placed with an
occupancy grid — bigger objects claim space first, and a label that cannot fit
without overlapping degrades to the bare ID and then to nothing, so dense
clusters stay readable instead of turning into a pile of text.

### Local dashboard

```bash
python dashboard/backend/main.py                      # API on 127.0.0.1:8000
cd dashboard/frontend && npm ci && npm run dev        # http://localhost:3000
```

The dashboard can start two jobs, a 20-second preview and an analytics re-run. A
browser lets any website open a socket to localhost, so the server refuses other
origins, checks the host name, and accepts only a job name, never arguments. Jobs
write to `output/_jobs`, away from the results being shown.

## Tests

No GPU, model weights or footage needed:

```bash
pip install -r requirements-dev.txt
pytest
```

They cover the geometry, kinematics, network and traffic-flow maths on scenes
with known answers, the tracking benchmark, the full command line on a generated
video, and the dashboard server.

## The 7 classes

The detector is trained on VisDrone's 10 labels; the brief asks for 7 transport
modes. LGV and HGV are *weight* categories that appearance alone cannot
settle from the air, so they are resolved by physical length.

| VisDrone | mode | then refined by length |
|---|---|---|
| `pedestrian`, `people` | pedestrian | — |
| `bicycle`, `motor`, `tricycle`, `awning-tricycle` | motorcycle | — |
| `car` | car | > 6.2 m → LGV |
| `van` | LGV | > 7.5 m → truck, > 9.5 m → HGV |
| `truck` | truck | > 9.5 m → HGV |
| `bus` | bus | < 7.0 m → LGV |

Length comes from a **metres-per-pixel model calibrated against cars**. The
gimbal sits at about −63°, so scale varies down the frame; the model fits
apparent car length against image row and inverts it. Using `max(width, height)`
of the axis-aligned box is deliberate — for a 4.3 × 1.8 m rectangle that
quantity stays within ~1% of 4.3 m at *every* rotation angle, which makes it an
unusually stable ruler. The same model gives speed in km/h.

Class is decided **per track, not per frame**: a confidence-weighted vote over
the object's entire history. This is what stops the label flickering
car → van → truck between frames.

## How the hard requirements are met

**Stable identity through occlusion.** Three layers. Unmatched tracks keep being
Kalman-predicted and stay eligible for matching for 90 frames (3 s). Beyond
that they move to a long-term gallery — still predicted forward, so a vehicle
that reappears 600 px from where it vanished is matched against where it
*should* be, not where it was last seen — and are recovered on appearance plus a
25 m spatial gate for up to 20 s. Finally, gaps of ≤ 30 frames are filled by
interpolation so boxes never blink.

**Stable identity through crossing paths.** Association fuses IoU with a 124-D
colour/layout descriptor (6×6 BGR grid + saturation-weighted hue histogram,
EMA-updated per track), and adds a soft penalty for matching across transport
modes. Two vehicles that overlap for a few frames stay distinguishable by
appearance even when geometry is ambiguous.

**Stable identity through long dwell.** A vehicle halted at a signal is still
detected every frame, so it stays matched by IoU while its Kalman velocity
decays to zero. No timeout applies while it remains visible.

**Camera-motion compensation.** Even in a stationary hover the gimbal
micro-corrects. Left uncompensated, the Kalman filter absorbs that drift as
object velocity and mispredicts *every* box at once. A RANSAC affine fit over background
optical flow (detections masked out) removes it each frame.

## Stationary vehicles

A track is flagged `parked` and hidden only when **all four** hold: it has lived
≥ 3 s, moved above 0.7 m/s in < 5% of frames, has net displacement < 2.5 m, and
never covered more than 3 m within any 10-second window.

Requiring all four is what separates *parked* from *waiting*. A car stopped at a
red light for 90 s covers far more than that before and after the stop, so it
stays visible with its identity intact — exactly what the brief asks for.

Both motion measurements deliberately avoid frame-to-frame differencing. Box
jitter is zero-mean, but taking `|difference|` first and averaging afterwards
*rectifies* that noise into a positive bias, which makes a perfectly static
object appear to crawl at a few km/h and slowly accumulate metres of phantom
travel. Speed is therefore measured as displacement across a ±7-frame window,
and path length over centres resampled every 0.5 s. Both cancel the jitter
instead of accumulating it.

This also removes the building-facade false positives **automatically**: a
detector hallucinating cars on a rooftop produces perfectly static tracks, which
satisfy all four conditions. No hand-drawn exclusion rectangle is needed, and
nothing has to be recalibrated per camera angle. `--show-parked` reveals them if
you want to inspect what was suppressed.

## Why detection changed

The earlier approach ran SAHI sliced inference on every 5th frame, then held
stale boxes for the intervening frames — which is what produced the visible lag
and flicker. Two changes:

- **Every frame is processed.** Tracking quality depends on dense temporal
  sampling far more than on detector strength.
- **Tiles are batched into one forward pass** instead of SAHI's sequential
  slicing, and duplicates are removed by geometry rather than by NMS
  heuristics. Each tile owns an exclusive "core" region; a detection is kept
  only from the tile whose core contains its centre. Because the 200 px overlap
  exceeds the largest object, an object centred in a core is *provably* whole
  within that tile. The cores partition the frame exactly once — asserted in
  the test suite.

Detector confidence is deliberately low (0.15). Recall is cheap here and the
tracker is the filter: weak detections feed ByteTrack's second association
stage, which is what keeps a partially-occluded vehicle alive.

## Tuning

Everything lives in `vtrack/config.py`.

| Symptom | Knob |
|---|---|
| Missing small objects | `detect.conf` ↓, or `detect.model` → `mshamrai/yolov8x-visdrone` |
| Too many false positives | `post.min_track_len` ↑, `post.min_track_hits` ↑ |
| IDs switch when vehicles cross | `track.w_appearance` ↑, `track.app_gate` ↓ |
| IDs lost through long occlusion | `track.reid_max_age` ↑, `track.reid_dist` ↑ |
| Waiting vehicles wrongly hidden | `post.parked_window_disp_m` ↓, `post.parked_moving_frac` ↑ |
| Parked cars still showing | `post.parked_net_disp_m` ↑ |
| Boxes look jittery | `post.smooth_window` ↑ |
| Trails too long/short | `render.trail_frames` |

## Layout

```
run.py                 CLI: detect -> track -> post-process -> render
vtrack/config.py       every tunable, in one place
vtrack/detector.py     batched tiled YOLO, core-region deduplication
vtrack/tracker.py      association, appearance, ReID gallery
vtrack/kalman.py       8-state constant-velocity filter
vtrack/cmc.py          camera-motion compensation
vtrack/postprocess.py  interpolation, smoothing, class vote, speed, parked
vtrack/taxonomy.py     VisDrone -> 7 modes, metric scale model
vtrack/telemetry.py    DJI .srt parsing
vtrack/render.py       annotated video, piped straight to ffmpeg
benchmark/             tracking metrics, synthetic scenes, ablation
dashboard/             FastAPI server and Next.js front end
tests/                 no GPU, weights or footage required
```

Rendering pipes raw frames into ffmpeg over stdin, so the multi-gigabyte
intermediate file the earlier version wrote is never created. With
`h264_nvenc` the encode is GPU-accelerated.
