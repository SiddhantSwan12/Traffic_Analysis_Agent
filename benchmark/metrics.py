"""Multi-object tracking metrics: HOTA, IDF1 and MOTA.

Input is one entry per frame: (ground-truth ids, tracker ids, IoU matrix).

* MOTA (Bernardin & Stiefelhagen, 2008) mostly reflects detection: misses, false
  boxes, and a small penalty per identity switch.
* IDF1 (Ristani et al., 2016) asks how long each identity was held, under the best
  one-to-one matching of whole trajectories.
* HOTA (Luiten et al., 2021) is the geometric mean of detection accuracy (DetA)
  and association accuracy (AssA), averaged over 19 overlap thresholds.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)


def _index(frames, column):
    return {k: i for i, k in enumerate(sorted({int(x) for f in frames for x in f[column]}))}


def evaluate(frames, min_iou: float = 0.5) -> dict[str, float]:
    gi, ti = _index(frames, 0), _index(frames, 1)
    frames = [(np.array([gi[int(g)] for g in gt], int), np.array([ti[int(t)] for t in tr], int),
               np.asarray(iou, float).reshape(len(gt), len(tr))) for gt, tr, iou in frames]
    ng, nt = len(gi), len(ti)
    gt_len, tr_len = np.zeros(ng), np.zeros(nt)
    for gt, tr, _ in frames:
        gt_len[gt] += 1
        tr_len[tr] += 1
    return {**_hota(frames, gt_len, tr_len), **_idf1(frames, gt_len, tr_len, min_iou),
            **_clear(frames, gt_len.sum(), min_iou)}


def _hota(frames, gt_len, tr_len):
    ng, nt = len(gt_len), len(tr_len)
    potential = np.zeros((ng, nt))
    for gt, tr, iou in frames:
        union = iou.sum(0)[None, :] + iou.sum(1)[:, None] - iou
        potential[np.ix_(gt, tr)] += np.divide(iou, union, out=np.zeros_like(iou), where=union > 1e-9)
    # trajectories that agree over the whole clip are preferred in every frame
    alignment = potential / np.maximum(gt_len[:, None] + tr_len[None, :] - potential, 1e-9)

    pairs = np.zeros((len(ALPHAS), ng, nt))
    for gt, tr, iou in frames:
        if not len(gt) or not len(tr):
            continue
        r, c = linear_sum_assignment(-(alignment[np.ix_(gt, tr)] * iou))
        for a, alpha in enumerate(ALPHAS):
            hit = iou[r, c] >= alpha - 1e-9
            pairs[a, gt[r[hit]], tr[c[hit]]] += 1
    tp = pairs.sum((1, 2))
    det_a = tp / np.maximum(gt_len.sum() + tr_len.sum() - tp, 1)
    overlap = pairs / np.maximum(gt_len[None, :, None] + tr_len[None, None, :] - pairs, 1)
    ass_a = (pairs * overlap).sum((1, 2)) / np.maximum(tp, 1)
    return {"HOTA": float(np.sqrt(det_a * ass_a).mean()),
            "DetA": float(det_a.mean()), "AssA": float(ass_a.mean())}


def _idf1(frames, gt_len, tr_len, min_iou):
    overlap = np.zeros((len(gt_len), len(tr_len)))
    for gt, tr, iou in frames:
        overlap[np.ix_(gt, tr)] += iou >= min_iou
    r, c = linear_sum_assignment(-overlap)
    total = gt_len.sum() + tr_len.sum()
    return {"IDF1": float(2 * overlap[r, c].sum() / total) if total else 0.0}


def _clear(frames, n_gt, min_iou):
    last: dict[int, int] = {}          # ground-truth id -> tracker id it was last matched to
    previous: dict[int, int] = {}      # matches of the previous frame only
    misses = false_pos = switches = 0
    for gt, tr, iou in frames:
        if not len(gt) or not len(tr):
            misses += len(gt)
            false_pos += len(tr)
            continue
        # keep last frame's pairs where they still hold, then prefer the best overlap
        kept = np.array([[previous.get(int(g)) == int(t) for t in tr] for g in gt])
        score = np.where(iou >= min_iou - 1e-9, 1000 * kept + iou, 0)
        r, c = linear_sum_assignment(-score)
        matches = {int(gt[i]): int(tr[j]) for i, j in zip(r, c) if score[i, j] > 0}
        switches += sum(last.get(g, t) != t for g, t in matches.items())
        misses += len(gt) - len(matches)
        false_pos += len(tr) - len(matches)
        last.update(matches)
        previous = matches
    return {"MOTA": float(1 - (misses + false_pos + switches) / max(n_gt, 1)),
            "id_switches": int(switches)}
