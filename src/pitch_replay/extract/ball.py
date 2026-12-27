"""Maximum-confidence speed-constrained ball path, separately per usable span."""

import numpy as np
import pandas as pd
from .homography import project
from .calibration import FrameMapping

# Measured on two passages of one broadcast match with the stock COCO detector:
# loose balls peak at 0.68-0.80, while knee straps, shirt crests and touch flags
# never exceed 0.62. A sighting needs one clear frame; the rest may be weaker.
RUGBY_STOCK_PEAK = 0.65
RUGBY_STOCK_FLOOR = 0.3

BALL_COLUMNS = ["frame", "x", "y", "observed", "confidence"]


def _clear_sightings(path, fps, bridge_s):
    """Drop the parts of a path, split at long gaps, that never look like a ball."""
    parts = []
    for point in path:
        if not parts or (point[0] - parts[-1][-1][0]) / fps > bridge_s + 1e-8:
            parts.append([])
        parts[-1].append(point)
    clear = [part for part in parts if max(p[3] for p in part) >= RUGBY_STOCK_PEAK]
    return [point for part in clear for point in part]


def select_ball(
    dets: pd.DataFrame,
    mappings: list[FrameMapping],
    fps: float,
    max_speed: float = 40.0,
    bridge_s: float = 0.4,
) -> pd.DataFrame:
    # Dataframe metadata preserves the published call signature while allowing
    # producers to carry their configured regulation-pitch bounds.
    length = float(dets.attrs.get("pitch_length", 105.0))
    width = float(dets.attrs.get("pitch_width", 68.0))
    candidates = dets.loc[dets.cls.eq("ball")]
    # Only the stock detector: other weights have their own confidence scale.
    strict = dets.attrs.get("sport") == "rugby" and dets.attrs.get("stock_detector")
    if strict:
        candidates = candidates.loc[candidates.confidence >= RUGBY_STOCK_FLOOR]
    by_frame = {int(f): g for f, g in candidates.groupby("frame")}
    rows, spans, current, previous_sid = [], [], [], None
    for f, m in enumerate(mappings):
        if not m.usable or m.H is None or (current and m.segment_id != previous_sid):
            if current:
                spans.append(current)
                current = []
        if m.usable and m.H is not None:
            current.append(f)
        previous_sid = m.segment_id
    if current:
        spans.append(current)
    for span in spans:
        points = []
        for f in span:
            g = by_frame.get(f)
            if g is None:
                continue
            xy = np.column_stack(((g.x1 + g.x2) / 2, (g.y1 + g.y2) / 2))
            pitch = project(mappings[f].H, xy)
            for (x, y), conf in zip(pitch, g.confidence):
                if (
                    np.isfinite([x, y]).all()
                    and abs(x) <= length / 2 + 2
                    and abs(y) <= width / 2 + 2
                ):
                    points.append((f, x, y, float(conf)))
        if not points:
            continue
        arr = np.array(points)
        # Rugby paints no spots to mistake for a ball, and its ball often rests.
        spots = (
            np.empty((0, 2))
            if dets.attrs.get("sport") == "rugby"
            else np.array([[-length / 2 + 11, 0], [0, 0], [length / 2 - 11, 0]])
        )
        stationary = np.zeros(len(arr), bool)
        for i, p in enumerate(arr):
            dt = np.abs(arr[:, 0] - p[0]) / fps
            dist = np.linalg.norm(arr[:, 1:3] - p[1:3], axis=1)
            support = arr[(dt <= 0.6) & (dist <= 0.6), 0]
            # Detect a long spatially stationary run, allowing projection jitter.
            # Per-edge speed alone mistakes jitter for a moving real ball.
            stationary[i] = (
                len(np.unique(support)) >= max(3, round(0.5 * fps))
                and np.ptp(support) / fps >= 0.8
            )
        keep = np.ones(len(arr), bool)
        for i, p in enumerate(arr):
            if not (np.linalg.norm(spots - p[1:3], axis=1) <= 1.0).any():
                continue
            dt = np.abs(arr[:, 0] - p[0]) / fps
            dist = np.linalg.norm(arr[:, 1:3] - p[1:3], axis=1)
            # Nearby temporal support must actually move; persistent paint
            # detections alone cannot validate a candidate on a pitch spot.
            moving = (
                (dt > 0) & (dt <= bridge_s) & (dist > 0.35) & (dist <= max_speed * dt)
            )
            keep[i] = moving.any() and not stationary[i]
        stationary = stationary[keep]
        points = [p for p, k in zip(points, keep) if k]
        if not points:
            continue
        arr = np.array(points)
        weight = arr[:, 3] * np.where(stationary, 0.05, 1.0)
        score, prev = weight.copy(), np.full(len(arr), -1, dtype=int)
        for i in range(1, len(arr)):
            dt = (arr[i, 0] - arr[:i, 0]) / fps
            dist = np.linalg.norm(arr[i, 1:3] - arr[:i, 1:3], axis=1)
            valid = (dt > 0) & (dist <= max_speed * dt)
            if valid.any():
                choices = np.flatnonzero(valid)
                # Stationary continuations earn little confidence, regardless
                # of how many consecutive frames the detector sees the mark.
                reward = np.where(
                    dist[choices] / dt[choices] < 0.5, weight[i] * 0.05, weight[i]
                )
                totals = score[choices] + reward
                best = int(np.argmax(totals))
                j = choices[best]
                if totals[best] > score[i]:
                    score[i] = totals[best]
                    prev[i] = j
        path, idx = [], int(np.argmax(score))
        while idx >= 0:
            path.append(points[idx])
            idx = prev[idx]
        path.reverse()
        if strict:
            path = _clear_sightings(path, fps, bridge_s)
        for i, (f, x, y, c) in enumerate(path):
            if i:
                pf, px, py, _ = path[i - 1]
                if 1 < f - pf and (f - pf) / fps <= bridge_s + 1e-8:
                    for gap in range(pf + 1, f):
                        t = (gap - pf) / (f - pf)
                        rows.append(
                            (gap, (1 - t) * px + t * x, (1 - t) * py + t * y, True, 0.5)
                        )
            rows.append((f, x, y, True, c))
    result = pd.DataFrame(rows, columns=BALL_COLUMNS)
    result["frame"] = result.frame.astype("int64")
    result["observed"] = result.observed.astype(bool)
    return result.sort_values("frame").reset_index(drop=True)
