"""Segment-local measurement cleanup."""

import numpy as np
import pandas as pd
from ..tracking import Segment


def clean_tracks(
    pos: pd.DataFrame,
    fps: float,
    segments: list[Segment],
    smooth_s: float = 0.4,
    max_speed: float = 12.0,
    carry_s: float = 2.0,
) -> pd.DataFrame:
    result = pos.iloc[:0].copy()
    if "observed" not in result:
        result["observed"] = pd.Series(dtype=bool)
    if "confidence" not in result:
        result["confidence"] = pd.Series(dtype=float)
    pieces = []
    window = max(1, round(smooth_s * fps))
    # An odd centred window avoids a systematic half-frame displacement.
    if window % 2 == 0:
        window += 1
    for sid, s in enumerate(segments):
        if not s.usable:
            continue
        subset = pos.loc[pos.frame.between(s.start_frame, s.end_frame)]
        for _, g in subset.groupby("track_id"):
            g = g.sort_values("frame").copy()
            xy = g[["x", "y"]].to_numpy(dtype=float)
            frames = g.frame.to_numpy()
            keep = np.ones(len(g), bool)
            # Test the two immediate neighbours independently. A bad first
            # measurement must not become the reference for the whole track.
            for i in range(len(g)):
                neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(g)]
                keep[i] = not neighbours or not all(
                    np.linalg.norm(xy[i] - xy[j]) * fps / abs(frames[i] - frames[j])
                    > max_speed
                    for j in neighbours
                )
            g = g.loc[keep].copy()
            if len(g) < 3:
                continue
            g["observed"] = True
            if "confidence" not in g:
                g["confidence"] = 1.0
            # Never smooth across missing frames, cuts or rejected jumps.
            runs = g.frame.diff().ne(1).cumsum()
            for axis in ["x", "y"]:
                g[axis] = g.groupby(runs)[axis].transform(
                    lambda v: v.rolling(window, center=True, min_periods=1).mean()
                )
            pieces.append(g)
            last = g.iloc[-1]
            count = min(round(carry_s * fps), s.end_frame - int(last.frame))
            if count > 0 and len(g) / fps >= 0.4:
                carried = pd.DataFrame([last.to_dict() for _ in range(count)])
                carried["frame"] = np.arange(
                    int(last.frame) + 1, int(last.frame) + count + 1
                )
                carried["observed"] = False
                carried["confidence"] = 0.0
                pieces.append(carried)
    if pieces:
        result = (
            pd.concat(pieces, ignore_index=True)
            .sort_values(["frame", "track_id"])
            .reset_index(drop=True)
        )
        result["frame"] = result.frame.astype("int64")
        result["track_id"] = result.track_id.astype("int64")
        result["observed"] = result.observed.astype(bool)
    return result
