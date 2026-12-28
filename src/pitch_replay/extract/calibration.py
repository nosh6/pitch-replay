"""Assisted calibration and bidirectional grass-feature camera propagation."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Protocol
import cv2
import numpy as np
from ..sports import SPORTS, Pitch
from ..tracking import Segment
from .video import VideoReader
from .homography import CalibrationError, Lens, fit_homography, project
from .lines import line_samples, refine_on_lines
from .pitch_model import pitch_landmarks


@dataclass
class Keyframe:
    frame: int
    points: dict[str, tuple[float, float]]
    confirmed: list[str] | None = None  # None: legacy file, all supplied points clicked

    def confirmed_points(self):
        return (
            self.points
            if self.confirmed is None
            else {n: p for n, p in self.points.items() if n in self.confirmed}
        )


@dataclass
class Calibration:
    video: str
    fps: float
    pitch_length: float
    pitch_width: float
    keyframes: list[Keyframe]
    sport: str = "football"  # files written before rugby support carry no sport
    in_goal: float = 0.0

    @property
    def pitch(self) -> Pitch:
        return Pitch(self.sport, self.pitch_length, self.pitch_width, self.in_goal)


def save_calibration(c: Calibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format_version": 1, **asdict(c)}, indent=2) + "\n")


def load_calibration(path: Path) -> Calibration:
    try:
        data = json.loads(Path(path).read_text())
        if data.pop("format_version") != 1:
            raise ValueError("unsupported format_version")
        data["keyframes"] = [
            Keyframe(
                k["frame"],
                {n: tuple(p) for n, p in k["points"].items()},
                k.get("confirmed"),
            )
            for k in data["keyframes"]
        ]
        c = Calibration(**data)
        if c.sport not in SPORTS:
            raise ValueError(f"unknown sport: {c.sport}")
        # Incomplete click sessions are valid files; extraction validates their fits.
        table = pitch_landmarks(c.pitch)
        for k in c.keyframes:
            for name, point in k.points.items():
                if (
                    name not in table
                    or np.asarray(point).shape != (2,)
                    or not np.isfinite(point).all()
                ):
                    raise CalibrationError(
                        f"keyframe {k.frame}: invalid landmark {name}"
                    )
        return c
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"Invalid calibration {path}: {exc}") from exc


def validate_calibration(c):
    if not np.isfinite(c.fps) or c.fps <= 0:
        raise CalibrationError("calibration fps must be positive")
    table = pitch_landmarks(c.pitch)
    if not c.keyframes:
        raise CalibrationError("calibration has no keyframes")
    fitted = {}
    for k in c.keyframes:
        try:
            if not isinstance(k.frame, int) or k.frame < 0 or k.frame in fitted:
                raise CalibrationError("frame must be a unique nonnegative integer")
            unknown = set(k.points) - table.keys()
            if unknown:
                raise CalibrationError(
                    "unknown landmark: " + ", ".join(sorted(unknown))
                )
            points = k.confirmed_points()
            if len(points) < 4:
                raise CalibrationError("at least four confirmed landmarks required")
            fitted[k.frame] = fit_homography(
                list(points.values()), [table[n] for n in points]
            )
        except (ValueError, TypeError) as exc:
            raise CalibrationError(f"keyframe {k.frame}: {exc}") from exc
    return fitted


@dataclass
class FrameMapping:
    H: np.ndarray | None
    error_m: float
    usable: bool
    segment_id: int | None = None
    lens: Lens | None = None  # H then maps lens-corrected pixels

    def to_pitch(self, image_pts: np.ndarray) -> np.ndarray:
        """Pitch metres of source pixels."""
        points = image_pts if self.lens is None else self.lens.undistort(image_pts)
        return project(self.H, points)


class PitchMapper(Protocol):
    def map_frames(
        self, reader: VideoReader, segments: list[Segment]
    ) -> list[FrameMapping]: ...


def pitch_grid(length=105.0, width=68.0):
    return np.array(
        [
            (x, y)
            for x in np.linspace(-length * 0.45, length * 0.45, 6)
            for y in np.linspace(-width * 0.45, width * 0.45, 4)
        ],
        np.float32,
    )


def grass_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array([25, 35, 25]), np.array([95, 255, 255]))


def camera_motion(previous, current, boxes=None):
    """Pixels in previous -> pixels in current; None if tracking is untrustworthy."""
    scale = min(1.0, 960 / previous.shape[1])
    a = cv2.resize(previous, None, fx=scale, fy=scale) if scale != 1 else previous
    b = cv2.resize(current, (a.shape[1], a.shape[0]))
    mask = grass_mask(a)
    # Include line edges embedded in the grass while excluding stands/graphics.
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = (np.asarray(box) * scale).astype(int)
            cv2.rectangle(
                mask, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), 0, -1
            )
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ga, 800, 0.005, 7, mask=mask)
    if pts is None or len(pts) < 8:
        return None
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
        ga, gb, pts, None, winSize=(25, 25), maxLevel=3
    )
    if nxt is None:
        return None
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(
        gb, ga, nxt, None, winSize=(25, 25), maxLevel=3
    )
    if back is None:
        return None
    good = (
        ok.ravel().astype(bool)
        & ok2.ravel().astype(bool)
        & (np.linalg.norm(back - pts, axis=2).ravel() < 1.5)
    )
    if good.sum() < 8:
        return None
    A, inliers = cv2.findHomography(
        pts[good] / scale, nxt[good] / scale, cv2.RANSAC, 3 / scale
    )
    if (
        A is None
        or inliers.sum() < 8
        or not np.isfinite(A).all()
        or abs(np.linalg.det(A)) < 1e-9
    ):
        return None
    return A / A[2, 2]


class KeyframeFlowMapper:
    def __init__(
        self,
        calibration: Calibration,
        max_gap_s: float = 8.0,
        max_extrapolate_s: float = 3.0,
        max_error_m: float = 3.0,
    ):
        self.calibration = calibration
        self.max_gap_s, self.max_extrapolate_s, self.max_error_m = (
            max_gap_s,
            max_extrapolate_s,
            max_error_m,
        )
        self._fits = validate_calibration(calibration)
        for frame, fit in self._fits.items():
            if not np.isnan(fit.residual_m) and (
                not np.isfinite(fit.residual_m) or fit.residual_m > max_error_m
            ):
                raise CalibrationError(
                    f"keyframe {frame}: leave-one-out error {fit.residual_m:.3f} m exceeds {max_error_m:g} m"
                )
        self.boxes = None  # pipeline may supply people boxes for the feature mask

    def _motion(self, reader, segment, anchors):
        """Camera motion into each frame, corrected on the painted lines.

        `aligned` follows the camera from the first anchor on. Where two frames
        in a row align with the lines, the motion between them comes from the
        two alignments, so chaining it in either direction does not drift.
        """
        samples = line_samples(self.calibration.pitch)
        motion, aligned, corrected = {}, None, False
        previous = previous_boxes = None
        for f in range(segment.start_frame, segment.end_frame + 1):
            current = reader.read(f)
            boxes = (
                None
                if self.boxes is None
                else self.boxes.loc[
                    self.boxes.frame.eq(f), ["x1", "y1", "x2", "y2"]
                ].to_numpy()
            )
            A = None
            if previous is not None:
                A = motion[f] = camera_motion(previous, current, previous_boxes)
            before, was_corrected = aligned, corrected
            if f in anchors:
                predicted = self._fits[f].H
            elif aligned is not None and A is not None:
                predicted = aligned @ np.linalg.inv(A)
            else:
                predicted = None
            refined = (
                None
                if predicted is None
                else refine_on_lines(
                    current, predicted, self.calibration.pitch, boxes, samples=samples
                )
            )
            corrected = refined is not None
            aligned = refined if corrected else predicted
            # An anchor restarts the alignment, so the motion into it must keep
            # its own estimate: the closure at the anchor measures the error.
            if corrected and was_corrected and A is not None:
                target = refined
                if f in anchors:
                    target = refine_on_lines(
                        current,
                        before @ np.linalg.inv(A),
                        self.calibration.pitch,
                        boxes,
                        samples=samples,
                    )
                if target is not None:
                    step = np.linalg.inv(target) @ before
                    motion[f] = step / step[2, 2]
            previous, previous_boxes = current, boxes
        return motion

    def map_frames(
        self, reader: VideoReader, segments: list[Segment]
    ) -> list[FrameMapping]:
        n, fps = reader.info.n_frames, reader.info.fps
        if not np.isclose(fps, self.calibration.fps, rtol=0.001):
            raise CalibrationError(
                f"calibration fps {self.calibration.fps:g} does not match video fps {fps:g}"
            )
        result = [FrameMapping(None, float("inf"), False) for _ in range(n)]
        for sid, s in enumerate(segments):
            anchors = sorted(f for f in self._fits if s.start_frame <= f <= s.end_frame)
            if not s.usable or not anchors:
                continue
            motion = self._motion(reader, s, anchors)
            for f in range(s.start_frame, s.end_frame + 1):
                if f in self._fits:
                    fit = self._fits[f]
                    result[f] = FrameMapping(fit.H, fit.residual_m, True, sid)
                    continue
                left = max((k for k in anchors if k < f), default=None)
                right = min((k for k in anchors if k > f), default=None)
                if (
                    left is not None
                    and right is not None
                    and (right - left) / fps > self.max_gap_s
                ):
                    continue
                nearest = min(anchors, key=lambda k: abs(f - k))
                if (left is None or right is None) and abs(
                    f - nearest
                ) / fps > self.max_extrapolate_s:
                    continue
                candidates = {}
                for anchor in (left, right):
                    if anchor is None:
                        continue
                    H = self._fits[anchor].H.copy()
                    for edge in (
                        range(anchor + 1, f + 1) if anchor < f else range(anchor, f, -1)
                    ):
                        A = motion[edge]
                        if A is None:
                            break
                        H = H @ (np.linalg.inv(A) if anchor < f else A)
                    else:
                        candidates[anchor] = H / H[2, 2]
                both = left is not None and right is not None
                t = (f - left) / (right - left) if both else None
                # A failed/distant opposite chain must not erase a nearby trusted
                # anchor's estimate. Its uncertainty is unknown, never zero.
                near = (
                    both
                    and min(t, 1 - t) <= 0.15
                    and abs(f - nearest) / fps <= self.max_extrapolate_s
                )
                if not both or len(candidates) < 2:
                    if nearest in candidates and (not both or near):
                        result[f] = FrameMapping(
                            candidates[nearest], float("nan"), True, sid
                        )
                    continue
                a, b = candidates[left], candidates[right]
                # Compare the SAME visible image pixels. Full-pitch samples can
                # be far outside a broadcast image and magnify irrelevant drift.
                xs, ys = np.meshgrid(
                    np.linspace(0, reader.info.width - 1, 12),
                    np.linspace(0, reader.info.height - 1, 9),
                )
                pixels = np.column_stack((xs.ravel(), ys.ravel()))
                pa, pb = project(a, pixels), project(b, pixels)
                length, width = (
                    self.calibration.pitch.playing_length,
                    self.calibration.pitch_width,
                )
                ok = (
                    np.isfinite(pa).all(axis=1)
                    & np.isfinite(pb).all(axis=1)
                    & (np.abs(pa[:, 0]) <= length / 2)
                    & (np.abs(pa[:, 1]) <= width / 2)
                    & (np.abs(pb[:, 0]) <= length / 2)
                    & (np.abs(pb[:, 1]) <= width / 2)
                )
                if ok.sum() < 4:
                    continue
                closure = float(np.median(np.linalg.norm(pa[ok] - pb[ok], axis=1)))
                residuals = [self._fits[k].residual_m for k in (left, right)]
                flow_error = closure * 4 * t * (1 - t)
                error = (
                    flow_error + max(residuals)
                    if np.isfinite(residuals).all()
                    else float("nan")
                )
                # Unknown click uncertainty never disables a known flow gate.
                if (
                    not np.isfinite(flow_error)
                    or flow_error > self.max_error_m
                    or (np.isfinite(error) and error > self.max_error_m)
                ):
                    if near:
                        result[f] = FrameMapping(
                            candidates[nearest], float("nan"), True, sid
                        )
                    continue
                # Blend in pitch coordinates over the visible area, avoiding
                # extrapolation of either fit to unseen parts of the field.
                blended, _ = cv2.findHomography(
                    pixels[ok], (1 - t) * pa[ok] + t * pb[ok], 0
                )
                if blended is not None and np.isfinite(blended).all():
                    result[f] = FrameMapping(blended / blended[2, 2], error, True, sid)
        return result
