"""Whole match filmed by one fixed broadcast camera.

Two steps. `scan` looks at every sampled frame once: where the camera points,
then who is on the pitch. It is slow, saves its work every minute of video, and
can be shared between computers by time slice. `assemble` turns those records
into one clip per continuous shot, with the same team names all along.
"""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ..sports import Pitch
from ..tracking import Segment
from .calibration import FrameMapping
from .camera import Camera, CameraTracker, Pose, Scenery, image_to_pitch
from .detect import DET_COLUMNS, Detector
from .pipeline import ExtractConfig, run_extract
from .video import VideoReader

CHUNK_S = 60
POSE_COLUMNS = [
    "time_s",
    *(f"r{i}" for i in range(9)),
    "focal",
    "median_px",
    "lines",
    "matches",
]


def scan(
    video: Path,
    out_dir: Path,
    camera: Camera,
    scenery: Scenery,
    detector: Detector | None,
    start_s: float = 0.0,
    end_s: float | None = None,
    every: int = 4,
    ignore=(),
    progress: Callable[[str], None] | None = None,
) -> None:
    """Record camera poses and detections, one pair of files per minute.

    Minutes already recorded are skipped, so an interrupted run resumes. With no
    detector only the camera is followed.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with VideoReader(video) as reader:
        fps, count = reader.info.fps, reader.info.n_frames
    length = max(1, round(CHUNK_S * fps / every)) * every  # source frames
    last = count if end_s is None else min(count, round(end_s * fps))
    tracker = CameraTracker(camera, scenery, ignore)
    for number in range(int(start_s * fps) // length, -(-last // length)):
        name = f"{number:03d}"
        if (out_dir / f"{name}-people.parquet").exists():
            continue
        first, stop = number * length, min(count, (number + 1) * length)
        poses, found = [], []
        with VideoReader(video, first / fps, stop / fps, every) as reader:
            for frame, image in reader:
                solved = tracker.step(image)
                if solved is None:
                    continue
                pose, report = solved
                source = first + frame * every
                poses.append(
                    (
                        source,
                        source / fps,
                        *pose.rotation.ravel(),
                        pose.focal,
                        report["median_px"],
                        report["lines"],
                        report["matches"],
                    )
                )
                if detector is not None:
                    found.append(detector.detect([(source, image)]))
        table = pd.DataFrame(poses, columns=["source", *POSE_COLUMNS])
        people = (
            pd.concat(found, ignore_index=True)
            if found
            else pd.DataFrame(columns=DET_COLUMNS)
        )
        table.to_parquet(out_dir / f"{name}-camera.parquet", index=False)
        # Written last: its presence marks the minute as complete.
        people.to_parquet(out_dir / f"{name}-people.parquet", index=False)
        if progress:
            progress(f"minute {number}: {len(table)} frames on the main camera")


def read_scan(folders) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Poses and detections of all minutes, numbered by source frame."""
    parts = {}
    for folder in folders:
        for path in Path(folder).glob("*-people.parquet"):
            parts.setdefault(path.name, path)
    if not parts:
        raise ValueError("No scanned minute found")
    people = [parts[name] for name in sorted(parts)]
    camera = [p.with_name(p.name.replace("people", "camera")) for p in people]
    poses, dets = (
        pd.concat([d for d in map(pd.read_parquet, group) if len(d)])
        for group in (camera, people)
    )
    return (
        poses.sort_values("source").reset_index(drop=True),
        dets.sort_values("frame", kind="stable").reset_index(drop=True),
    )


def find_shots(poses, every, fps, gap_s=0.7, min_s=4.0, max_turn=6.0):
    """(first, last) source frames of continuous shots by the main camera.

    A cut away and back leaves a hole in the poses; a cut between two moments of
    the same camera shows as a jump of its direction.
    """
    source = poses.source.to_numpy()
    ahead = poses[["r6", "r7", "r8"]].to_numpy()
    cosine = np.clip((ahead[1:] * ahead[:-1]).sum(axis=1), -1, 1)
    turn = np.degrees(np.arccos(cosine))
    steps = np.diff(source)
    cut = (steps > gap_s * fps) | (turn > max_turn * steps / every)
    edges = np.r_[0, np.flatnonzero(cut) + 1, len(source)]
    return [
        (int(source[a]), int(source[b - 1]))
        for a, b in zip(edges, edges[1:])
        if source[b - 1] - source[a] >= min_s * fps
    ]


@dataclass
class PoseMapper:
    """Pitch mapping from recorded camera poses."""

    camera: Camera
    poses: dict  # window frame -> (Pose, median pixel error)
    # Two poses this close in time frame a missing one.
    bridge: int = 4

    @property
    def pitch(self) -> Pitch:
        return self.camera.pitch

    def map_frames(self, reader, segments):
        width, height = reader.info.width, reader.info.height
        result = []
        for frame in range(reader.info.n_frames):
            known = self.poses.get(frame) or self._between(frame)
            H = None
            if known is not None:
                H = image_to_pitch(self.camera, known[0], width, height)
            if H is None:
                result.append(FrameMapping(None, float("inf"), False))
                continue
            pose, error = known
            lens = self.camera.lens(pose.focal, width, height)
            mapping = FrameMapping(H, 0.0, True, lens=lens)
            mapping.error_m = _metres(mapping, error, width, height)
            result.append(mapping)
        return result

    def _between(self, frame):
        before = next((frame - i for i in range(1, self.bridge) if frame - i in self.poses), None)
        after = next((frame + i for i in range(1, self.bridge) if frame + i in self.poses), None)
        if before is None or after is None:
            return None
        (a, error_a), (b, error_b) = self.poses[before], self.poses[after]
        share = (frame - before) / (after - before)
        turn = Rotation.from_matrix(b.rotation @ a.rotation.T).as_rotvec()
        rotation = Rotation.from_rotvec(share * turn).as_matrix() @ a.rotation
        focal = a.focal ** (1 - share) * b.focal**share
        return Pose(rotation, focal), max(error_a, error_b)


def _metres(mapping, pixels, width, height):
    """Ground length of an error seen on the 960-pixel image, mid-picture."""
    shift = pixels * width / CameraTracker.WIDTH
    centre = np.array([[width / 2, height * 0.6]])
    moved = np.vstack((centre, centre + [shift, 0], centre + [0, shift]))
    ground = mapping.to_pitch(moved)
    return float(np.linalg.norm(ground[1:] - ground[0], axis=1).max())


class Recorded:
    """Detections made earlier, served by window frame."""

    def __init__(self, dets, stock_ball=False):
        self.dets, self.stock_ball = dets, stock_ball

    def detect(self, frames):
        wanted = {f for f, _ in frames}
        kept = self.dets.loc[self.dets.frame.isin(wanted)]
        return kept.reset_index(drop=True)


def assemble(
    video: Path,
    scans,
    out_dir: Path,
    camera: Camera,
    kits: dict,
    every: int = 4,
    half_time_s: float | None = None,
    home_attacks: str | None = None,
    stock_ball: bool = False,
    max_shot_s: float | None = None,
    only=None,
    progress: Callable[[str], None] | None = None,
) -> list[Path]:
    """One extraction folder per shot, named after its start in the video.

    `home_attacks` is the direction before `half_time_s`; it flips afterwards.
    `only` is a time window in seconds, to share the work or try a passage.
    """
    poses, dets = read_scan(scans)
    with VideoReader(video) as reader:
        fps = reader.info.fps
    index, folders = [], []
    for first, last in split_shots(find_shots(poses, every, fps), fps, every, max_shot_s):
        start, end = first / fps, (last + 1) / fps
        if only is not None and not only[0] <= start < only[1]:
            continue
        folder = Path(out_dir) / f"{int(start) // 60:02d}m{int(start) % 60:02d}"
        side = home_attacks
        if side and half_time_s is not None and start >= half_time_s:
            side = {"left": "right", "right": "left"}[side]
        frames = (last - first) // every + 1
        chosen = poses.loc[poses.source.between(first, last)]
        known = {
            (int(r.source) - first) // every: (
                Pose(np.array([getattr(r, f"r{i}") for i in range(9)]).reshape(3, 3), r.focal),
                r.median_px,
            )
            for r in chosen.itertuples()
        }
        local = dets.loc[dets.frame.between(first, last)].copy()
        local["frame"] = (local.frame - first) // every
        config = ExtractConfig(
            start_s=first / fps,
            end_s=(last + 1) / fps,
            detector=Recorded(local, stock_ball),
            mapper=PoseMapper(camera, known),
            home_attacks=side,
            every=every,
            shots=[Segment(0, frames - 1, True, None)],
            kits=kits,
        )
        clip = run_extract(video, folder, config)
        people = clip.frames.loc[clip.frames.role.ne("ball")]
        index.append(
            {
                "folder": folder.name,
                "start_s": start,
                "end_s": end,
                "people_per_frame": len(people) / frames,
                "ball_share": clip.frames.role.eq("ball").sum() / frames,
            }
        )
        folders.append(folder)
        if progress:
            progress(json.dumps(index[-1]))
    return folders


def split_shots(shots, fps, every, max_s):
    """Cut long shots into equal parts of at most `max_s` seconds."""
    if max_s is None:
        return shots
    result = []
    for first, last in shots:
        steps = (last - first) // every + 1
        parts = max(1, int(np.ceil(steps * every / fps / max_s)))
        edges = np.linspace(0, steps, parts + 1).round().astype(int).tolist()
        result += [(first + a * every, first + (b - 1) * every) for a, b in zip(edges, edges[1:])]
    return result
