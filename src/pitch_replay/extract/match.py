"""Whole match filmed by one fixed broadcast camera.

Two steps. `scan` looks at every sampled frame once: where the camera points,
then who is on the pitch. It is slow, saves its work every minute of video, and
can be shared between computers by time slice. `assemble` turns those records
into one clip per continuous shot, with the same team names all along.
"""

from collections.abc import Callable
from dataclasses import dataclass
import json
from multiprocessing import get_context
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from ..sports import Pitch
from ..tracking import Segment
from .calibration import FrameMapping
from .camera import (
    Camera,
    CameraTracker,
    Pose,
    Scenery,
    centred,
    image_to_pitch,
    project_pitch,
    straighten,
)
from .detect import DET_COLUMNS, OpenVinoDetector
from .kits import ROLES, KitReader, crops_of, sure_roles, train
from .pipeline import ExtractConfig, run_extract
from .video import VideoReader

CHUNK_S = 60
POSE_COLUMNS = [
    "source",
    *(f"r{i}" for i in range(9)),
    "focal",
    "median_px",
    "lines",
    "matches",
]


@dataclass(frozen=True)
class ScanConfig:
    """What `scan` needs, by path so that each process loads its own copy."""

    camera: Path
    scenery: Path
    people_weights: Path | None = None  # None follows the camera only
    people_map: dict | None = None
    ball_weights: Path | None = None
    ball_map: dict | None = None
    every: int = 4
    ignore: tuple = ()  # overlays, as fractions of the image (x1, y1, x2, y2)


def load_camera(path: Path) -> Camera:
    return Camera.from_json(json.loads(Path(path).read_text()))


class _Worker:
    def __init__(self, video, out_dir, config, threads):
        cv2.setNumThreads(threads)
        camera = load_camera(config.camera)
        self.video, self.out_dir, self.config = video, Path(out_dir), config
        self.scenery = Scenery(camera).load(config.scenery)
        self.detector = None
        if config.people_weights is not None:
            self.detector = OpenVinoDetector(
                config.people_weights,
                config.ball_weights,
                config.people_map,
                config.ball_map,
                threads=threads,
            )

    def minute(self, number, first, stop):
        every = self.config.every
        tracker = CameraTracker(self.scenery.camera, self.scenery, self.config.ignore)
        poses, found = [], []
        with VideoReader(self.video) as whole:
            fps = whole.info.fps
        with VideoReader(self.video, first / fps, stop / fps, every) as reader:
            for frame, image in reader:
                solved = tracker.step(image)
                if solved is None:
                    continue
                pose, report = solved
                source = first + frame * every
                quality = report["median_px"], report["lines"], report["matches"]
                poses.append((source, *pose.rotation.ravel(), pose.focal, *quality))
                if self.detector is not None:
                    found.append(self.detector.detect([(source, image)]))
        table = pd.DataFrame(poses, columns=POSE_COLUMNS)
        empty = pd.DataFrame(columns=DET_COLUMNS)
        people = pd.concat(found, ignore_index=True) if found else empty
        table.to_parquet(self.out_dir / f"{number:03d}-camera.parquet", index=False)
        # Written last: its presence marks the minute as complete.
        partial = self.out_dir / f"{number:03d}.partial"
        people.to_parquet(partial, index=False)
        partial.replace(self.out_dir / f"{number:03d}-people.parquet")
        return number, len(table)


def _start(*settings):
    global _worker
    _worker = _Worker(*settings)


def _work(job):
    return _worker.minute(*job)


def scan(
    video: Path,
    out_dir: Path,
    config: ScanConfig,
    start_s: float = 0.0,
    end_s: float | None = None,
    jobs: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> None:
    """Record camera poses and detections, one pair of files per minute.

    Minutes already recorded are skipped, so an interrupted run resumes.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with VideoReader(video) as reader:
        fps, count = reader.info.fps, reader.info.n_frames
    length = max(1, round(CHUNK_S * fps / config.every)) * config.every
    last = count if end_s is None else min(count, round(end_s * fps))
    minutes = [
        (number, number * length, min(count, (number + 1) * length))
        for number in range(int(start_s * fps) // length, -(-last // length))
        if not (out_dir / f"{number:03d}-people.parquet").exists()
    ]
    jobs = max(1, min(jobs or os.cpu_count() or 1, len(minutes)))
    threads = max(1, (os.cpu_count() or 1) // jobs)
    settings = str(video), str(out_dir), config, threads
    # One thread each: several processes use a processor better than one model.
    with get_context("spawn").Pool(jobs, _start, settings) as pool:
        for done, (number, seen) in enumerate(pool.imap_unordered(_work, minutes), 1):
            if progress:
                message = f"{done}/{len(minutes)}: minute {number}, {seen} frames"
                progress(message + " from the main camera")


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


PERSON_M = 1.8


def complete_boxes(dets, camera, poses, width, height):
    """Extend people cut by the bottom of the image down to their hidden feet.

    Where they stand then comes from the top of the head, taken to be 1.8 m up.
    """
    dets = dets.astype({"y2": float})
    cut = dets.cls.ne("ball") & (dets.y2 > height - 4)
    for i, row in dets.loc[cut].iterrows():
        if row.frame not in poses:
            continue
        pose = poses[row.frame][0]
        head = centred(np.array([[(row.x1 + row.x2) / 2, row.y1]]), width, height)
        ideal = straighten(head, camera, pose.focal)[0]
        ray = np.r_[ideal / pose.focal, 1] @ pose.rotation
        drop = -PERSON_M - camera.centre[2]
        if ray[2] <= 1e-3:
            continue
        spot = np.array(camera.centre)[:2] + ray[:2] * drop / ray[2]
        foot = project_pitch(camera, pose, spot[None], width, height)[0]
        if np.isfinite(foot[1]):
            dets.loc[i, "y2"] = max(row.y2, foot[1])
    return dets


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


def _build(job):
    """Extract one shot in its own process."""
    import torch

    threads, video, folder, camera, known, local, config = job
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    with VideoReader(video) as reader:
        size = reader.info.width, reader.info.height
    local = complete_boxes(local, camera, known, *size)
    config.detector = Recorded(local, config.detector)
    clip = run_extract(video, folder, config)
    frames = clip.meta.n_frames
    return folder, {
        "folder": folder.name,
        "start_s": round(clip.meta.video_start_s, 2),
        "duration_s": round(frames / clip.meta.fps, 2),
        "people_per_frame": round(clip.frames.role.ne("ball").sum() / frames, 1),
        "ball_share": round(float(clip.frames.role.eq("ball").sum() / frames), 3),
    }


def assemble(
    video: Path,
    scans,
    out_dir: Path,
    setup: "MatchSetup",
    only: tuple[float, float] | None = None,
    jobs: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Path]:
    """One extraction folder per shot, named after its start in the video.

    `only` is a time window in seconds, to share the work or try a passage.
    """
    poses, dets = read_scan(scans)
    camera, every = load_camera(setup.scan.camera), setup.scan.every
    with VideoReader(video) as reader:
        fps = reader.info.fps
    poses = poses.loc[poses.source >= setup.from_s * fps].reset_index(drop=True)
    shots = split_shots(find_shots(poses, every, fps), fps, every, setup.max_clip_s)
    if only is not None:
        shots = [s for s in shots if only[0] <= s[0] / fps < only[1]]
    if not shots:
        raise ValueError("No shot by the main camera in this window")
    jobs = max(1, min(jobs or os.cpu_count() or 1, len(shots)))
    threads = max(1, (os.cpu_count() or 1) // jobs)

    def work():
        for first, last in shots:
            start = first / fps
            side = setup.home_attacks
            if side and setup.half_time_s is not None and start >= setup.half_time_s:
                side = {"left": "right", "right": "left"}[side]
            chosen = poses.loc[poses.source.between(first, last)]
            turns = chosen[[f"r{i}" for i in range(9)]].to_numpy().reshape(-1, 3, 3)
            known = {
                (int(source) - first) // every: (Pose(turn, float(focal)), error)
                for source, turn, focal, error in zip(
                    chosen.source, turns, chosen.focal, chosen.median_px
                )
            }
            local = dets.loc[dets.frame.between(first, last)].copy()
            local["frame"] = (local.frame - first) // every
            config = ExtractConfig(
                start_s=start,
                end_s=(last + 1) / fps,
                detector=setup.stock_ball,  # completed by _build
                mapper=PoseMapper(camera, known),
                home_attacks=side,
                every=every,
                shots=[Segment(0, (last - first) // every, True, None)],
                kits=setup.kits,
                names=setup.names,
                kit_reader=setup.kit_weights and KitReader(setup.kit_weights),
            )
            name = f"{int(start) // 60:02d}m{int(start) % 60:02d}"
            folder = Path(out_dir) / name
            yield threads, str(video), folder, camera, known, local, config

    folders = []
    with get_context("spawn").Pool(jobs) as pool:
        for folder, summary in pool.imap_unordered(_build, work()):
            folders.append(folder)
            if progress:
                progress(f"{len(folders)}/{len(shots)}: {json.dumps(summary)}")
    return sorted(folders)


def learn_kits(video, scans, setup, path, frames=300, progress=None) -> None:
    """Train the kit network on frames spread over the scanned match."""
    poses, dets = read_scan(scans)
    clear = dets.cls.ne("ball") & dets.confidence.ge(0.5)
    dets = dets.loc[clear & dets.frame.isin(poses.source)]
    chosen = np.unique(dets.frame)
    chosen = chosen[np.linspace(0, len(chosen) - 1, min(frames, len(chosen))).astype(int)]
    crops, roles = [], []
    with VideoReader(video) as reader:
        for frame in chosen:
            image = reader.read(int(frame))
            boxes = dets.loc[dets.frame.eq(frame), ["x1", "y1", "x2", "y2"]].to_numpy(float)
            role = sure_roles(image, boxes, setup.kits)
            crops.append(crops_of(image, boxes[role >= 0]))
            roles.append(role[role >= 0])
    crops, roles = np.concatenate(crops), np.concatenate(roles)
    if progress:
        counts = dict(zip(ROLES, np.bincount(roles, minlength=len(ROLES)).tolist()))
        progress(f"Learning from {counts}")
    train(crops, roles, path)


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


@dataclass(frozen=True)
class MatchSetup:
    """One JSON file that describes a match; paths are relative to it."""

    scan: ScanConfig
    kits: dict
    names: tuple[str, str]
    kit_weights: Path | None = None
    half_time_s: float | None = None
    home_attacks: str | None = None
    stock_ball: bool = False
    max_clip_s: float | None = 40.0
    from_s: float = 0.0  # what comes before is unusable
    events: Path | None = None
    phases: Path | None = None
    visits: Path | None = None

    @classmethod
    def load(cls, path: Path):
        path = Path(path)
        data = json.loads(path.read_text())

        def file(name):
            return None if data.get(name) is None else path.parent / data[name]

        def classes(name):
            return {int(k): v for k, v in data[name].items()} if name in data else None

        try:
            scan = ScanConfig(
                camera=path.parent / data["camera"],
                scenery=path.parent / data["scenery"],
                people_weights=file("people_weights"),
                people_map=classes("people_map"),
                ball_weights=file("ball_weights"),
                ball_map=classes("ball_map"),
                every=int(data.get("every", 4)),
                ignore=tuple(map(tuple, data.get("ignore", ()))),
            )
            return cls(
                scan,
                data["kits"],
                tuple(data.get("names", ("Home", "Away"))),
                file("kit_weights"),
                data.get("half_time_s"),
                data.get("home_attacks"),
                bool(data.get("stock_ball", False)),
                data.get("max_clip_s", 40.0),
                float(data.get("from_s", 0.0)),
                file("events"),
                file("phases"),
                file("visits"),
            )
        except KeyError as exc:
            raise ValueError(f"{path} lacks {exc.args[0]}") from exc
