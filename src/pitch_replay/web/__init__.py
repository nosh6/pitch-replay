"""Standalone browser player: the source footage with the detections drawn over it."""

import colorsys
import json
import subprocess
import tempfile
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd

from ..colours import _rgb, display_colours
from ..sports import markings
from ..stats import smoothed_speed
from ..tracking import Clip

LANGUAGES = ("en", "fr")
REFEREE_COLOUR = "#FF6B8B"
# Black, grey and white kits give markers that vanish on footage.
NEUTRAL_KITS = {"home": "#4CC9FF", "away": "#FFB01F"}
NEUTRAL_SATURATION = 0.2
# Longer than the 0.6 s used for statistics: boxes that merge in a scrum make a
# foot point jump, which reads as a false burst over a shorter window.
SPEED_WINDOW_S = 1.0


def overlay_colours(clip: Clip) -> dict[str, str]:
    kits = {"home": clip.meta.home.colour, "away": clip.meta.away.colour}
    saturation = [colorsys.rgb_to_hsv(*_rgb(c))[1] for c in kits.values()]
    if max(saturation) < NEUTRAL_SATURATION:
        kits = NEUTRAL_KITS
    return display_colours(kits) | {"referee": REFEREE_COLOUR}


def _optional(clip, name, columns):
    path = None if clip._folder is None else clip._folder / name
    if path is None or not path.exists():
        return pd.DataFrame(columns=columns)
    return pd.read_parquet(path)


def _camera(image_to_pitch, width, height):
    """Pitch metres to image pixels, with positive depth in front of the camera."""
    H = np.asarray(image_to_pitch, dtype=float).reshape(3, 3)
    P = np.linalg.inv(H)
    ground = H @ [width / 2, height, 1.0]
    if P[2] @ (ground / ground[2]) < 0:
        P = -P
    return [float(f"{v:.7g}") for v in (P / np.abs(P).max()).ravel()]


def _rejected(detections, boxes):
    """Detector output that matches no box kept by the extraction."""
    kept = {int(f): g for f, g in boxes.groupby("frame")}
    corners = ["x1", "y1", "x2", "y2"]
    result = {}
    for frame, group in detections.groupby("frame"):
        raw = group[corners].to_numpy(float)
        unused = np.ones(len(raw), dtype=bool)
        if int(frame) in kept:
            used = kept[int(frame)][corners].to_numpy(float)
            gap = np.abs(raw[:, None] - used[None]).max(axis=2)
            unused = gap.min(axis=1) > 0.5
        result[int(frame)] = [
            [*map(round, box), round(r.confidence * 100), int(r.cls == "ball")]
            for box, r in zip(raw[unused], group.loc[unused].itertuples())
        ]
    return result


def player_data(clip: Clip, width: int, height: int, title: str, lang: str) -> dict:
    """Everything the page draws; boxes are in source pixels, positions in metres."""
    boxes = _optional(
        clip, "boxes.parquet", ["frame", "track_id", "x1", "y1", "x2", "y2"]
    )
    detections = _optional(
        clip,
        "detections.parquet",
        ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"],
    )
    mapping = _optional(clip, "mapping.parquet", ["frame", "image_to_pitch", "error_m"])
    n = clip.meta.n_frames
    frames = [
        {"b": [], "p": [], "r": [], "c": None, "k": 0, "v": None} for _ in range(n)
    ]
    for r in boxes.itertuples():
        frames[r.frame]["b"].append(
            [int(r.track_id), *map(round, (r.x1, r.y1, r.x2, r.y2))]
        )
    speeds = {
        (r.frame, r.track_id): round(r.speed_mps * 3.6, 1)
        for r in smoothed_speed(clip, SPEED_WINDOW_S).itertuples()
        if np.isfinite(r.speed_mps)
    }
    for r in clip.frames.itertuples():
        frames[r.frame]["p"].append(
            [
                int(r.track_id),
                round(r.x, 2),
                round(r.y, 2),
                int(r.observed),
                round(r.confidence * 100) if np.isfinite(r.confidence) else None,
                speeds.get((r.frame, r.track_id)),
            ]
        )
    for frame, rows in _rejected(detections, boxes).items():
        frames[frame]["r"] = rows
    for r in mapping.itertuples():
        frames[r.frame]["c"] = _camera(r.image_to_pitch, width, height)
        frames[r.frame]["k"] = round(float(getattr(r, "k1", 0.0)), 5)
    if clip.view is not None:
        for r in clip.view.itertuples():
            frames[r.frame]["v"] = [round(float(v), 1) for v in r.polygon]
    errors = mapping.error_m[np.isfinite(mapping.error_m.astype(float))]
    lines = markings(clip.meta.pitch)
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    shirts = {}
    if "shirt" in boxes:
        known = boxes[boxes["shirt"] > 0].drop_duplicates("track_id")
        shirts = {
            int(i): int(n)
            for i, n in zip(known.track_id, known["shirt"])
            if roles.get(i) in ("home", "away")
        }
    return {
        "title": title,
        "lang": lang,
        "fps": clip.meta.fps,
        "width": width,
        "height": height,
        "pitch": [clip.meta.playing_length, clip.meta.pitch_width],
        "names": {"home": clip.meta.home.name, "away": clip.meta.away.name},
        "colours": overlay_colours(clip),
        "roles": {int(k): v for k, v in roles.items()},
        "shirts": shirts,
        "lines": {
            "solid": [np.round(p, 2).tolist() for p in lines.solid],
            "dashed": [np.round(p, 2).tolist() for p in lines.dashed],
        },
        "error_m": round(float(errors.mean()), 2) if len(errors) else None,
        "has_detections": not detections.empty,
        "frames": frames,
    }


def _source_meta(video):
    reader = imageio_ffmpeg.read_frames(str(video))
    try:
        return next(reader)
    finally:
        reader.close()


def _encode(clip, video, target):
    """Browser-safe H.264 with a keyframe twice a second, so stepping is instant."""
    fps, n = clip.meta.fps, clip.meta.n_frames
    # The extraction may have kept one source frame in several.
    every = max(1, round(_source_meta(video)["fps"] / fps))
    first = round(clip.meta.video_start_s * fps * every)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
    # Half a frame early: a rounded seek must not skip the first frame.
    command += [
        "-y",
        "-ss",
        str(max(0.0, (first - 0.5) / (fps * every))),
        "-i",
        str(video),
    ]
    command += ["-frames:v", str(n), "-an", "-vf"]
    command += [f"select=not(mod(n\\,{every})),setpts=N/({fps}*TB)"]
    command += ["-r", str(fps), "-c:v", "libx264", "-crf", "23", "-preset", "medium"]
    command += ["-g", str(max(1, round(fps / 2))), "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", "-f", "mp4", str(target)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(f"video encoding failed: {done.stderr.strip()}")


def _script(name, data):
    # "<" is escaped so that no name can close the script element.
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return f"window.{name}={text.replace('<', chr(92) + 'u003c')};\n"


def write_player(
    clip: Clip,
    out_dir: Path,
    video: Path | None = None,
    title: str | None = None,
    lang: str = "en",
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Write index.html, clip.js and video.mp4; index.html opens without a server."""
    if lang not in LANGUAGES:
        raise ValueError(f"language must be one of {', '.join(LANGUAGES)}")
    source = video if video is not None else clip.meta.source_video
    if source is None or not Path(source).is_file():
        raise ValueError("the web player needs the source video; use --video PATH")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = _source_meta(source)["source_size"]
    data = player_data(clip, width, height, title or Path(source).stem, lang)
    text = _script("CLIP", data)
    page = files(__package__).joinpath("player.html").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix=".web-", dir=out_dir) as temp:
        staging = Path(temp)
        if progress:
            progress("encoding video")
        _encode(clip, source, staging / "video.mp4")
        (staging / "clip.js").write_text(text, encoding="utf-8")
        (staging / "index.html").write_text(page, encoding="utf-8")
        for name in ("video.mp4", "clip.js", "index.html"):
            (staging / name).replace(out_dir / name)
    return out_dir / "index.html"


def _clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def write_match(
    clips: list[Clip],
    out_dir: Path,
    video: Path | None = None,
    title: str | None = None,
    lang: str = "en",
    progress: Callable[[str], None] | None = None,
) -> Path:
    """One page to choose between sequences, each a complete player in a folder.

    Sequences are ordered and named by where they start in the source video.
    """
    if not clips:
        raise ValueError("no sequence to write")
    clips = sorted(clips, key=lambda c: c.meta.video_start_s)
    out_dir = Path(out_dir)
    sequences = []
    for number, clip in enumerate(clips, 1):
        start = clip.meta.video_start_s
        name = f"{_clock(start)} – {_clock(start + clip.duration)}"
        if progress:
            progress(f"sequence {number}/{len(clips)}: {name}")
        folder = f"{number:03d}"
        write_player(clip, out_dir / folder, video, name, lang)
        sequences.append({"folder": folder, "title": name})
    source = video or clips[0].meta.source_video
    match = {"title": title or Path(source).stem, "lang": lang, "sequences": sequences}
    page = files(__package__).joinpath("match.html").read_text(encoding="utf-8")
    (out_dir / "match.js").write_text(_script("MATCH", match), encoding="utf-8")
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return out_dir / "index.html"


def write_report(
    stats: dict,
    page: Path,
    title: str | None = None,
    intro: str | None = None,
    lang: str = "en",
) -> Path:
    """One self-contained page for the figures of `match stats`."""
    data = {"stats": stats, "title": title, "intro": intro, "lang": lang}
    template = files(__package__).joinpath("report.html").read_text(encoding="utf-8")
    page = Path(page)
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(
        template.replace("/*DATA*/", _script("REPORT", data)), encoding="utf-8"
    )
    return page
