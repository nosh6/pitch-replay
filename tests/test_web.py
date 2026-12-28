import json
import subprocess

import imageio_ffmpeg
import numpy as np
import pandas as pd
import pytest

from pitch_replay.cli import main
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import TeamMeta, load_clip, save_clip
from pitch_replay.web import _encode, overlay_colours, player_data, write_player

# Pitch metres to pixels for a camera above the near touchline.
CAMERA = np.array([[12.0, 1, 640], [0, 3, 200], [0, -0.01, 1]])


@pytest.fixture
def folder(tmp_path):
    out = tmp_path / "clip"
    save_clip(synthetic_clip(0.4, sport="rugby"), out)
    corners = ["x1", "y1", "x2", "y2"]
    boxes = pd.DataFrame(
        [[0, 1, 10.4, 20, 30, 60]], columns=["frame", "track_id", *corners]
    )
    boxes.to_parquet(out / "boxes.parquet", index=False)
    pd.DataFrame(
        [
            [0, 10.4, 20, 30, 60, 0.9, "person"],
            [0, 200, 20, 210, 30, 0.41, "ball"],
            [1, 5, 5, 9, 15, 0.35, "person"],
        ],
        columns=["frame", *corners, "confidence", "cls"],
    ).to_parquet(out / "detections.parquet", index=False)
    pd.DataFrame(
        {
            "frame": [0],
            "image_to_pitch": [(-np.linalg.inv(CAMERA)).ravel()],
            "error_m": [0.4],
        }
    ).to_parquet(out / "mapping.parquet", index=False)
    return out


def test_shirt_numbers_reach_the_page_for_players_only(folder):
    assert player_data(load_clip(folder), 1280, 720, "", "en")["shirts"] == {}
    clip = load_clip(folder)
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    player = int(roles.index[roles.eq("home")][0])
    official = int(roles.index[roles.eq("referee")][0])
    boxes = pd.DataFrame(
        [[0, player, 1, 1, 2, 2, 9], [0, official, 3, 1, 4, 2, 4]],
        columns=["frame", "track_id", "x1", "y1", "x2", "y2", "shirt"],
    )
    boxes.to_parquet(folder / "boxes.parquet", index=False)
    data = player_data(load_clip(folder), 1280, 720, "", "en")
    assert data["shirts"] == {player: 9}


def _footage(path, frames=30, fps=25):
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "lavfi"]
        + ["-i", f"testsrc=size=320x180:rate={fps}", "-frames:v", str(frames)]
        + ["-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def _written(folder):
    text = (folder / "clip.js").read_text(encoding="utf-8")
    assert text.startswith("window.CLIP=") and text.endswith(";\n")
    return json.loads(text[len("window.CLIP=") : -2])


def test_only_unmatched_detections_are_reported_as_rejected(folder):
    frames = player_data(load_clip(folder), 1280, 720, "t", "en")["frames"]
    assert frames[0]["b"] == [[1, 10, 20, 30, 60]]
    assert frames[0]["r"] == [[200, 20, 210, 30, 41, 1]]
    assert frames[1]["r"] == [[5, 5, 9, 15, 35, 0]]
    assert frames[2]["r"] == []


def test_camera_projects_pitch_points_with_positive_depth(folder):
    data = player_data(load_clip(folder), 1280, 720, "t", "en")
    P = np.reshape(data["frames"][0]["c"], (3, 3))
    for point in ([0, 0, 1], [-10, 20, 1], [15, -30, 1]):
        x, y, w = P @ point
        expected = CAMERA @ point
        assert w > 0
        np.testing.assert_allclose(
            [x / w, y / w], expected[:2] / expected[2], rtol=1e-4
        )
    assert data["frames"][1]["c"] is None
    assert data["error_m"] == 0.4


def test_speeds_are_in_km_per_hour_and_missing_at_track_ends(tmp_path):
    clip = synthetic_clip(3, sport="rugby")
    track = clip.frames.loc[clip.frames.role.eq("home"), "track_id"].iloc[0]
    moving = clip.frames.track_id.eq(track)
    t = clip.frames.t.astype("float32")
    clip.frames["x"] = clip.frames.x.where(~moving, t * 5)
    clip.frames["y"] = clip.frames.y.where(~moving, 0)
    frames = player_data(clip, 640, 360, "t", "en")["frames"]
    speeds = [next(p for p in f["p"] if p[0] == track)[5] for f in frames]
    assert speeds[0] is None and speeds[-1] is None
    assert speeds[len(speeds) // 2] == pytest.approx(18.0, abs=0.1)


def test_folder_without_optional_tables_still_makes_data(tmp_path):
    save_clip(synthetic_clip(0.2), tmp_path)
    data = player_data(load_clip(tmp_path), 640, 360, "t", "en")
    assert not data["has_detections"] and data["error_m"] is None
    assert data["frames"][0]["p"] and not data["frames"][0]["b"]
    json.dumps(data, allow_nan=False)


def test_neutral_kits_get_visible_marker_colours():
    clip = synthetic_clip(0.2)
    clip.meta.home = TeamMeta("Dark", "#584F4F")
    clip.meta.away = TeamMeta("White", "#B9AEAC")
    assert overlay_colours(clip)["home"] == "#4CC9FF"
    clip.meta.home = TeamMeta("Red", "#E63946")
    assert overlay_colours(clip)["home"] != "#4CC9FF"


def test_web_command_writes_a_page_that_matches_the_clip(folder, tmp_path, capsys):
    clip = load_clip(folder)
    video = _footage(tmp_path / "match.mp4", clip.meta.n_frames + 10, clip.meta.fps)
    out = tmp_path / "player"
    title = "</script><b>Final"
    args = ["web", str(folder), "-o", str(out), "--video", str(video)]
    assert main([*args, "--title", title, "--lang", "fr"]) == 0
    assert "index.html" in capsys.readouterr().out
    assert {p.name for p in out.iterdir()} == {"index.html", "clip.js", "video.mp4"}
    assert "</script>" not in (out / "clip.js").read_text(encoding="utf-8")
    data = _written(out)
    assert data["title"] == title and data["lang"] == "fr"
    assert (data["width"], data["height"]) == (320, 180)
    assert imageio_ffmpeg.count_frames_and_secs(str(out / "video.mp4"))[0] == len(
        data["frames"]
    )


def test_several_folders_make_one_page_in_match_order(folder, tmp_path):
    clip = load_clip(folder)
    fps = clip.meta.fps
    video = _footage(tmp_path / "match.mp4", int(2 * fps) + clip.meta.n_frames + 5, fps)
    clip.meta.video_start_s = 2.0
    save_clip(clip, tmp_path / "later")
    out = tmp_path / "player"
    later, first = str(tmp_path / "later"), str(folder)
    assert main(["web", later, first, "-o", str(out), "--video", str(video)]) == 0
    text = (out / "match.js").read_text(encoding="utf-8")
    match = json.loads(text[len("window.MATCH=") : -2])
    assert match["title"] == "match"
    assert [s["title"] for s in match["sequences"]] == ["0:00 – 0:00", "0:02 – 0:02"]
    for sequence in match["sequences"]:
        assert _written(out / sequence["folder"])["title"] == sequence["title"]
        assert (out / sequence["folder"] / "video.mp4").exists()


def test_encoded_video_starts_at_the_tracking_window(folder, tmp_path):
    clip = load_clip(folder)
    fps = clip.meta.fps
    clip.meta.video_start_s = 10 / fps
    video = _footage(tmp_path / "match.mp4", clip.meta.n_frames + 20, fps)
    write_player(clip, tmp_path / "player", video)

    def frames(path):
        reader = imageio_ffmpeg.read_frames(str(path))
        next(reader)
        return [np.frombuffer(f, np.uint8).astype(int) for f in reader]

    source, first = frames(video), frames(tmp_path / "player/video.mp4")[0]
    gaps = [np.abs(first - f).mean() for f in source]
    assert int(np.argmin(gaps)) == 10


def test_missing_video_is_reported(folder, tmp_path, capsys):
    out = tmp_path / "player"
    assert main(["web", str(folder), "-o", str(out)]) == 2
    assert "--video" in capsys.readouterr().err
    assert not out.exists()


def test_video_keeps_the_frames_the_extraction_kept(folder, tmp_path):
    """One source frame in four, starting between two multiples of four."""
    source = _numbered(tmp_path / "source.mp4", 80)
    clip = load_clip(folder)
    clip.meta.fps, clip.meta.n_frames, clip.meta.video_start_s = 6.0, 10, 9 / 24
    _encode(clip, source, tmp_path / "kept.mp4")
    assert _brightness(tmp_path / "kept.mp4") == pytest.approx(
        _brightness(source)[9:49:4], abs=2
    )


def _numbered(path, frames, fps=24):
    """Each frame is brighter than the one before."""
    writer = imageio_ffmpeg.write_frames(
        str(path), (64, 64), fps=fps, codec="libx264", output_params=["-crf", "4"]
    )
    writer.send(None)
    for k in range(frames):
        writer.send(np.full((64, 64, 3), 20 + 2 * k, np.uint8).tobytes())
    writer.close()
    return path


def _brightness(path):
    reader = imageio_ffmpeg.read_frames(str(path))
    next(reader)
    return [float(np.frombuffer(f, np.uint8).mean()) for f in reader]
