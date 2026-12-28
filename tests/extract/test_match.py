import os
import sys
import types

import numpy as np
import pandas as pd
import pytest

from pitch_replay.extract import import_openvino
from pitch_replay.extract.camera import Pose
from pitch_replay.extract.match import (
    POSE_COLUMNS,
    PoseMapper,
    complete_boxes,
    find_shots,
    read_scan,
    split_shots,
)
from pitch_replay.extract.teams import assign_roles
from pitch_replay.extract.camera import project_pitch
from test_camera import CAMERA, SIZE, pose

FPS, EVERY = 24.0, 4


def poses(frames, pans):
    rows = [
        (f, *pose(p, 8, 3.0).rotation.ravel(), 3.0, 0.4, 7, 300)
        for f, p in zip(frames, pans)
    ]
    return pd.DataFrame(rows, columns=POSE_COLUMNS)


def test_shots_split_at_holes_and_at_jumps_of_the_camera():
    first = np.arange(0, 240, EVERY)
    second = np.arange(300, 540, EVERY)  # after a close-up
    third = np.arange(540, 780, EVERY)  # same camera, another moment
    short = np.arange(900, 930, EVERY)
    frames = np.concatenate((first, second, third, short))
    pans = np.r_[
        np.linspace(0, 5, len(first)), np.full(len(second), 5.0),
        np.full(len(third), 25.0), np.zeros(len(short)),
    ]
    shots = find_shots(poses(frames, pans), EVERY, FPS)
    assert shots == [(0, 236), (300, 536), (540, 776)]


def test_long_shots_are_cut_without_losing_frames():
    parts = split_shots([(8, 8 + 4 * 99)], FPS, EVERY, 10)
    covered = [f for a, b in parts for f in range(a, b + 1, EVERY)]
    assert covered == list(range(8, 8 + 4 * 99 + 1, EVERY))
    assert max(b - a for a, b in parts) < 10 * FPS


def test_scan_reads_each_minute_once(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        poses([0, 4], [0, 0]).to_parquet(tmp_path / folder / "000-camera.parquet")
        pd.DataFrame({"frame": [4, 0]}).to_parquet(
            tmp_path / folder / "000-people.parquet"
        )
    camera, people = read_scan([tmp_path / "a", tmp_path / "b"])
    assert camera.source.tolist() == [0, 4]
    assert people.frame.tolist() == [0, 4]
    with pytest.raises(ValueError, match="No scanned minute"):
        read_scan([tmp_path])


def test_feet_below_the_image_are_deduced_from_the_head():
    view = pose(0, 0.0, 3.0)
    spot = np.array([[0.0, 27.0]])
    foot = project_pitch(CAMERA, view, spot, *SIZE)[0]
    assert foot[1] > SIZE[1]  # out of the picture
    q = (np.array([0.0, 27.0, -1.8]) - CAMERA.centre) @ view.rotation.T
    ideal = view.focal * q[:2] / q[2] * SIZE[0] / 2 + np.array(SIZE) / 2
    head = CAMERA.lens(view.focal, *SIZE).distort(ideal[None])[0]
    dets = pd.DataFrame(
        [(0, head[0] - 15, head[1], head[0] + 15, SIZE[1], 0.9, "person")],
        columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"],
    )
    done = complete_boxes(dets, CAMERA, {0: (view, 0.4)}, *SIZE)
    assert done.y2[0] == pytest.approx(foot[1], abs=3)


def test_a_missing_pose_is_interpolated_only_over_a_short_hole():
    class Info:
        width, height = SIZE
        n_frames = 12

    class Reader:
        info = Info

    known = {0: (pose(0, 8, 3.0), 0.4), 2: (pose(2, 8, 3.0), 0.4), 11: (pose(9, 8, 3.0), 0.4)}
    maps = PoseMapper(CAMERA, known).map_frames(Reader, [])
    assert [m.usable for m in maps] == [True, True, True] + [False] * 8 + [True]
    between = PoseMapper(CAMERA, known)._between(1)[0]
    assert isinstance(between, Pose)
    assert np.allclose(between.rotation, pose(1, 8, 3.0).rotation, atol=1e-6)


def test_known_kits_name_teams_and_officials():
    colours = pd.DataFrame(
        [(1, 30.0, 2.0, -3.0), (2, 80.0, 1.0, 0.0), (3, 45.0, 45.0, 20.0)],
        columns=["track_id", "L", "a", "b"],
    )
    positions = pd.DataFrame(
        {"frame": [0] * 3, "track_id": [1, 2, 3], "x": 0.0, "y": 0.0, "cls": "person"}
    )
    kits = {"home": [33, 3, -2], "away": [75, 3, 0]}
    roles, _ = assign_roles(colours, positions, 106.0, 68.0, "rugby", kits)
    assert roles.set_index("track_id").role.to_dict() == {
        1: "home", 2: "away", 3: "referee",
    }


def test_openvino_sends_no_usage_report(monkeypatch):
    monkeypatch.delenv("OPENVINO_TELEMETRY_OPTOUT", raising=False)
    monkeypatch.setitem(sys.modules, "openvino", types.ModuleType("openvino"))
    import_openvino()
    assert os.environ["OPENVINO_TELEMETRY_OPTOUT"] == "1"
