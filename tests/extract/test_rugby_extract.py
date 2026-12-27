import json

import numpy as np
import pandas as pd
import pytest
from pitch_replay.cli import main
from pitch_replay.extract.ball import select_ball
from pitch_replay.extract.calibrate_ui import CalibrationSession, run_calibrate
from pitch_replay.extract.calibration import (
    Calibration,
    FrameMapping,
    Keyframe,
    KeyframeFlowMapper,
    load_calibration,
    save_calibration,
)
from pitch_replay.extract.detect import FakeDetector
from pitch_replay.extract.homography import unproject
from pitch_replay.extract.pipeline import ExtractConfig, run_extract
from pitch_replay.extract.pitch_model import RUGBY_LANDMARKS, rugby_landmarks
from pitch_replay.extract.teams import assign_roles
from pitch_replay.extract.video import VideoInfo
from pitch_replay.sports import DEFAULT_PITCHES
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip
from synthetic_broadcast import make_broadcast

RUGBY = DEFAULT_PITCHES["rugby"]
NAMES = [
    "left_dead_ball_far",
    "left_goal_line_near",
    "left_22m_15m_far",
    "halfway_far",
    "halfway_near",
    "right_10m_5m_near",
    "right_post_far",
    "right_dead_ball_near",
]


def calibration(hs, frames):
    keys = [
        Keyframe(
            f,
            dict(
                zip(
                    NAMES,
                    map(tuple, unproject(hs[f], [RUGBY_LANDMARKS[n] for n in NAMES])),
                )
            ),
        )
        for f in frames
    ]
    return Calibration("x", 10, 100, 70, keys, "rugby", 10)


def test_landmark_positions():
    p = RUGBY_LANDMARKS
    assert p["left_22m_far"] == (-28, -35) and p["right_22m_15m_near"] == (28, 20)
    assert p["right_dead_ball_near"] == (60, 35) and p["left_10m_5m_far"] == (-10, -30)
    assert p["halfway_5m_far_left"] == (-2.5, -30)
    assert p["right_post_near"] == (50, 2.8)
    assert len(set(p.values())) == len(p)
    assert not any("dead_ball" in n for n in rugby_landmarks(in_goal=0))


def test_rugby_extraction_end_to_end(tmp_path):
    truth = synthetic_clip(6.1, 10, sport="rugby")
    video = tmp_path / "rugby.mp4"
    hs, boxes = make_broadcast(truth, video)
    path = tmp_path / "calibration.json"
    save_calibration(calibration(hs, [0, 30, 60]), path)
    config = ExtractConfig(
        detector=FakeDetector(boxes),
        mapper=KeyframeFlowMapper(load_calibration(path)),
        home_attacks="right",
    )
    clip = run_extract(video, tmp_path / "out", config)
    assert load_clip(tmp_path / "out").meta.pitch == RUGBY
    assert sum(clip.usable(f) for f in range(61)) >= 55
    players = clip.frames.loc[clip.frames.role.isin(["home", "away"])]
    assert players.track_id.nunique() >= 24
    ball = clip.frames.loc[clip.frames.role == "ball"].set_index("frame")
    real = truth.frames.loc[truth.frames.role == "ball"].set_index("frame")
    error = np.hypot(ball.x - real.x, ball.y - real.y).dropna()
    assert len(error) > 50 and error.median() < 2.5
    # The camera footprint reaches past the goal line, into the in-goal.
    assert max(np.max(p[::2]) for p in clip.view.polygon) > 51


def test_third_kit_near_the_goal_line_is_an_official_in_rugby():
    rows, colours = [], []
    for i in range(1, 14):
        x, lab = (-10, (50, 60, 30)) if i < 7 else (10, (40, 10, -60))
        if i == 13:
            x, lab = 46, (90, 0, 80)
        rows.append((0, 0.0, i, float(x), float(i - 7), "person"))
        colours.append((i, *lab))
    positions = pd.DataFrame(rows, columns=["frame", "t", "track_id", "x", "y", "cls"])
    colours = pd.DataFrame(colours, columns=["track_id", "L", "a", "b"])
    roles = {}
    for sport in ("rugby", "football"):
        result, _ = assign_roles(colours, positions, 120, 70, sport)
        roles[sport] = result.set_index("track_id").role[13]
    assert roles == {"rugby": "referee", "football": "away"}


def test_red_official_is_told_apart_from_a_dark_team():
    # Lab medians in the range measured on a real scrum: lightness varies a lot
    # within each pack, and the officials are as dark as the dark team.
    dark = [(23, 1, -3), (27, 2, 1), (28, 0, 0), (34, 4, 0), (40, 4, 3), (47, 5, 0)]
    white = [(57, 6, 6), (61, 5, 0), (66, 4, 2), (70, 0, 2), (74, 2, 3), (86, 5, 2)]
    red = [(36, 37, 27), (44, 26, 18)]
    kits = dark + white + red
    colours = pd.DataFrame(
        [(i, *map(float, lab)) for i, lab in enumerate(kits)],
        columns=["track_id", "L", "a", "b"],
    )
    positions = pd.DataFrame(
        [(0, 0.0, i, -5.0 if i < 6 else 5.0, i - 7.0) for i in range(len(kits))],
        columns=["frame", "t", "track_id", "x", "y"],
    )
    roles, meta = assign_roles(colours, positions, 120, 70, "rugby")
    assert list(roles.role) == ["home"] * 6 + ["away"] * 6 + ["referee"] * 2
    # The reported kit colour ignores the officials.
    red_part, green_part = (int(meta["home_colour"][i : i + 2], 16) for i in (1, 3))
    assert red_part - green_part < 15


def test_resting_ball_on_halfway_mark_is_kept_in_rugby():
    dets = pd.DataFrame(
        [(f, -1.0, -1.0, 1.0, 1.0, 0.8, "ball") for f in range(20)],
        columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"],
    )
    maps = [FrameMapping(np.eye(3), 0.0, True, 0) for _ in range(20)]
    assert select_ball(dets, maps, 10).empty
    dets.attrs["sport"] = "rugby"
    assert len(select_ball(dets, maps, 10)) == 20


def test_stock_detector_needs_one_clear_sighting_of_a_rugby_ball():
    def ball(start, confidences):
        return [
            (start + i, i - 1.0, -1.0, i + 1.0, 1.0, c, "ball")
            for i, c in enumerate(confidences)
        ]

    strap = ball(0, [0.45, 0.62, 0.5])
    loose = ball(12, [0.4, 0.75, 0.35, 0.2])
    dets = pd.DataFrame(
        strap + loose,
        columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"],
    )
    maps = [FrameMapping(np.eye(3), 0.0, True, 0) for _ in range(20)]
    dets.attrs.update(sport="rugby", stock_detector=True)
    assert list(select_ball(dets, maps, 10).frame) == [12, 13, 14]
    # Other weights have their own confidence scale and are left alone.
    dets.attrs["stock_detector"] = False
    assert set(select_ball(dets, maps, 10).frame) >= {0, 1, 2, 12, 13, 14, 15}


def test_calibration_session_and_window_use_rugby_landmarks(tmp_path, monkeypatch):
    info = VideoInfo(tmp_path / "v.mp4", 25, 100, 960, 540)
    session = CalibrationSession(info, pitch=RUGBY)
    session.select_landmark("left_22m_far")
    session.place(5, 5)
    assert session.active_landmark in RUGBY_LANDMARKS
    with pytest.raises(ValueError):
        session.select_landmark("left_penalty_spot")
    assert session.to_calibration().pitch == RUGBY

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video, out = tmp_path / "r.mp4", tmp_path / "c.json"
    make_broadcast(synthetic_clip(0.5, 10, sport="rugby"), video)
    run_calibrate(video, out, max_frames=2, pitch=RUGBY)
    assert load_calibration(out).pitch == RUGBY
    with pytest.raises(ValueError, match="new file"):
        run_calibrate(video, out, max_frames=1, pitch=DEFAULT_PITCHES["football"])
    capture = ["extract", str(video), "-o", str(tmp_path / "x"), "--calibration"]
    assert main([*capture, str(out), "--sport", "football"]) == 2


def test_cli_calibrate_pitch_options(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "pitch_replay.extract.calibrate_ui._run_calibrate",
        lambda *a, **k: seen.append(k["pitch"]),
    )
    video = tmp_path / "r.mp4"
    make_broadcast(synthetic_clip(0.3, 10), video)
    out = tmp_path / "c.json"
    base = ["calibrate", str(video), "-o", str(out)]
    assert main(base) == 0
    assert main([*base, "--pitch-width", "68", "--in-goal", "8"]) == 0
    assert main([*base, "--sport", "football"]) == 0
    assert main([*base, "--sport", "football", "--in-goal", "8"]) == 2
    out.write_text(json.dumps({}))
    assert main(base) == 0
    assert [p and (p.sport, p.width, p.in_goal) for p in seen] == [
        ("rugby", 70, 10),
        ("rugby", 68, 8),
        ("football", 68, 0),
        None,
    ]
