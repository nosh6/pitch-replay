import numpy as np
import pytest
from pitch_replay.extract import calibration as module
from pitch_replay.extract.calibration import (
    Calibration,
    Keyframe,
    KeyframeFlowMapper,
    camera_motion,
)
from pitch_replay.extract.homography import project, unproject
from pitch_replay.extract.lines import refine_on_lines
from pitch_replay.extract.pitch_model import pitch_landmarks
from pitch_replay.extract.video import VideoReader
from pitch_replay.sports import DEFAULT_PITCHES
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Segment
from synthetic_broadcast import make_broadcast

NAMES = {
    "rugby": ["left_22m_far", "left_22m_near", "right_22m_far", "right_22m_near"],
    "football": [
        "left_corner_far",
        "left_corner_near",
        "right_corner_far",
        "right_corner_near",
    ],
}
SPOTS = np.array([(x, y) for x in (-40, -15, 15, 40) for y in (-25, 0, 25)], float)


def shifted(H, dx, dy):
    """The same mapping, wrong by (dx, dy) pixels."""
    return H @ np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.0]])


def error_m(H, truth):
    return np.linalg.norm(project(H, unproject(truth, SPOTS)) - SPOTS, axis=1).max()


@pytest.fixture(scope="module", params=["rugby", "football"])
def broadcast(request, tmp_path_factory):
    video = tmp_path_factory.mktemp("lines") / "clip.mp4"
    hs, boxes = make_broadcast(synthetic_clip(3.1, 10, sport=request.param), video)
    return request.param, video, hs, boxes


def test_wrong_mapping_snaps_back_to_the_painted_lines(broadcast):
    sport, video, hs, boxes = broadcast
    people = boxes.loc[boxes.frame.eq(0), ["x1", "y1", "x2", "y2"]].to_numpy()
    with VideoReader(video) as reader:
        image = reader.read(0)
    start = shifted(hs[0], 5, -4)
    refined = refine_on_lines(image, start, DEFAULT_PITCHES[sport], people)
    assert error_m(start, hs[0]) > 0.5
    assert error_m(refined, hs[0]) < 0.2


def test_no_lines_means_no_correction(broadcast):
    sport, _, hs, _ = broadcast
    grass = np.full((540, 960, 3), (42, 118, 39), np.uint8)
    assert refine_on_lines(grass, hs[0], DEFAULT_PITCHES[sport]) is None


def test_biased_optical_flow_does_not_drift(broadcast, monkeypatch):
    sport, video, hs, _ = broadcast
    pitch = DEFAULT_PITCHES[sport]
    table = pitch_landmarks(pitch)
    names = NAMES[sport]
    points = map(tuple, unproject(hs[0], [table[n] for n in names]))
    keys = [Keyframe(0, dict(zip(names, points)))]
    bias = np.array([[1, 0, 0.7], [0, 1, 0.5], [0, 0, 1.0]])
    monkeypatch.setattr(
        module, "camera_motion", lambda *a: bias @ camera_motion(*a), raising=True
    )

    def worst():
        c = Calibration(
            "x", 10, pitch.length, pitch.width, keys, sport, pitch.in_goal
        )
        with VideoReader(video) as reader:
            maps = KeyframeFlowMapper(c).map_frames(reader, [Segment(0, 30, True)])
        assert all(m.usable for m in maps)
        return error_m(maps[30].H, hs[30])

    assert worst() < 0.4
    monkeypatch.setattr(module, "refine_on_lines", lambda *a, **k: None)
    assert worst() > 1.5
