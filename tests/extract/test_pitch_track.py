import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from pitch_replay.extract.calibration import FrameMapping
from pitch_replay.extract.detect import DET_COLUMNS
from pitch_replay.extract.pitch_track import (
    N_BINS,
    N_LOOK,
    _histogram,
    ground_points,
    look_at_people,
    person_kits,
    track_on_pitch,
)
from pitch_replay.extract.shirt_numbers import NumberReader
from pitch_replay.tracking import Segment

WHITE = (90.0, 0.0, 0.0)
NAVY = (25.0, 2.0, -12.0)
# Ten pixels per metre, seen from above: enough for identities.
FLAT = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1.0]])


def look(shirt, bent=False, number=-1):
    """White or navy shirt over navy shorts; bending hides the shirt band."""
    shorts = NAVY
    bands = [shorts if bent else shirt, shorts, shorts]
    pixels = np.array([shirt] * 60 + [shorts] * 40)
    return np.concatenate([np.ravel(bands), _histogram(pixels), [number, number > 0]])


def scene(people, fps, seconds, missing=()):
    """`people`: (shirt, start xy, velocity). Returns detections, looks, truth."""
    rows, looks, truth = [], [], []
    for frame in range(round(seconds * fps)):
        t = frame / fps
        for who, (shirt, start, speed) in enumerate(people):
            if any(who == w and a <= t < b for w, a, b in missing):
                continue
            x, y = np.asarray(start) + np.asarray(speed) * t
            rows.append(
                (frame, x * 10 - 4, y * 10 - 18, x * 10 + 4, y * 10, 0.9, "person")
            )
            looks.append(look(shirt))
            truth.append(who)
    return pd.DataFrame(rows, columns=DET_COLUMNS), np.array(looks), truth


def follow(dets, looks, fps):
    n = int(dets.frame.max()) + 1
    mappings = [FrameMapping(FLAT, 0.1, True, 0) for _ in range(n)]
    points = np.column_stack(((dets.x1 + dets.x2) / 20, dets.y2 / 10))
    return track_on_pitch(dets, fps, [Segment(0, n - 1, True)], mappings, looks, points)


def owners(dets, tracks, truth):
    keys = ["frame", "x1", "y1"]
    return tracks.merge(dets.assign(who=truth)[[*keys, "who"]], on=keys)


@pytest.mark.parametrize("fps", [24, 6])
def test_opponents_who_cross_keep_their_numbers(fps):
    people = [(WHITE, (0, 10), (3, 0)), (NAVY, (12, 10.2), (-3, 0))]
    dets, looks, truth = scene(people, fps, 4)
    found = owners(dets, follow(dets, looks, fps), truth)
    assert len(found) == len(dets)
    assert found.track_id.nunique() == 2
    assert found.groupby("track_id").who.nunique().eq(1).all()


@pytest.mark.parametrize("fps", [24, 6])
def test_a_hidden_player_is_not_replaced_by_the_opponent(fps):
    # The navy player vanishes where the white one is about to stand.
    people = [(NAVY, (10, 10), (0, 0)), (WHITE, (4, 10), (2, 0))]
    dets, looks, truth = scene(people, fps, 5, missing=[(0, 2.0, 4.0)])
    found = owners(dets, follow(dets, looks, fps), truth)
    assert found.groupby("track_id").who.nunique().eq(1).all()
    assert found.track_id.nunique() == 2


def test_a_new_shot_starts_new_numbers():
    dets, looks, _ = scene([(WHITE, (0, 10), (1, 0))], 24, 2)
    mappings = [FrameMapping(FLAT, 0.1, True, 0) for _ in range(48)]
    points = np.column_stack(((dets.x1 + dets.x2) / 20, dets.y2 / 10))
    shots = [Segment(0, 23, True), Segment(24, 47, True)]
    found = track_on_pitch(dets, 24, shots, mappings, looks, points)
    assert found.groupby("track_id").frame.agg(["min", "max"]).to_numpy().tolist() == [
        [0, 23],
        [24, 47],
    ]


def test_bent_player_keeps_the_kit_of_the_whole_body():
    shirts = [WHITE] * 40 + [NAVY] * 40 + [(50, 45, 25)] * 40 + [WHITE] * 5
    looks = np.array([look(s, bent=i >= 120) for i, s in enumerate(shirts)])
    wide = np.where(np.arange(125) >= 120, 60, 10)
    dets = pd.DataFrame(
        {"x1": 0.0, "y1": 0.0, "x2": wide, "y2": 40.0, "confidence": 0.9}
    )
    kits = person_kits(dets, looks)
    assert (kits[120:] == kits[0]).all()
    assert len(set(kits[[0, 40, 80]])) == 3


def test_hidden_feet_come_from_the_usual_height():
    # A camera behind y = 0: depth grows as the box bottom rises in the image.
    mapping = FrameMapping(
        np.linalg.inv(np.array([[1000, 0, 0], [0, 0, 5000], [0, 1, 0.0]])), 0.1, True, 0
    )
    rows = []

    def person(frame, x, depth, cut=None):
        foot, head = 5000 / depth, 5000 / depth - 1800 / depth
        half = 300 / depth
        middle = 1000 * x / depth
        rows.append(
            (frame, middle - half, head, middle + half, cut or foot, 0.9, "person")
        )
        return head

    for frame in range(30):
        person(frame, 5, 25)
        head = person(frame, 0, 20)
        person(frame, 0, 24, cut=head + 5)
    dets = pd.DataFrame(rows, columns=DET_COLUMNS)
    points = ground_points(dets, [mapping] * 30)
    assert points[2] == pytest.approx([0, 24], abs=0.5)
    assert points[0] == pytest.approx([5, 25], abs=1e-6)


def test_looks_describe_a_shirt_and_ignore_grass():
    image = np.zeros((100, 60, 3), np.uint8)
    image[:] = (60, 150, 70)
    image[10:90, 20:40] = 255

    class Reader:
        info = SimpleNamespace(fps=6)

        def read(self, frame):
            return image

    dets = pd.DataFrame([(0, 15, 10, 45, 90, 0.9, "person")], columns=DET_COLUMNS)
    looks = look_at_people(dets, Reader())
    assert looks.shape == (1, N_LOOK + N_BINS + 2)
    assert looks[0, 0] == pytest.approx(100, abs=1)
    assert looks[0, N_LOOK:-2].sum() == pytest.approx(1)


def two_team_mates(numbers_at, seconds=8):
    """Two white players meet, hide each other for a second, and part again."""
    people = [(WHITE, (0, 10), (1.5, 0)), (WHITE, (12, 10), (-1.5, 0))]
    dets, looks, truth = scene(people, 6, seconds, missing=[(1, 3.5, 4.5)])
    seconds = dets.frame.to_numpy() / 6
    for i, who in enumerate(truth):
        if numbers_at(seconds[i]):
            looks[i, -2:] = (4, 7)[who], 0.95
    return dets, looks, truth


def test_shirt_numbers_undo_a_swap_between_team_mates():
    dets, looks, truth = two_team_mates(lambda t: t < 2 or t > 6)
    found = owners(dets, follow(dets, looks, 6), truth)
    away = found[(found.frame < 12) | (found.frame > 36)]
    assert away.groupby("track_id").who.nunique().eq(1).all()
    assert away.groupby("who").track_id.nunique().eq(1).all()
    assert (away["shirt"] == np.where(away.who == 0, 4, 7)).all()


def test_one_misread_number_changes_nothing():
    dets, looks, _ = scene([(WHITE, (0, 10), (1, 0))], 6, 5)
    looks[::3, -2:] = 4, 0.95
    looks[10, -2:] = 17, 0.8
    found = follow(dets, looks, 6)
    assert found.track_id.nunique() == 1
    assert found["shirt"].eq(4).all()


def test_two_players_in_view_never_share_a_number():
    people = [(WHITE, (0, 10), (1, 0)), (WHITE, (0, 20), (1, 0))]
    dets, looks, truth = scene(people, 6, 4)
    first, second = np.flatnonzero(np.array(truth) == 0), np.flatnonzero(truth)
    looks[first[::3], -2:] = 12, 0.95
    looks[second[:2], -2:] = 12, 0.8
    found = owners(dets, follow(dets, looks, 6), truth)
    assert found[found.who == 0]["shirt"].eq(12).all()
    assert found[found.who == 1]["shirt"].eq(-1).all()


def test_number_reader_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    image = np.zeros((200, 100, 3), np.uint8)
    numbers, scores = NumberReader().read(image, np.array([[10, 10, 70, 190.0]]), [0.9])
    assert numbers.tolist() == [-1] and scores.tolist() == [0]


def test_number_reader_reads_a_back():
    pytest.importorskip("rapidocr_onnxruntime")
    image = np.full((200, 100, 3), 255, np.uint8)
    cv2.putText(image, "12", (28, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 20, 20), 4)
    numbers, scores = NumberReader().read(image, np.array([[10, 10, 90, 190.0]]), [0.9])
    assert numbers.tolist() == [12] and scores[0] > 0.6


def test_nobody_gives_an_empty_table():
    dets = pd.DataFrame(columns=DET_COLUMNS).astype({"frame": int})
    found = track_on_pitch(
        dets,
        24,
        [Segment(0, 9, True)],
        [FrameMapping(FLAT, 0.1, True, 0)] * 10,
        np.empty((0, N_LOOK + N_BINS + 2)),
    )
    assert found.empty and "foot_x" in found
