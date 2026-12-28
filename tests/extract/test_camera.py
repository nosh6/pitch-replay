import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pitch_replay.extract.camera import (
    Camera,
    CameraTracker,
    LineSolver,
    Pose,
    Scenery,
    image_to_pitch,
    project_pitch,
)
from pitch_replay.extract.calibration import FrameMapping
from pitch_replay.sports import Pitch, markings

SIZE = 960, 540
CAMERA = Camera(
    (0.0, 76.0, -10.0), -0.013, Pitch("rugby", 94.8, 67.7, 6.0), -0.17, crown=0.14
)


def pose(pan, tilt, focal):
    """Camera looking at the far touchline, turned right by `pan` degrees."""
    level = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    turn = Rotation.from_euler("yx", [-pan, tilt], degrees=True).as_matrix()
    return Pose(turn @ level, focal)


@pytest.fixture(scope="module")
def stadium():
    """Blobs in fixed directions, like the stand behind a pitch."""
    rng = np.random.default_rng(3)
    pan, tilt = rng.uniform(-60, 60, 6000), rng.uniform(-12, 5, 6000)
    looks = [pose(p, t, 1.0).rotation[2] for p, t in zip(pan, tilt)]
    return np.array(looks), rng.integers(60, 230, (6000, 3)), rng.uniform(0.1, 0.5, 6000)


def picture(view, stadium):
    width, height = SIZE
    image = np.full((height, width, 3), (60, 130, 70), np.uint8)
    q = stadium[0] @ view.rotation.T
    ahead = q[:, 2] > 0.1
    ideal = view.focal * q[ahead, :2] / q[ahead, 2:]
    keep = (np.abs(ideal) < 1.3).all(axis=1)
    lens = CAMERA.lens(view.focal, width, height)
    spots = lens.distort(ideal[keep] * width / 2 + [width / 2, height / 2])
    colours, sizes = stadium[1][ahead][keep], stadium[2][ahead][keep]
    for (x, y), colour, size in zip(spots, colours, sizes):
        r = max(2, int(np.radians(size) * view.focal * width / 2))
        cv2.rectangle(
            image, (int(x) - r, int(y) - r), (int(x) + r, int(y) + r), colour.tolist(), -1
        )
    drawn = markings(CAMERA.pitch)
    for line in [*drawn.solid, *drawn.dashed]:
        for a, b in zip(line, line[1:]):
            points = np.linspace(a, b, 60)
            pixels = project_pitch(CAMERA, view, points, width, height)
            pixels = pixels[np.isfinite(pixels).all(axis=1)]
            cv2.polylines(
                image, [np.rint(pixels * 16).astype(np.int32)], False, (245,) * 3, 2,
                cv2.LINE_AA, 4,
            )
    return image


def ground_error(found, true):
    """Metres between where two poses put the visible ground."""
    pixels = np.array([(x, y) for x in (200, 480, 760) for y in (330, 430, 500)], float)
    places = []
    for view in (found, true):
        H = image_to_pitch(CAMERA, view, *SIZE)
        lens = CAMERA.lens(view.focal, *SIZE)
        places.append(FrameMapping(H, 0, True, lens=lens).to_pitch(pixels))
    return np.linalg.norm(places[0] - places[1], axis=1).max()


def test_mapping_inverts_projection_on_the_domed_pitch():
    view = pose(12, 8, 3.0)
    ground = np.array([[10.0, 0.0], [20.0, 20.0], [5.0, -25.0]])
    pixels = project_pitch(CAMERA, view, ground, *SIZE)
    H = image_to_pitch(CAMERA, view, *SIZE)
    mapping = FrameMapping(H, 0, True, lens=CAMERA.lens(view.focal, *SIZE))
    assert np.abs(mapping.to_pitch(pixels) - ground).max() < 0.2


def test_lines_correct_a_slightly_wrong_pose(stadium):
    true = pose(15, 9, 3.2)
    start = true.moved([0.003, -0.002, 0.001, 0.01])
    assert ground_error(start, true) > 0.3
    found, report = LineSolver(CAMERA).solve(picture(true, stadium), start)
    assert report["lines"] >= 3 and report["directions"] == 2
    assert ground_error(found, true) < 0.15


def test_scenery_finds_the_camera_again_and_refuses_another_view(stadium, tmp_path):
    known = Scenery(CAMERA)
    for pan in (-15, 0, 15):
        view = pose(pan, 7, 3.0)
        known.add(known.describe(picture(view, stadium)), view)
    known.save(tmp_path / "views.npz")
    loaded = Scenery(CAMERA).load(tmp_path / "views.npz")
    assert len(loaded.views) == 3

    tracker = CameraTracker(CAMERA, loaded, retry=1)
    for pan in (4.0, 4.5):
        true = pose(pan, 7.5, 3.4)
        found, _ = tracker.step(picture(true, stadium))
        assert ground_error(found, true) < 0.3
    noise = np.random.default_rng(0).integers(0, 255, (540, 960, 3), np.uint8)
    assert tracker.step(cv2.GaussianBlur(noise, (0, 0), 4)) is None


def test_camera_json_round_trip():
    assert Camera.from_json(CAMERA.to_json()) == CAMERA
