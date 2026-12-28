import numpy as np
import pytest

from pitch_replay.extract.kits import KitReader, crops_of, sure_roles, train
from pitch_replay.extract.light import light_gains, relight

GRASS, WHITE, NAVY, RED = (60, 140, 80), (235, 235, 235), (60, 35, 30), (40, 30, 190)
KITS = {"home": [15, 2, -10], "away": [90, 0, 0]}
BOXES = np.array([[20 + 60 * i, 30, 40 + 60 * i, 90] for i in range(6)], float)


def scene(shade=1.0, seed=0):
    """Two navy, two white and two red players on grass, under one light."""
    rng = np.random.default_rng(seed)
    image = np.full((120, 380, 3), GRASS, float)
    for (x1, y1, x2, _), shirt in zip(BOXES.astype(int), [NAVY, NAVY, WHITE, WHITE, RED, RED]):
        image[y1 : y1 + 28, x1:x2] = shirt
        image[y1 + 28 : y1 + 60, x1 + 4 : x2 - 4] = (40, 30, 30)
    linear = (image / 255) ** 2.2 * shade
    return np.clip(255 * linear ** (1 / 2.2) + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)


def test_shade_is_undone_from_the_grass_at_the_feet():
    bright, dark = scene(1.0), scene(0.15)
    shirt = np.s_[35:55, 145:155]  # a white one
    assert dark[shirt].mean() < 0.5 * bright[shirt].mean()
    values = [
        relight(image[shirt], light_gains(image, BOXES)[2]).mean() for image in (bright, dark)
    ]
    assert values[0] == pytest.approx(values[1], rel=0.05)


def test_clear_colours_name_people_in_sun_and_shade():
    for shade in (1.0, 0.2):
        assert sure_roles(scene(shade), BOXES, KITS).tolist() == [0, 0, 1, 1, 2, 2]


def test_network_learns_kits_and_ignores_brightness(tmp_path):
    roles = np.array([0, 0, 1, 1, 2, 2])
    crops = np.concatenate([crops_of(scene(1.0, seed), BOXES) for seed in range(30)])
    train(crops, np.tile(roles, 30), tmp_path / "kits.pt", epochs=15)
    reader = KitReader(tmp_path / "kits.pt")
    for shade in (1.0, 0.15):
        seen = reader.read(scene(shade, 99), BOXES)
        assert seen.argmax(axis=1).tolist() == roles.tolist()
    assert reader.read(scene(), np.empty((0, 4))).shape == (0, 3)
    with pytest.raises(ValueError, match="Too few"):
        train(crops[:6], roles, tmp_path / "none.pt")
