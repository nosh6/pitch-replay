"""Shirt colours under one common light.

The shadow of a stand turns white shirts dark grey and hides the difference
between two kits. Grass is the same everywhere: how bright it looks around the
feet of a person tells how much light that person receives.
"""

import cv2
import numpy as np

from .calibration import grass_mask

GAMMA = 2.2
GRASS_LIGHT = 0.16  # linear luminance given to grass in full light
LIMITS = 0.25, 12.0
_LINEAR = (np.arange(256) / 255.0) ** GAMMA
_WEIGHTS = np.array([0.0722, 0.7152, 0.2126])  # BGR


def light_gains(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Factor on linear light that brings each person to the common light.

    People with no grass near their feet get the median factor of the others.
    """
    gains = np.full(len(boxes), np.nan)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float)):
        w, h = x2 - x1, y2 - y1
        top, left = max(0, int(y2 - 0.2 * h)), max(0, int(x1 - w))
        around = image[top : max(0, int(y2 + 0.15 * h)), left : max(0, int(x2 + w))]
        if around.size == 0:
            continue
        grass = grass_mask(around) > 0
        if grass.mean() >= 0.15:
            seen = np.median(_LINEAR[around[grass]], axis=0) @ _WEIGHTS
            gains[i] = np.clip(GRASS_LIGHT / max(seen, 1e-4), *LIMITS)
    known = np.isfinite(gains)
    gains[~known] = np.median(gains[known]) if known.any() else 1.0
    return gains


def relight(crop: np.ndarray, gain: float) -> np.ndarray:
    """The same pixels under the common light."""
    table = np.clip(_LINEAR * gain, 0, 1) ** (1 / GAMMA) * 255
    return cv2.LUT(crop, np.rint(table).astype(np.uint8))
