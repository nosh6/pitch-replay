"""Team of each person in a match, whatever the light.

Colours alone fail where shadow and sun meet, or when a player bends. People
whose colour leaves no doubt teach a small network, with their light changed at
random, and the network then names everyone. It is trained for one match.
"""

from pathlib import Path

import cv2
import numpy as np

from .calibration import grass_mask
from .light import light_gains, relight

ROLES = ("home", "away", "referee")
ROLE_CHANCES = [f"p_{role}" for role in ROLES]
CROP = 32, 64
SURE_LAB = 14.0  # distance to a kit under which a colour leaves no doubt
OFFICIAL_AB = 18.0  # hue distance to both kits that only an official shows


def crops_of(image: np.ndarray, boxes) -> np.ndarray:
    height, width = image.shape[:2]
    result = np.zeros((len(boxes), CROP[1], CROP[0], 3), np.uint8)
    for i, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, float)):
        part = image[
            max(0, int(y1)) : min(height, int(y2)), max(0, int(x1)) : min(width, int(x2))
        ]
        if part.size:
            result[i] = cv2.resize(part, CROP, interpolation=cv2.INTER_AREA)
    return result


def sure_roles(image, boxes, kits: dict) -> np.ndarray:
    """Role number of upright people whose shirt colour is clear, else -1."""
    known = np.array([kits["home"], kits["away"]], float)
    result = np.full(len(boxes), -1)
    for i, gain in enumerate(light_gains(image, boxes)):
        x1, y1, x2, y2 = boxes[i]
        w, h = x2 - x1, y2 - y1
        if h < 1.5 * w or y2 > image.shape[0] - 4:
            continue
        shirt = image[
            max(0, int(y1 + 0.15 * h)) : int(y1 + 0.45 * h),
            max(0, int(x1 + 0.25 * w)) : int(x2 - 0.25 * w),
        ]
        if shirt.size == 0:
            continue
        cloth = grass_mask(shirt) == 0
        if cloth.sum() < 15:
            continue
        lab = cv2.cvtColor(relight(shirt, gain).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        colour = np.median(lab[cloth], axis=0)
        hue = np.linalg.norm(known[:, 1:] - colour[1:], axis=1)
        if hue.min() > OFFICIAL_AB:
            result[i] = 2
            continue
        # Lighter than the light kit, or darker than the dark one, is no doubt.
        low, high = known[:, 0].argmin(), known[:, 0].argmax()
        lightness = np.clip(colour[0], known[low, 0], known[high, 0])
        away = np.hypot(known[:, 0] - lightness, hue)
        if away.min() < SURE_LAB and away.max() > 1.5 * SURE_LAB:
            result[i] = away.argmin()
    return result


def _network():
    from torch import nn

    def block(a, b, size, pad):
        return nn.Conv2d(a, b, size, 2, pad), nn.BatchNorm2d(b), nn.ReLU()

    return nn.Sequential(
        *block(3, 24, 5, 2),
        *block(24, 48, 3, 1),
        *block(48, 64, 3, 1),
        nn.AvgPool2d((2, 4)),
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(256, len(ROLES)),
    )


def _linear(crops):
    import torch

    light = torch.from_numpy(np.ascontiguousarray(crops[..., ::-1]))
    return (light.permute(0, 3, 1, 2).float() / 255) ** 2.2


def _centred(light):
    """Logarithm of light, without its overall level."""
    value = (light + 0.004).log()
    return value - value.mean((1, 2, 3), keepdim=True)


def _other_light(light, torch):
    """Random brightness and tint, and sometimes the edge of a shadow."""
    n, _, height, _ = light.shape

    def between(low, high, *shape):
        return torch.empty(n, *shape).uniform_(np.log(low), np.log(high)).exp()

    light = torch.where(torch.rand(n, 1, 1, 1) < 0.5, light.flip(3), light)
    edge = torch.randint(5, height - 4, (n, 1))
    below = (torch.arange(height)[None] >= edge) & (torch.rand(n, 1) < 0.4)
    shade = torch.where(below, between(0.2, 5, 1), 1.0)[:, None, :, None]
    light = light * between(0.12, 2.5, 1, 1, 1) * shade * between(0.85, 1.15, 3, 1, 1)
    shift = torch.randint(-3, 4, (2,)).tolist()
    return light.clamp(0, 1).roll(shift, (2, 3))


def train(crops: np.ndarray, roles: np.ndarray, path: Path, epochs: int = 45) -> None:
    """Fit the network on people of known role (0 home, 1 away, 2 official)."""
    import torch
    from torch.nn import functional

    counts = np.bincount(roles, minlength=len(ROLES))
    if counts[:2].min() < 50:
        raise ValueError("Too few clearly visible players of one team; check the kits")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        order = np.random.default_rng(0)
        network, light = _network(), _linear(crops)
        target = torch.from_numpy(roles.astype(np.int64))
        weight = torch.tensor(1 / np.sqrt(np.maximum(counts, 1)), dtype=torch.float32)
        batches = -(-len(roles) // 128)
        adam = torch.optim.AdamW(network.parameters(), 2e-3, weight_decay=1e-2)
        pace = torch.optim.lr_scheduler.OneCycleLR(
            adam, 4e-3, total_steps=epochs * batches
        )
        for _ in range(epochs):
            for part in np.array_split(order.permutation(len(roles)), batches):
                seen = network(_centred(_other_light(light[part], torch)))
                loss = functional.cross_entropy(
                    seen, target[part], weight / weight.mean(), label_smoothing=0.05
                )
                adam.zero_grad()
                loss.backward()
                adam.step()
                pace.step()
    torch.save(network.state_dict(), path)


class KitReader:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._network = None

    def read(self, image: np.ndarray, boxes) -> np.ndarray:
        """Probability of each role in ROLES, one row per box."""
        import torch

        if self._network is None:
            self._network = _network()
            self._network.load_state_dict(torch.load(self.path, weights_only=True))
            self._network.eval()
        if len(boxes) == 0:
            return np.empty((0, len(ROLES)))
        with torch.no_grad():
            seen = self._network(_centred(_linear(crops_of(image, boxes))))
        return seen.softmax(1).numpy()
