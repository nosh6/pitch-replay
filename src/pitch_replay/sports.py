"""Pitch geometry per sport, shared by the renderer, statistics and extraction.

Coordinates are metres from the centre of the pitch. `length` always runs from
goal line to goal line; a rugby in-goal lies beyond it, up to the dead-ball line.
"""

from dataclasses import dataclass
import math

import numpy as np

SPORTS = ("football", "rugby")

# Rugby union, World Rugby Law 1. Distances stay fixed on smaller fields.
RUGBY_22 = 22.0
RUGBY_10 = 10.0
RUGBY_DASHES = (5.0, 15.0)
RUGBY_DASH_HALF = 2.5
RUGBY_POST_HALF_GAP = 2.8


@dataclass(frozen=True)
class Pitch:
    sport: str
    length: float
    width: float
    in_goal: float = 0.0

    @property
    def playing_length(self) -> float:
        """Length including both in-goals."""
        return self.length + 2 * self.in_goal


DEFAULT_PITCHES = {
    "football": Pitch("football", 105.0, 68.0),
    "rugby": Pitch("rugby", 100.0, 70.0, 10.0),
}


@dataclass(frozen=True)
class Markings:
    solid: list
    dashed: list
    spots: list
    posts: list


def markings(pitch: Pitch) -> Markings:
    """Painted lines as polylines, plus filled spots and goal-post bases."""
    return _rugby(pitch) if pitch.sport == "rugby" else _football(pitch)


def _rectangle(x, y):
    return [(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)]


def _arc(cx, cy, radius, start, sweep, n=60):
    a = np.radians(np.linspace(start, start + sweep, n))
    return list(zip(cx + radius * np.cos(a), cy + radius * np.sin(a)))


def _football(pitch):
    l, w = pitch.length / 2, pitch.width / 2
    solid = [_rectangle(l, w), [(0, -w), (0, w)], _arc(0, 0, 9.15, 0, 360, 100)]
    spots = [(0, 0)]
    angle = math.degrees(math.acos(5.5 / 9.15))
    for s in (-1, 1):
        goal = s * l
        for depth, half in ((16.5, 20.16), (5.5, 9.16), (-2, 3.66)):
            x = goal - s * depth
            solid.append([(goal, -half), (x, -half), (x, half), (goal, half)])
        spots.append((goal - s * 11, 0))
        solid.append(
            _arc(*spots[-1], 9.15, -angle if s < 0 else 180 - angle, 2 * angle)
        )
        for sy in (-1, 1):
            start = {(-1, -1): 0, (1, -1): 90, (1, 1): 180, (-1, 1): 270}[s, sy]
            solid.append(_arc(goal, sy * w, 1, start, 90, 12))
    return Markings(solid, [], spots, [])


def _rugby(pitch):
    l, w = pitch.length / 2, pitch.width / 2
    solid = [_rectangle(l + pitch.in_goal, w)]
    solid += [[(x, -w), (x, w)] for x in (-l, -l + RUGBY_22, 0, l - RUGBY_22, l)]
    solid.append([(-0.25, 0), (0.25, 0)])
    edge = l - 5
    dashed = [[(x, -w), (x, w)] for x in (-RUGBY_10, RUGBY_10)]
    dashed += [[(x, -w + 5), (x, w - 5)] for x in (-edge, edge)]
    # Along the touchlines, single five-metre dashes: one centred on each line
    # they cross, and one running infield from each five-metre line.
    centres = (-l + RUGBY_22, -RUGBY_10, 0, RUGBY_10, l - RUGBY_22)
    spans = [(x - RUGBY_DASH_HALF, x + RUGBY_DASH_HALF) for x in centres]
    spans += [(-edge, 5 - edge), (edge - 5, edge)]
    solid += [
        [(a, s * (w - d)), (b, s * (w - d))]
        for a, b in spans
        for d in RUGBY_DASHES
        for s in (-1, 1)
    ]
    posts = [(x, s * RUGBY_POST_HALF_GAP) for x in (-l, l) for s in (-1, 1)]
    return Markings(solid, dashed, [], posts)
