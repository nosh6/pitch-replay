"""Metre landmarks: top = far side (negative y); bottom = near side (+y).

Left/right are diagram directions, never teams or camera-dependent attack directions.
Box corner suffixes describe the diagram, including the goal-line corners.
Regulation markings retain their dimensions when pitch length/width changes.
"""

import math

from ..sports import (
    DEFAULT_PITCHES,
    RUGBY_10,
    RUGBY_22,
    RUGBY_DASH_HALF,
    RUGBY_DASHES,
    RUGBY_POST_HALF_GAP,
    Pitch,
)


def landmarks(
    length: float = 105.0, width: float = 68.0
) -> dict[str, tuple[float, float]]:
    if not math.isfinite(length + width) or length < 40 or width < 41:
        raise ValueError("pitch too small for regulation markings")
    p = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, -width / 2),
        "halfway_near": (0.0, width / 2),
        "halfway_top": (0.0, -width / 2),
        "halfway_bottom": (0.0, width / 2),
    }
    for name, pt in [
        ("top", (0.0, -9.15)),
        ("bottom", (0.0, 9.15)),
        ("left", (-9.15, 0.0)),
        ("right", (9.15, 0.0)),
    ]:
        p["centre_circle_" + name] = pt
    arc_y = math.sqrt(9.15**2 - 5.5**2)
    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        for name, y in [
            ("far", -width / 2),
            ("near", width / 2),
            ("top", -width / 2),
            ("bottom", width / 2),
        ]:
            p[f"{side}_corner_{name}"] = (goal, y)
        p[f"{side}_penalty_spot"] = (goal - sign * 11, 0.0)
        for area, depth, half in [
            ("penalty_area", 16.5, 20.16),
            ("goal_area", 5.5, 9.16),
        ]:
            x0, x1 = sorted((goal, goal - sign * depth))
            for horiz, x in [("left", x0), ("right", x1)]:
                for vert, y in [("top", -half), ("bottom", half)]:
                    p[f"{side}_{area}_{vert}_{horiz}"] = (x, y)
        for name, y in [("far", -arc_y), ("near", arc_y)]:
            p[f"{side}_penalty_arc_{name}"] = (goal - sign * 16.5, y)
    return p


def rugby_landmarks(
    length: float = 100.0, width: float = 70.0, in_goal: float = 10.0
) -> dict[str, tuple[float, float]]:
    """Line crossings and post bases of a rugby union field.

    `left_22m_far` is a line meeting the far touchline; `left_22m_15m_far` is
    the same line meeting the dash 15 m in from that touchline, and
    `left_22m_15m_far_right` is the right-hand end of that dash.
    """
    if (
        not math.isfinite(length + width + in_goal)
        or length < 2 * (RUGBY_22 + RUGBY_10)
        or width < 2 * RUGBY_DASHES[-1] + 2 * RUGBY_POST_HALF_GAP
        or in_goal < 0
    ):
        raise ValueError("pitch too small for regulation markings")
    p = {"halfway_mark": (0.0, 0.0)}

    def crossings(name, x, touch=True, dashes=True):
        rows = [("", 0.0)] if touch else []
        rows += [(f"_{d:g}m", d) for d in RUGBY_DASHES] if dashes else []
        for suffix, inset in rows:
            p[f"{name}{suffix}_far"] = (x, inset - width / 2)
            p[f"{name}{suffix}_near"] = (x, width / 2 - inset)

    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        if in_goal:
            crossings(f"{side}_dead_ball", goal + sign * in_goal, dashes=False)
        crossings(f"{side}_goal_line", goal, dashes=False)
        p[f"{side}_post_far"] = (goal, -RUGBY_POST_HALF_GAP)
        p[f"{side}_post_near"] = (goal, RUGBY_POST_HALF_GAP)
        crossings(f"{side}_5m", goal - sign * 5, touch=False)
        crossings(f"{side}_22m", goal - sign * RUGBY_22)
        crossings(f"{side}_10m", sign * RUGBY_10)
        if side == "left":
            crossings("halfway", 0.0)
    # Dash ends come last: a tight shot shows few crossings, but many of these.
    for name, x in [
        ("halfway", 0.0),
        ("left_10m", -RUGBY_10),
        ("right_10m", RUGBY_10),
        ("left_22m", RUGBY_22 - length / 2),
        ("right_22m", length / 2 - RUGBY_22),
    ]:
        for d in RUGBY_DASHES:
            for row, y in [("far", d - width / 2), ("near", width / 2 - d)]:
                for end, dx in [("left", -RUGBY_DASH_HALF), ("right", RUGBY_DASH_HALF)]:
                    p[f"{name}_{d:g}m_{row}_{end}"] = (x + dx, y)
    return p


def pitch_landmarks(pitch: Pitch) -> dict[str, tuple[float, float]]:
    if pitch.sport == "rugby":
        return rugby_landmarks(pitch.length, pitch.width, pitch.in_goal)
    return landmarks(pitch.length, pitch.width)


LANDMARKS = landmarks()
RUGBY_LANDMARKS = pitch_landmarks(DEFAULT_PITCHES["rugby"])
