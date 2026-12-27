"""Small deterministic offline demonstration with intentional visibility gaps."""

import numpy as np
import pandas as pd

from .sports import DEFAULT_PITCHES
from .tracking import DEFAULT_TEAM_COLOURS, Clip, FRAME_COLUMNS, MatchMeta, TeamMeta


def synthetic_clip(
    seconds: float = 10.0, fps: float = 25.0, seed: int = 0, sport: str = "football"
) -> Clip:
    if seconds < 0 or not np.isfinite(seconds) or fps <= 0 or not np.isfinite(fps):
        raise ValueError("seconds must be nonnegative and fps positive")
    if sport == "rugby":
        return _rugby_clip(seconds, fps, seed)
    n = round(seconds * fps)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, 23)
    bases = []
    for team in range(2):
        bases.extend(
            [
                (
                    sign * (42 if i == 0 else 28 - (i - 1) // 4 * 12),
                    0 if i == 0 else ((i - 1) % 4 - 1.5) * 15,
                )
                for i in range(11)
                for sign in [-1 if team == 0 else 1]
            ]
        )
    bases.append((0, -6))
    elapsed = np.zeros(23)
    rows = []
    for frame in range(n):
        positions = []
        for i, (bx, by) in enumerate(bases):
            observed = not (i in (3, 15) and n // 3 <= frame < n // 2)
            if observed and frame:
                elapsed[i] += 1 / fps
            angle = elapsed[i] * 0.35 + phase[i]
            x, y = bx + 3 * np.sin(angle), by + 2 * np.cos(angle)
            positions.append((x, y))
            role = "home" if i < 11 else "away" if i < 22 else "referee"
            rows.append(
                (frame, frame / fps, i + 1, role, x, y, observed, float(observed))
            )
        # Script ownership transfers, including same-team passes and turnovers.
        # These holders stay observed throughout the intentional visibility gaps.
        holders = (5, 6, 9, 16, 17, 20)
        holder = holders[int(frame / fps / 1.2) % len(holders)]
        x, y = positions[holder]
        rows.append((frame, frame / fps, 24, "ball", x + 0.6, y, True, 1.0))
    meta = MatchMeta(
        fps,
        TeamMeta("Home", DEFAULT_TEAM_COLOURS["home"]),
        TeamMeta("Away", DEFAULT_TEAM_COLOURS["away"]),
        f"Synthetic demonstration (seed {seed})",
        n,
        [],
        home_attacks="right",
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))


# Scripted rugby phase, as (seconds, x, y) waypoints. Home attacks right.
# Home ruck near halfway, a pass along the line, a break by 13 into the 22 and
# a tackle; away win the ruck and move the ball back through 9, 10 and 12.
_RUGBY_HOME = {
    1: [(0, 19.0, -17.4), (2, 19, -16), (6.4, 28.6, 19.4)],
    2: [(0, 18.8, -14.4), (2, 19, -13), (6.4, 28.4, 22.8)],
    3: [(0, 16, -9), (2.5, 18, -5), (7, 26, 15)],
    4: [(0, 20.6, -17.8), (2, 20, -16), (7, 27, 18)],
    5: [(0, 20.8, -14.2), (2, 20, -13), (7, 27, 24)],
    6: [(0, 14, -23), (2.5, 16, -20), (8, 25, 5)],
    7: [(0, 16, -12), (2, 17, -6), (6.2, 28.8, 21.2)],
    8: [(0, 14, -27), (3, 16, -23), (8, 25, -4)],
    9: [(0, 18.8, -16), (1.4, 18.8, -16), (6.4, 26, 20.5)],
    10: [(0, 12, -6), (1, 12, -6), (2, 14.5, -5), (7, 24, 10)],
    11: [(0, 12, -31), (4, 16, -30), (10, 24, -24)],
    12: [(0, 9.5, 4), (1.8, 9.5, 4), (2.8, 13, 5), (7, 25, 14)],
    13: [(0, 7.5, 13), (2.2, 7.5, 13), (3.2, 11.5, 14), (6.2, 30, 21)],
    14: [(0, 6, 27), (2.6, 7, 27), (6.4, 27, 29)],
    15: [(0, 0, 4), (3, 4, 9), (8, 14, 10)],
}
_RUGBY_AWAY = {
    1: [(0, 20.9, -17.2), (2, 21, -15), (7, 32, 12)],
    2: [(0, 20.9, -14.9), (2, 21, -12), (7, 32, 16)],
    3: [(0, 22, -20), (2.5, 18.5, -18), (7.5, 32, 0)],
    4: [(0, 22, -11), (2.5, 18.5, -9), (7, 32.4, 18.6)],
    5: [(0, 22, -7.5), (2.5, 18, -5), (7, 32.6, 23.4)],
    6: [(0, 22, -4), (2.5, 17.5, -1), (6.3, 31.2, 19.2)],
    7: [(0, 22, -0.5), (2.5, 17.5, 2), (6.2, 31, 22.4)],
    8: [(0, 22, 3), (2.5, 17.5, 6), (6.8, 32, 26)],
    9: [(0, 24, -13), (3, 23, 0), (7, 30.8, 21), (8.2, 30.8, 21), (10, 34, 18)],
    10: [(0, 22, 7), (2.5, 18, 10), (7.4, 37, 12), (8.4, 36.5, 12), (10, 36, 11)],
    11: [(0, 30, 29), (3, 24, 27), (7, 34, 30), (10, 38, 30)],
    12: [(0, 22, 11.5), (2.5, 18, 14), (7.6, 41, 3), (8.8, 40.5, 3), (10, 35, 1)],
    13: [(0, 22, 16.5), (3, 18.5, 19), (8, 42, -6), (10, 40, -7)],
    14: [(0, 32, -29), (5, 33, -26), (10, 40, -20)],
    15: [(0, 40, -2), (4, 41, 8), (6.5, 42, 14), (10, 45, 6)],
}
_RUGBY_REFEREE = [(0, 23, -22), (3, 20, -8), (7, 27, 27), (10, 31, 14)]
# (from second, holder); the 0.4 s before each change is the ball in flight.
_RUGBY_HOLDERS = [
    (0.0, ("home", 9)),
    (1.5, ("home", 10)),
    (2.4, ("home", 12)),
    (3.2, ("home", 13)),
    (7.0, ("away", 9)),
    (8.4, ("away", 10)),
    (9.3, ("away", 12)),
]


def _rugby_clip(seconds, fps, seed):
    n = round(seconds * fps)
    times = np.arange(n) / fps
    rng = np.random.default_rng(seed)
    people = [("home", k, v) for k, v in _RUGBY_HOME.items()]
    people += [("away", k, v) for k, v in _RUGBY_AWAY.items()]
    people.append(("referee", 0, _RUGBY_REFEREE))
    offsets = np.linspace(-0.3, 0.3, 13)
    paths, phases = {}, rng.uniform(0, 2 * np.pi, len(people))
    for (role, number, points), phase in zip(people, phases):
        t, x, y = np.array(points, dtype=float).T
        # Averaging around each instant rounds the corners at waypoints.
        at = times[:, None] + offsets
        paths[role, number] = np.column_stack(
            [
                np.interp(at, t, x).mean(axis=1) + 0.15 * np.sin(times + phase),
                np.interp(at, t, y).mean(axis=1) + 0.15 * np.cos(times + phase),
            ]
        )
    ball = np.empty((n, 2))
    starts = [start for start, _ in _RUGBY_HOLDERS]
    for f, t in enumerate(times):
        i = int(np.searchsorted(starts, t + 1e-9, side="right")) - 1
        ball[f] = paths[_RUGBY_HOLDERS[i][1]][f]
        if i + 1 < len(starts) and t > starts[i + 1] - 0.4:
            share = (t - starts[i + 1] + 0.4) / 0.4
            ball[f] += share * (paths[_RUGBY_HOLDERS[i + 1][1]][f] - ball[f])
    rows = []
    gap = range(n // 3, n // 2)
    for i, (role, number, _) in enumerate(people):
        for f in range(n):
            # Two wide players leave the shot; their last position is carried.
            observed = not ((role, number) in (("home", 11), ("away", 14)) and f in gap)
            x, y = paths[role, number][f if observed else max(0, gap.start - 1)]
            rows.append((f, f / fps, i + 1, role, x, y, observed, float(observed)))
    rows += [
        (f, f / fps, len(people) + 1, "ball", x + 0.4, y, True, 1.0)
        for f, (x, y) in enumerate(ball)
    ]
    pitch = DEFAULT_PITCHES["rugby"]
    meta = MatchMeta(
        fps,
        TeamMeta("Home", DEFAULT_TEAM_COLOURS["home"]),
        TeamMeta("Away", DEFAULT_TEAM_COLOURS["away"]),
        f"Synthetic rugby demonstration (seed {seed})",
        n,
        [],
        pitch.length,
        pitch.width,
        home_attacks="right",
        sport=pitch.sport,
        in_goal=pitch.in_goal,
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))
