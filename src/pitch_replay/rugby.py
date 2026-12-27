"""Rugby union measurements inferred from positions alone.

Nothing here reads referee or event data. Rucks, kicks, carries and turnovers
are geometric inferences, so they are estimates, not official counts. All
direction-dependent results are None while attacking directions are unknown.
"""

import numpy as np
import pandas as pd

from .sports import RUGBY_22
from .tracking import Clip

ROLES = ("home", "away")
# Players crowd the ball constantly: ignore momentary nearest players.
MIN_HOLD_S = 0.2
# A pass cannot go forward. The margin allows for the passer's momentum and
# tracking noise; well beyond it, the ball was kicked.
FORWARD_MARGIN_M = 5.0
KICK_M = 15.0
RUCK_RADIUS_M = 1.0
RUCK_PLAYERS_M = 2.5
RUCK_MIN_S = 1.0
RUCK_MAX_HIDDEN_S = 10.0
FAST_RUCK_S = 3.0
CARRY_M = 1.0

SPELL_COLUMNS = ["role", "track_id", "start", "end", "x0", "y0", "x1", "y1", "ruck"]


def _cached(clip, name, compute):
    # The cache is keyed on direction too, as Clip metadata may be corrected.
    key = clip.meta.home_attacks
    cache = clip.__dict__.setdefault("_rugby_cache", {})
    if (name, key) not in cache:
        cache[name, key] = compute(clip)
    return cache[name, key]


def _ball(clip):
    from .stats import _usable_rows

    df = _usable_rows(clip)
    return df.loc[df.role == "ball"].drop_duplicates("frame").sort_values("frame")


def zone(y: float, width: float) -> str:
    """Wide: inside a 15 m line. Middle: the central 15 m. Edge: between them."""
    if abs(y) > width / 2 - 15:
        return "wide"
    return "middle" if abs(y) <= 7.5 else "edge"


def rucks(clip: Clip) -> pd.DataFrame:
    """Spans where the ball rests with players of both teams around it.

    Scrums and stationary mauls look the same from positions and are included.
    The ball may be hidden inside a span, but must reappear where it vanished.
    """
    return _cached(clip, "rucks", _rucks)


def _rucks(clip):
    from .stats import _position_points

    ball = _ball(clip)
    frames = ball.frame.to_numpy()
    xy = ball[["x", "y"]].to_numpy(dtype=float)
    fps, players = clip.meta.fps, _position_points(clip)
    bad = np.concatenate(([0], np.cumsum(~clip._usable)))
    rows, i = [], 0
    while i < len(frames):
        j = i
        while (
            j + 1 < len(frames)
            and np.linalg.norm(xy[j + 1] - xy[i]) <= RUCK_RADIUS_M
            and (frames[j + 1] - frames[j]) / fps <= RUCK_MAX_HIDDEN_S
            and bad[frames[j + 1]] == bad[frames[j]]
        ):
            j += 1
        centre = xy[i : j + 1].mean(axis=0)
        if (frames[j] - frames[i]) / fps >= RUCK_MIN_S and _contested(
            players, range(frames[i], frames[j] + 1), centre
        ):
            rows.append((int(frames[i]), int(frames[j]), *map(float, centre)))
            i = j + 1
        else:
            i += 1
    result = pd.DataFrame(rows, columns=["start", "end", "x", "y"])
    result["seconds"] = (result.end - result.start) / fps
    return result


def _contested(players, frames, centre):
    counts = []
    for f in frames:
        near = [
            int(
                (np.linalg.norm(players[f, r] - centre, axis=1) <= RUCK_PLAYERS_M).sum()
            )
            if (f, r) in players
            else 0
            for r in ROLES
        ]
        counts.append(near)
    home, away = np.median(np.array(counts), axis=0)
    return home >= 1 and away >= 1 and home + away >= 3


def spells(clip: Clip) -> pd.DataFrame:
    """Consecutive holders of the ball, with one holder per ruck: its winner."""
    return _cached(clip, "spells", _spells)


def _spells(clip):
    from .stats import possession

    owners = possession(clip)
    ids = owners.owner_track_id.astype("float").to_numpy().copy()
    roles = owners.owner_role.to_numpy(dtype=object, na_value=None).copy()
    ruck_of = np.full(len(ids), -1)
    for i, ruck in enumerate(rucks(clip).itertuples()):
        # Whoever is nearest as the ball leaves plays it; before that the
        # nearest player flickers between everyone in the ruck.
        tail = max(ruck.start, ruck.end - round(0.4 * clip.meta.fps))
        last = pd.Series(ids[tail : ruck.end + 1]).dropna()
        winner = last.mode().iloc[0] if len(last) else np.nan
        role = None if np.isnan(winner) else roles[tail:][ids[tail:] == winner][0]
        span = slice(ruck.start, ruck.end + 1)
        ids[span], roles[span], ruck_of[span] = winner, role, i
    runs = []
    for f in np.flatnonzero(~np.isnan(ids)):
        if runs and runs[-1][0] == ids[f]:
            runs[-1][3] = f
            runs[-1][4] += 1
            runs[-1][5] = max(runs[-1][5], ruck_of[f])
        else:
            runs.append([ids[f], roles[f], f, f, 1, ruck_of[f]])
    merged = []
    for track, role, start, end, count, ruck in runs:
        if count / clip.meta.fps < MIN_HOLD_S:
            continue
        if merged and merged[-1][1] == track:
            merged[-1][3], merged[-1][-1] = end, max(merged[-1][-1], ruck)
        else:
            merged.append([role, int(track), start, end, ruck])
    # The ball may be hidden at the edge of a ruck: use the nearest sample.
    ball = _ball(clip)
    at = ball.frame.to_numpy()
    xy = ball[["x", "y"]].to_numpy(dtype=float)
    rows = [
        (
            role,
            track,
            int(start),
            int(end),
            *xy[min(np.searchsorted(at, start), len(at) - 1)],
            *xy[max(np.searchsorted(at, end, side="right") - 1, 0)],
            int(ruck),
        )
        for role, track, start, end, ruck in merged
    ]
    return pd.DataFrame(rows, columns=SPELL_COLUMNS)


def transfers(clip: Clip) -> pd.DataFrame:
    """Each change of holder: pass, kick, turnover or unclear, with its gain."""
    return _cached(clip, "transfers", _transfers)


def _transfers(clip):
    from .stats import attack_directions

    directions = attack_directions(clip)
    held = spells(clip)
    rows = []
    for a, b in zip(held.iloc[:-1].itertuples(), held.iloc[1:].itertuples()):
        gain = (b.x0 - a.x1) * directions[a.role] if directions else float("nan")
        same = a.role == b.role
        if gain > KICK_M:
            kind = "kick"
        elif not same:
            kind = "turnover"
        elif gain > FORWARD_MARGIN_M:
            kind = "unclear"
        else:
            kind = "pass"
        rows.append((b.start, a.role, b.role, kind, gain))
    return pd.DataFrame(rows, columns=["frame", "from_role", "to_role", "kind", "gain"])


def pass_events(clip: Clip) -> np.ndarray:
    events = np.zeros((clip.meta.n_frames, 2), dtype=np.int64)
    moves = transfers(clip)
    for i, role in enumerate(ROLES):
        chosen = moves.kind.eq("pass") & moves.from_role.eq(role)
        events[moves.loc[chosen, "frame"].to_numpy(dtype=int), i] = 1
    return events


def _depths(clip):
    """Ball depth per frame towards each team's target goal line, NaN unseen."""
    from .stats import attack_directions

    directions = attack_directions(clip)
    if directions is None:
        return None
    x = _ball(clip).set_index("frame").x.reindex(range(clip.meta.n_frames))
    return np.column_stack([x.to_numpy(dtype=float) * directions[r] for r in ROLES])


def cumulative_territory(clip: Clip) -> np.ndarray | None:
    """Running share of ball frames in the half each team attacks; home, away."""
    depths = _depths(clip)
    if depths is None:
        return None
    counts = (depths > 0).cumsum(axis=0)
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts, total, out=np.zeros(counts.shape, dtype=float), where=total != 0
    )


def visits_22(clip: Clip) -> list[tuple[str, int, int | None]] | None:
    """(team, first frame, exit frame) each time the ball enters that team's target 22.

    The ball must come back out by a metre before another entry counts, so
    jitter on the line adds nothing. A clip that starts inside adds no entry.
    The exit is None when the ball is never seen leaving.
    """
    depths = _depths(clip)
    if depths is None:
        return None
    line = clip.meta.pitch_length / 2 - RUGBY_22
    result = []
    for i, role in enumerate(ROLES):
        outside, start = False, None
        for f in np.flatnonzero(np.isfinite(depths[:, i])):
            if depths[f, i] >= line:
                if outside:
                    start = int(f)
                outside = False
            elif depths[f, i] < line - 1:
                if start is not None:
                    result.append((role, start, int(f)))
                outside, start = True, None
        if start is not None:
            result.append((role, start, None))
    return sorted(result, key=lambda visit: visit[1])


def cumulative_entries_22(clip: Clip) -> np.ndarray | None:
    """Running count of 22 entries; columns home, away."""
    visits = visits_22(clip)
    if visits is None:
        return None
    events = np.zeros((clip.meta.n_frames, 2), dtype=np.int64)
    for role, start, _ in visits:
        events[start, ROLES.index(role)] = 1
    return events.cumsum(axis=0)


def phases(clip: Clip) -> pd.DataFrame:
    """Ruck to next ruck without losing the ball: gain, zones and ruck speed."""
    from .stats import attack_directions

    directions = attack_directions(clip)
    found, held = rucks(clip), spells(clip)
    rows = []
    if directions is not None:
        for i in range(len(found) - 1):
            here, there = found.iloc[i], found.iloc[i + 1]
            winner = held.loc[held.ruck == i]
            if winner.empty:
                continue
            role = winner.role.iloc[0]
            # A spell running into the next ruck belongs to that ruck's winner.
            between = held.loc[
                (held.start >= winner.start.iloc[0]) & (held.end < there.start)
            ]
            moves = transfers(clip)
            kicked = moves.kind.eq("kick") & moves.frame.between(here.end, there.start)
            if not between.role.eq(role).all() or kicked.any():
                continue
            width = clip.meta.pitch_width
            rows.append(
                (
                    role,
                    (there.x - here.x) * directions[role],
                    zone(here.y, width),
                    # The same zone means the same side of the field too.
                    zone(here.y, width) == zone(there.y, width)
                    and (zone(here.y, width) == "middle" or here.y * there.y > 0),
                )
            )
    return pd.DataFrame(rows, columns=["role", "gain", "zone", "same_zone"])


def _mean(values):
    return float(values.mean()) if len(values) else None


def summary(clip: Clip) -> dict:
    """Whole-clip rugby statistics per team; undefined measurements are None."""
    from .stats import attack_directions

    directions = attack_directions(clip)
    territory, entries = cumulative_territory(clip), cumulative_entries_22(clip)
    moves, held, found, steps = (
        transfers(clip),
        spells(clip),
        rucks(clip),
        phases(clip),
    )
    known = territory is not None
    seen = known and len(territory) and territory[-1].sum() > 0
    totals = entries[-1] if known and len(entries) else np.zeros(2, dtype=int)
    result = {}
    for i, role in enumerate(ROLES):
        sign = directions[role] if directions else 0
        mine = held.loc[held.role == role]
        gains = (mine.x1 - mine.x0) * sign
        carries = gains[gains >= CARRY_M]
        sent = moves.loc[moves.from_role == role]
        kicks = sent.loc[sent.kind == "kick"]
        won = found.loc[found.index.isin(mine.ruck)]
        own = steps.loc[steps.role == role]
        result[role] = {
            "entries_22": int(totals[i]) if known else None,
            "entries_22_difference": int(totals[i] - totals[1 - i]) if known else None,
            "territory_share": float(territory[-1][i]) if seen else None,
            "carries": len(carries) if known else None,
            "metres_carried": float(carries.sum()) if known else None,
            "mean_pass_depth_m": _mean(-sent.loc[sent.kind == "pass", "gain"].dropna()),
            "kicks": len(kicks) if known else None,
            "kicks_retained": int(kicks.to_role.eq(role).sum()) if known else None,
            "turnovers_conceded": int(sent.kind.eq("turnover").sum())
            if known
            else None,
            "rucks_won": len(won),
            "mean_ruck_seconds": _mean(won.seconds),
            "fast_ruck_share": _mean(won.seconds < FAST_RUCK_S),
            "phases": len(own) if known else None,
            "metres_per_phase": _mean(own.gain),
            "gain_line_rate": _mean(own.gain > 0),
            "metres_per_phase_by_ruck_zone": {
                name: _mean(own.loc[own.zone == name, "gain"])
                for name in ("wide", "edge", "middle")
            },
            "next_ruck_same_zone_rate": _mean(own.same_zone),
        }
    return result
