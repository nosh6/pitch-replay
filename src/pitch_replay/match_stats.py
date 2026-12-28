"""Team statistics over a whole match, from many clips of one video.

A broadcast hides the ball in most frames and never shows all thirty players.
These figures therefore rest on where play is and how players move, and count
only what was filmed. Times are seconds of the source video.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .events import KICK_WAIT_S, POINTS
from .sports import RUGBY_22
from .stats import smoothed_speed
from .tracking import Clip, load_clip

TEAMS = ("home", "away")
PLAY_RADIUS_M = 6.0
MIN_VISIBLE = 8  # players needed to say where play is
ACTIVE_MPS = 1.3  # median speed that separates play from stoppages
STILL_MPS = 0.4  # position noise alone reaches 0.2 m/s on a motionless player
HIGH_SPEED_MPS = 5.5
SPRINT_MPS = 7.0
ENTRY_MIN_S = 2.0
LINEOUT_REACH_M = 18.0  # 15 m, and the error on the middle of the group
SCRUM_OUTCOMES = ("won", "lost", "penalty_won", "penalty_lost", "reset")
FASTEST_MPS = 10.0  # beyond, the track jumped from one player to another
PHASE_LEAD_S = 5.0  # a set piece may start just before play is seen
ENTRY_GAP_S = 6.0  # play seen elsewhere for this long ends a visit
UNSEEN_GAP_S = 45.0
SCORE_WINDOW_S = 15.0  # a try or kick this soon after a visit belongs to it


def play_position(clip: Clip) -> pd.DataFrame:
    """Where play is: the ball if seen, otherwise the thickest group of players."""
    rows = []
    for frame, group in clip.frames.groupby("frame"):
        ball = group.loc[group.role.eq("ball")]
        people = group.loc[group.role.isin(TEAMS), ["x", "y"]].to_numpy(float)
        if len(ball):
            place = ball[["x", "y"]].to_numpy(float)[0]
        elif len(people) >= MIN_VISIBLE:
            apart = np.linalg.norm(people[:, None] - people[None], axis=2)
            near = apart <= PLAY_RADIUS_M
            place = people[near[near.sum(axis=1).argmax()]].mean(axis=0)
        else:
            continue
        rows.append((int(frame), *place))
    result = pd.DataFrame(rows, columns=["frame", "x", "y"])
    window = max(1, round(1.5 * clip.meta.fps))
    for axis in ("x", "y"):
        result[axis] = result[axis].rolling(window, center=True, min_periods=1).median()
    return result


def timeline(clip: Clip) -> pd.DataFrame:
    """One row per frame: time, place, who attacks right, and whether play is on."""
    result = play_position(clip)
    speed = smoothed_speed(clip).groupby("frame").speed_mps.median()
    window = max(1, round(3 * clip.meta.fps))
    pace = result.frame.map(speed).rolling(window, center=True, min_periods=1).mean()
    result["active"] = (pace >= ACTIVE_MPS).to_numpy()
    result["t"] = (clip.meta.video_start_s or 0) + result.frame / clip.meta.fps
    result["duration"] = 1 / clip.meta.fps
    result["home_sign"] = {"right": 1, "left": -1}.get(clip.meta.home_attacks, 0)
    return result


def territory(line: pd.DataFrame, length: float) -> dict:
    """Seconds of play in each zone, seen from the attacking team."""
    playing = line.loc[line.active & line.home_sign.ne(0)]
    result = {}
    for team, side in zip(TEAMS, (1, -1)):
        depth = length / 2 - playing.x * playing.home_sign * side
        total = playing.duration.sum()
        result[team] = {
            "opposition_half_s": float(playing.duration[depth < length / 2].sum()),
            "opposition_22_s": float(playing.duration[depth < RUGBY_22].sum()),
            "opposition_half_share": (
                float(playing.duration[depth < length / 2].sum() / total)
                if total
                else None
            ),
        }
    return result


def entries_22(line: pd.DataFrame, length: float, events=None) -> pd.DataFrame:
    """Visits of play to each 22, with the points scored during them.

    A visit counts for the team attacking that goal line, whoever has the ball.
    It lasts until play is seen elsewhere for a few seconds: a close-up in the
    middle does not end it, nor does the wait between a try and its conversion.
    """
    events = pd.DataFrame(columns=["t", "team", "type"]) if events is None else events
    known = line.loc[line.home_sign.ne(0)].sort_values("t")
    rows = []
    for team, side in zip(TEAMS, (1, -1)):
        depth = length / 2 - known.x * known.home_sign * side
        elsewhere = known.duration.where(depth >= RUGBY_22, 0).cumsum()
        inside = known.assign(elsewhere=elsewhere).loc[depth < RUGBY_22]
        if inside.empty:
            continue
        own = events.loc[events.team.eq(team)]
        waits = _kick_waits(own)
        credited = _credited_times(own)
        waiting = np.any([inside.t.between(*wait) for wait in waits], axis=0)
        left = inside.elsewhere.diff() > ENTRY_GAP_S
        lost = inside.t.diff() > UNSEEN_GAP_S
        visit = ((left | lost) & ~waiting).cumsum()
        for _, part in inside.groupby(visit):
            if part.duration.sum() < ENTRY_MIN_S or not part.active.any():
                continue
            start, end = part.t.iloc[0], part.t.iloc[-1]
            rows.append([team, start, end, part.duration.sum(), 0])
        for t, kind in zip(credited, own.type):
            # The latest visit begun by then: two close ones must not share a try.
            begun = [r for r in rows if r[0] == team and r[1] - 3 <= t]
            if begun and t <= begun[-1][2] + SCORE_WINDOW_S:
                begun[-1][4] += POINTS.get(kind, 0)
    result = pd.DataFrame(rows, columns=["team", "start_s", "end_s", "seen_s", "points"])
    return result.sort_values("start_s").reset_index(drop=True)


def load_visits(path: Path) -> pd.DataFrame:
    """Visits watched by a person: t (any moment in it), possession, note.

    `possession` is home, away or empty when it cannot be told.
    """
    visits = pd.read_csv(path)
    missing = {"t", "possession", "note"} - set(visits.columns)
    if missing:
        raise ValueError(f"visits file lacks columns: {', '.join(sorted(missing))}")
    unknown = set(visits.possession.dropna()) - set(TEAMS)
    if unknown:
        raise ValueError(f"unknown team: {', '.join(sorted(map(str, unknown)))}")
    return visits


def mark_possession(entries: pd.DataFrame, phases=None, visits=None) -> pd.DataFrame:
    """Say whether the attacking team is known to have had the ball.

    True when it scored, threw in or put in during the visit, or when someone
    who watched it says so. False when they saw the other team with the ball
    and nothing contradicts them. None when nothing tells.
    """
    result = entries.copy()
    result["ball"], result["note"] = None, None
    for i, entry in entries.iterrows():
        ball, note = True if entry.points else None, None
        if phases is not None:
            during = phases.start_s.between(entry.start_s - PHASE_LEAD_S, entry.end_s)
            if (during & phases.team.eq(entry.team)).any():
                ball = True
        if visits is not None:
            for seen in visits.loc[visits.t.between(entry.start_s, entry.end_s)].itertuples():
                note = seen.note if isinstance(seen.note, str) else None
                if seen.possession == entry.team:
                    ball = True
                elif seen.possession in TEAMS and ball is None:
                    ball = False
        result.at[i, "ball"], result.at[i, "note"] = ball, note
    return result


def _credited_times(events):
    """When each event counts: a conversion counts at the time of its try."""
    times = events.t.astype(float).copy()
    tries = events.t[events.type.eq("try")]
    for index, t in events.t[events.type.eq("conversion")].items():
        before = tries[(tries < t) & (tries >= t - KICK_WAIT_S)]
        if len(before):
            times[index] = before.max()
    return times


def _kick_waits(events):
    """Spans from each try to its conversion, or to the last moment for one."""
    waits = [(np.inf, np.inf)]
    kicks = events.t[events.type.eq("conversion")]
    for t in events.t[events.type.eq("try")]:
        after = kicks[(kicks > t) & (kicks <= t + KICK_WAIT_S)]
        waits.append((t, (after.iloc[0] if len(after) else t + 60) + 10))
    return waits


def running(clips) -> dict:
    """Distance per player-minute, fast running and top speed, per team."""
    result = {}
    parts = {team: [] for team in TEAMS}
    for clip in clips:
        roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
        speed = smoothed_speed(clip).dropna()
        speed["role"] = speed.track_id.map(roles)
        speed["duration"] = 1 / clip.meta.fps
        speed["run"] = _runs(speed, clip.meta.fps)
        for team in TEAMS:
            parts[team].append(speed.loc[speed.role.eq(team)])
    for team, tables in parts.items():
        minutes = sum(p.duration.sum() for p in tables) / 60
        if not minutes:
            continue
        metres = sum(
            (p.speed_mps * p.duration)[p.speed_mps >= STILL_MPS].sum() for p in tables
        )
        fast = sum(
            (p.speed_mps * p.duration)[p.speed_mps >= HIGH_SPEED_MPS].sum()
            for p in tables
        )
        peaks = np.concatenate([p.groupby("run").speed_mps.max() for p in tables])
        result[team] = {
            "player_minutes_measured": float(minutes),
            "metres_per_player_minute": float(metres / minutes),
            "high_speed_metres_per_player_minute": float(fast / minutes),
            "sprints": int(((peaks >= SPRINT_MPS) & (peaks <= FASTEST_MPS)).sum()),
        }
    return result


def _runs(speed, fps):
    """Number of each uninterrupted stretch above high speed, lasting 1 s or more."""
    fast = speed.speed_mps.ge(HIGH_SPEED_MPS)
    speed = speed.sort_values(["track_id", "frame"])
    fast = fast.loc[speed.index]
    new = (
        fast.ne(fast.shift())
        | speed.track_id.ne(speed.track_id.shift())
        | speed.frame.diff().ne(1)
    )
    number = new.cumsum()
    long = number.map(number.value_counts()) >= round(fps)
    return number.where(fast & long)


def shape(clips) -> dict:
    """Median width and depth of the visible players of each team during play."""
    values = {team: [] for team in TEAMS}
    for clip in clips:
        line = timeline(clip)
        active = set(line.frame[line.active])
        people = clip.frames.loc[clip.frames.frame.isin(active)]
        for team in TEAMS:
            groups = people.loc[people.role.eq(team)].groupby("frame")
            size = groups.size()
            spread = groups[["x", "y"]].quantile(0.95) - groups[["x", "y"]].quantile(0.05)
            values[team].append(spread.loc[size >= MIN_VISIBLE])
    result = {}
    for team, tables in values.items():
        table = pd.concat(tables) if tables else pd.DataFrame()
        if len(table):
            result[team] = {
                "depth_m": float(table.x.median()),
                "width_m": float(table.y.median()),
            }
    return result


def load_phases(path: Path) -> pd.DataFrame:
    """Hand-dated set pieces: start_s, end_s, type and team (may be empty).

    An optional `outcome` column holds one of SCRUM_OUTCOMES for a scrum, seen
    from the team that puts the ball in.
    """
    phases = pd.read_csv(path)
    missing = {"start_s", "end_s", "type", "team"} - set(phases.columns)
    if missing:
        raise ValueError(f"phases file lacks columns: {', '.join(sorted(missing))}")
    if "outcome" in phases:
        unknown = set(phases.outcome.dropna()) - set(SCRUM_OUTCOMES)
        if unknown:
            raise ValueError(f"unknown outcome: {', '.join(sorted(map(str, unknown)))}")
    return phases


def scrum_results(phases: pd.DataFrame) -> dict:
    """Scrums won by the team putting in; a reset is played again, so it is not a result."""
    result = {}
    for team in TEAMS:
        scrums = phases.loc[phases.type.eq("scrum") & phases.team.eq(team)]
        n = {name: int(scrums.outcome.eq(name).sum()) for name in SCRUM_OUTCOMES}
        won = n["won"] + n["penalty_won"]
        result[team] = {
            "completed": won + n["lost"] + n["penalty_lost"],
            "won": won,
            "penalties_won": n["penalty_won"],
            "penalties_conceded": n["penalty_lost"],
            "resets": n["reset"],
            "unknown": int(scrums.outcome.isna().sum()),
        }
    return result


def locate_phases(line, phases, width: float) -> pd.DataFrame:
    """Place of each hand-dated set piece, when its moment was filmed wide.

    A lineout stands 5 to 15 m from touch: found elsewhere, it stays unplaced.
    """
    result = phases.copy()
    for i, phase in phases.iterrows():
        seen = line.loc[line.t.between(phase.start_s, phase.end_s)]
        result.loc[i, ["x", "y"]] = seen[["x", "y"]].median() if len(seen) else np.nan
        result.loc[i, "home_sign"] = seen.home_sign.iloc[0] if len(seen) else np.nan
    wrong = result.type.eq("lineout") & (result.y.abs() < width / 2 - LINEOUT_REACH_M)
    result.loc[wrong, ["x", "y"]] = np.nan
    return result


def outline(line: pd.DataFrame, step_s: float = 5.0) -> list[dict]:
    """Where play is every few seconds, with home always attacking right."""
    known = line.loc[line.home_sign.ne(0)]
    slots = known.groupby((known.t // step_s).astype(int))
    return [
        {
            "t": float(slot * step_s),
            "x": round(float((part.x * part.home_sign).median()), 1),
            "y": round(float((part.y * part.home_sign).median()), 1),
            "active": bool(part.active.mean() >= 0.5),
        }
        for slot, part in slots
    ]


def match_summary(
    folders, events=None, phases=None, half_time_s=None, visits=None
) -> dict:
    """Everything above for the clips in `folders`, as plain JSON values."""
    clips = [load_clip(Path(folder)) for folder in folders]
    if not clips:
        raise ValueError("No clip to summarise")
    length = clips[0].meta.pitch_length
    line = pd.concat([timeline(clip) for clip in clips]).sort_values("t")
    entries = mark_possession(entries_22(line, length, events), phases, visits)
    halves = {"match": line}
    if half_time_s is not None:
        halves["first_half"] = line.loc[line.t < half_time_s]
        halves["second_half"] = line.loc[line.t >= half_time_s]
    meta = clips[0].meta
    result = {
        "teams": {"home": meta.home.name, "away": meta.away.name},
        "pitch": {
            "length": length,
            "width": meta.pitch_width,
            "in_goal": meta.in_goal,
        },
        "half_time_s": half_time_s,
        "events": [] if events is None else events.to_dict("records"),
        "outline": outline(line),
        "filmed_s": float(line.duration.sum()),
        "in_play_s": float(line.duration[line.active].sum()),
        "territory": {name: territory(part, length) for name, part in halves.items()},
        "entries_22": {
            team: {
                "count": int(entries.team.eq(team).sum()),
                "points": int(entries.points[entries.team.eq(team)].sum()),
                "with_ball": int(entries.ball[entries.team.eq(team)].eq(True).sum()),
            }
            for team in TEAMS
        },
        "entries": entries.to_dict("records"),
        "running": running(clips),
        "shape": shape(clips),
    }
    if phases is not None:
        placed = locate_phases(line, phases, meta.pitch_width)
        result["phases"] = placed.astype(object).where(placed.notna(), None).to_dict("records")
        if "outcome" in phases:
            result["scrums"] = scrum_results(phases)
    return result
