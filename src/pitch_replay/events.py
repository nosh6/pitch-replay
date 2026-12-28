"""Optional hand-coded rugby events, for statistics positions cannot provide.

A CSV with columns `t` (seconds from the start of the clip), `team` (home or
away: the team that does the thing) and `type`, one of EVENT_TYPES.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import rugby
from .tracking import Clip

POINTS = {
    "try": 5,
    "penalty_try": 7,
    "conversion": 2,
    "penalty_goal": 3,
    "drop_goal": 3,
}
EVENT_TYPES = (
    *POINTS,
    "entry_22",
    "penalty_won",
    "carry",
    "dominant_carry",
    "clean_break",
    "defender_beaten",
    "lineout_won",
    "lineout_lost",
)
# Play often stops, or the ball leaves the shot, just before the whistle.
VISIT_GRACE_S = 10.0
# Longest wait between a penalty or a try and the kick at goal that follows it.
KICK_WAIT_S = 120.0


def load_events(path: Path) -> pd.DataFrame:
    try:
        events = pd.read_csv(path, skipinitialspace=True)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid events file {path}: {exc}") from exc
    missing = {"t", "team", "type"} - set(events.columns)
    if missing:
        raise ValueError(f"events file lacks columns: {', '.join(sorted(missing))}")
    events = events[["t", "team", "type"]].copy()
    events["t"] = pd.to_numeric(events.t, errors="coerce")
    for column in ("team", "type"):
        events[column] = events[column].astype("string").str.strip()
    checks = {
        "t must be nonnegative seconds": np.isfinite(events.t) & events.t.ge(0),
        "team must be home or away": events.team.isin(rugby.ROLES),
        "type must be one of " + ", ".join(EVENT_TYPES): events.type.isin(EVENT_TYPES),
    }
    for message, valid in checks.items():
        bad = np.flatnonzero(~valid.fillna(False).to_numpy(dtype=bool))
        if len(bad):
            # Line 1 is the header.
            raise ValueError(f"events file line {bad[0] + 2}: {message}")
    return events.sort_values("t", kind="stable").reset_index(drop=True)


def _visits(clip, events):
    """(team, start, end) seconds of each 22 entry; coded entries replace tracking."""
    coded = events.loc[events.type == "entry_22"]
    if len(coded):
        ends = [*coded.t.iloc[1:], np.inf]
        return list(zip(coded.team, coded.t, ends))
    spans = rugby.visits_22(clip)
    if spans is None:
        return None
    fps = clip.meta.fps
    return [
        (role, start / fps, np.inf if end is None else end / fps + VISIT_GRACE_S)
        for role, start, end in spans
    ]


def _credit(visits, events):
    """Index of the 22 entry each scoring event belongs to, or None."""
    result, last = [], {}
    for event in events.itertuples():
        source = {"conversion": "try", "penalty_goal": "penalty_won"}.get(event.type)
        cause = last.get((event.team, source))
        if cause is not None and event.t - cause[0] <= KICK_WAIT_S:
            # A kick at goal belongs to the entry that earned it.
            index = cause[1]
        else:
            index = next(
                (
                    i
                    for i in reversed(range(len(visits)))
                    if visits[i][0] == event.team
                    and visits[i][1] <= event.t <= visits[i][2]
                ),
                None,
            )
        last[event.team, event.type] = (event.t, index)
        result.append(index)
    return result


def summary(clip: Clip, events: pd.DataFrame) -> dict:
    """Per-team event statistics. Rates without a denominator are None."""

    def rate(a, b):
        return float(a / b) if b else None

    visits = _visits(clip, events)
    credit = pd.Series(_credit(visits or [], events), index=events.index, dtype="Int64")
    points = events.type.map(POINTS).fillna(0)
    result = {}
    for role in rugby.ROLES:
        mine = events.team == role
        count = events.loc[mine].type.value_counts()

        def n(name):
            return int(count.get(name, 0))

        entries = None if visits is None else sum(v[0] == role for v in visits)
        inside = mine & credit.notna()

        def outcomes(*types):
            return credit[inside & events.type.isin(types)].nunique()

        carries = n("carry") + n("dominant_carry")
        result[role] = {
            "points": int(points[mine].sum()),
            "entries_22": entries,
            "points_from_22_entries": int(points[inside].sum())
            if entries is not None
            else None,
            "points_per_22_entry": rate(points[inside].sum(), entries),
            "try_rate_per_22_entry": rate(outcomes("try", "penalty_try"), entries),
            "positive_outcome_per_22_entry": rate(
                outcomes("try", "penalty_try", "penalty_won"), entries
            ),
            "dominant_carry_rate": rate(n("dominant_carry"), carries),
            "clean_breaks": n("clean_break"),
            "defenders_beaten": n("defender_beaten"),
            "defenders_beaten_per_clean_break": rate(
                n("defender_beaten"), n("clean_break")
            ),
            "lineout_success": rate(
                n("lineout_won"), n("lineout_won") + n("lineout_lost")
            ),
        }
    return result
