import json

import numpy as np
import pandas as pd
import pytest

from pitch_replay import rugby, stats
from pitch_replay.cli import main
from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.sports import DEFAULT_PITCHES, markings
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import (
    Clip,
    MatchMeta,
    TeamMeta,
    TrackingFormatError,
    load_clip,
    save_clip,
)

FPS = 10
PITCH = DEFAULT_PITCHES["rugby"]


def clip(ball, players=(), attacks="right", **meta):
    """`ball` is one (x, y) or None per frame; players are (id, role, path)."""
    rows = []
    tracks = [(99, "ball", ball), *players]
    for track, role, path in tracks:
        path = [path] * len(ball) if isinstance(path, tuple) else path
        for f, point in enumerate(path):
            if point is not None:
                rows.append((f, f / FPS, track, role, *map(float, point), True, 1.0))
    columns = ["frame", "t", "track_id", "role", "x", "y", "observed", "confidence"]
    return Clip(
        MatchMeta(
            FPS,
            TeamMeta("A", "#E63946"),
            TeamMeta("B", "#2A6FDB"),
            "test",
            len(ball),
            [],
            PITCH.length,
            PITCH.width,
            home_attacks=attacks,
            sport="rugby",
            in_goal=PITCH.in_goal,
            **meta,
        ),
        pd.DataFrame(rows, columns=columns),
    )


def test_markings_follow_law_one():
    m = markings(PITCH)
    verticals = {p[0][0] for p in m.solid if len(p) == 2 and p[0][0] == p[1][0]}
    assert verticals == {-50, -28, 0, 28, 50}
    assert {p[0][0] for p in m.dashed if p[0][0] == p[1][0]} == {-45, -10, 10, 45}
    dashes = [p for p in m.solid if len(p) == 2 and p[0][1] == p[1][1] != 0]
    assert {p[0][1] for p in dashes} == {-30, -20, 20, 30}
    assert {p[1][0] - p[0][0] for p in dashes} == {5}
    assert {p[0][0] for p in dashes} == {-45, -30.5, -12.5, -2.5, 7.5, 25.5, 40}
    assert max(x for x, _ in m.solid[0]) == 60
    ys = [y for x, y in m.posts if x == 50]
    assert max(ys) - min(ys) == pytest.approx(5.6)


def test_metadata_round_trip_and_old_files_stay_football(tmp_path):
    save_clip(synthetic_clip(0.2, sport="rugby"), tmp_path)
    assert load_clip(tmp_path).meta.pitch == PITCH
    data = json.loads((tmp_path / "match.json").read_text())
    del data["sport"], data["in_goal"]
    (tmp_path / "match.json").write_text(json.dumps(data))
    assert load_clip(tmp_path).meta.sport == "football"
    for change in ({"sport": "chess"}, {"in_goal": -1}):
        (tmp_path / "match.json").write_text(json.dumps({**data, **change}))
        with pytest.raises(TrackingFormatError):
            load_clip(tmp_path)


def test_demo_clip_is_a_plausible_fifteen_a_side_phase():
    c = synthetic_clip(sport="rugby")
    counts = c.at(0).role.value_counts().to_dict()
    assert counts == {"home": 15, "away": 15, "referee": 1, "ball": 1}
    assert stats.track_kinematics(c).speed_mps.max() < 9.5
    assert stats.pass_count(c) == {"home": 3, "away": 2}
    result = stats.summary(c)["rugby"]
    assert result["home"]["entries_22_difference"] == 1
    assert result["away"]["entries_22_difference"] == -1
    assert result["home"]["phases"] == 1 and result["home"]["gain_line_rate"] == 1
    assert result["home"]["metres_per_phase"] == pytest.approx(12, abs=1)
    assert result["home"]["metres_per_phase_by_ruck_zone"]["edge"] is not None
    assert result["home"]["turnovers_conceded"] == 1
    assert (
        result["away"]["rucks_won"] == 1 and result["away"]["turnovers_conceded"] == 0
    )
    json.dumps(stats.summary(c), allow_nan=False)


@pytest.mark.parametrize(
    "gain,to,kind",
    [
        (-3, "home", "pass"),
        (4, "home", "pass"),
        (9, "home", "unclear"),
        (25, "home", "kick"),
        (25, "away", "kick"),
        (2, "away", "turnover"),
    ],
)
@pytest.mark.parametrize("attacks,sign", [("right", 1), ("left", -1)])
def test_transfer_kinds(gain, to, kind, attacks, sign):
    a, b = (0, 0), (sign * gain, 12)
    c = clip([a] * 5 + [b] * 5, [(1, "home", a), (2, to, b)], attacks)
    moves = rugby.transfers(c)
    assert moves.kind.tolist() == [kind]
    assert moves.gain.iloc[0] == pytest.approx(gain)
    assert stats.pass_count(c)["home"] == (kind == "pass")


def test_momentary_nearest_player_is_not_a_holder():
    a = (0, 0)
    flicker = [(20, 20)] * 4 + [(0.1, 0)] + [(20, 20)] * 5
    c = clip([a] * 10, [(1, "home", (0.5, 0)), (2, "away", flicker)])
    assert rugby.spells(c).track_id.tolist() == [1]
    assert rugby.transfers(c).empty


def test_entries_need_a_real_exit_before_counting_again():
    xs = [20, 27.5, 28.2, 27.5, 28.2, 26, 29, 55]
    c = clip([(x, 0) for x in xs])
    assert rugby.cumulative_entries_22(c)[:, 0].tolist() == [0, 0, 1, 1, 1, 1, 2, 2]
    assert rugby.cumulative_entries_22(c)[-1, 1] == 0
    assert rugby.cumulative_entries_22(clip([(30, 0)] * 3))[-1].tolist() == [0, 0]


def test_territory_and_unknown_direction():
    ball = [(10, 0), (10, 0), None, (-10, 0), (10, 0)]
    share = rugby.cumulative_territory(clip(ball))
    assert share[-1].tolist() == [0.75, 0.25] and share[2].tolist() == [1, 0]
    unknown = clip(ball, attacks=None)
    assert rugby.cumulative_territory(unknown) is None
    summary = stats.summary(unknown)["rugby"]["home"]
    assert summary["entries_22"] is None and summary["territory_share"] is None


def contest(x, y):
    return [("home", (x - 1, y)), ("away", (x + 1.5, y)), ("away", (x + 1, y + 1))]


def test_ruck_needs_both_teams_and_survives_a_hidden_ball():
    ball = [(0, 0)] * 3 + [None] * 14 + [(0.3, 0)] * 3 + [(-8, 0)] * 5
    people = [(i, r, p) for i, (r, p) in enumerate(contest(0, 0), 1)]
    found = rugby.rucks(clip(ball, people))
    assert len(found) == 1 and found.seconds.iloc[0] == pytest.approx(1.9)
    alone = [p for p in people if p[1] == "away"]
    assert rugby.rucks(clip(ball, alone)).empty


def test_ruck_zones_are_lateral():
    assert [rugby.zone(y, 70) for y in (0, -7, 12, -19, 21, -34)] == [
        "middle",
        "middle",
        "edge",
        "edge",
        "wide",
        "wide",
    ]


def test_front_line_ignores_back_three_and_needs_ten_players():
    front = [(i, "away", (5.0, -30 + 5 * i)) for i in range(1, 13)]
    back = [(20 + i, "away", (40.0, y)) for i, y in enumerate((-20, 0, 20))]
    c = clip([(0, 0)], front + back)
    assert stats.defensive_line(c, 0, "away") == {"x": 5.0, "height_m": 45.0}
    assert stats.team_shape(c, 0, "away")["n"] == 15
    assert stats.defensive_line(clip([(0, 0)], front[:9]), 0, "away") is None


def test_grids_cover_the_in_goals():
    c = clip([(0, 0)], [(1, "home", (55, 0))])
    assert stats.heatmap(c, "home").shape == (70, 120)
    assert stats.heatmap(c, "home").sum() == 1


@pytest.mark.parametrize("compact", [False, True])
def test_hud_shows_rugby_stats(compact, monkeypatch):
    c = synthetic_clip(sport="rugby")
    renderer, texts = Renderer(c), []
    original = renderer._text
    monkeypatch.setattr(
        renderer, "_text", lambda *a, **k: (texts.append(a[1]), original(*a, **k))
    )
    opts = RenderOptions(width=960, height=540, compact_hud=compact)
    image = renderer.frame_image(240, opts)
    assert image.shape == (540, 960, 3)
    joined = " | ".join(texts)
    assert "…" not in joined and "1 / 0" in joined and "3 / 2" in joined
    assert "TERR" in joined
    x, _ = renderer.pitch_to_px(60, 0, opts)
    assert x < 960


def test_cli_demo_is_rugby_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "pitch_replay.cli.import_open_data", lambda *a, **k: pytest.fail("network")
    )
    assert main(["demo", "--no-view", "-o", str(tmp_path)]) == 0
    assert load_clip(tmp_path).meta.sport == "rugby"


def test_empty_rugby_clip():
    c = synthetic_clip(0, sport="rugby")
    assert stats.summary(c)["rugby"]["home"]["entries_22"] == 0
    assert np.isfinite(
        Renderer(c).frame_image(0, RenderOptions(width=320, height=180))
    ).all()
