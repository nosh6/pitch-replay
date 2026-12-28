import json

import pandas as pd
import pytest

from pitch_replay import events
from pitch_replay.cli import main
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip
from test_rugby import clip


def table(*rows):
    return pd.DataFrame(rows, columns=["t", "team", "type"])


def test_points_belong_to_the_entry_that_earned_them():
    # Home enters at 1 s, leaves at 3 s, enters again at 5 s and stays.
    xs = [20] * 10 + [35] * 20 + [0] * 20 + [40] * 10
    result = events.summary(
        clip([(x, 0) for x in xs]),
        table(
            (2.0, "home", "penalty_won"),
            (4.0, "home", "penalty_goal"),
            (5.5, "home", "try"),
            (60.0, "home", "conversion"),
        ),
    )["home"]
    assert result["entries_22"] == 2 and result["points"] == 10
    assert result["points_per_22_entry"] == 5
    assert result["try_rate_per_22_entry"] == 0.5
    assert result["positive_outcome_per_22_entry"] == 1


def test_long_range_kick_is_not_credited_to_an_old_entry():
    xs = [20] * 10 + [35] * 10 + [0] * 200
    result = events.summary(
        clip([(x, 0) for x in xs]), table((20.0, "home", "penalty_goal"))
    )
    assert result["home"]["points"] == 3
    assert result["home"]["points_per_22_entry"] == 0
    assert result["away"]["points_per_22_entry"] is None


def test_coded_entries_replace_tracking_and_need_no_direction():
    c = clip([(0, 0)] * 5, attacks=None)
    coded = table((1, "home", "entry_22"), (3, "home", "try"), (9, "away", "entry_22"))
    result = events.summary(c, coded)
    assert result["home"]["points_per_22_entry"] == 5
    assert result["away"]["points_per_22_entry"] == 0
    unknown = events.summary(c, coded.loc[coded.type == "try"])["home"]
    assert unknown["entries_22"] is None and unknown["points_per_22_entry"] is None


def test_action_rates():
    kinds = ["carry"] * 3 + ["dominant_carry"] + ["defender_beaten"] * 3
    kinds += [
        "clean_break",
        "lineout_won",
        "lineout_won",
        "lineout_won",
        "lineout_lost",
    ]
    rows = [(i, "away", kind) for i, kind in enumerate(kinds)]
    result = events.summary(clip([(0, 0)]), table(*rows))["away"]
    assert result["dominant_carry_rate"] == 0.25
    assert result["defenders_beaten_per_clean_break"] == 3
    assert result["lineout_success"] == 0.75


@pytest.mark.parametrize(
    "text,message",
    [
        ("", "invalid"),
        ("t,team\n1,home\n", "lacks columns: type"),
        ("t,team,type\n1,home,try\n-1,home,try\n", "line 3"),
        ("t,team,type\n1,blue,try\n", "home or away"),
        ("t,team,type\n1,home,\n", "type must be"),
    ],
)
def test_bad_files_are_explained(tmp_path, text, message):
    path = tmp_path / "e.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        events.load_events(path)


def test_cli(tmp_path, capsys):
    path = tmp_path / "e.csv"
    path.write_text("t, team, type\n7.0, home, penalty_won\n")
    save_clip(synthetic_clip(sport="rugby"), tmp_path / "r")
    assert main(["stats", str(tmp_path / "r"), "--events", str(path)]) == 0
    home = json.loads(capsys.readouterr().out)["events"]["home"]
    assert home["positive_outcome_per_22_entry"] == 1
    save_clip(synthetic_clip(0.2), tmp_path / "f")
    assert main(["stats", str(tmp_path / "f"), "--events", str(path)]) == 2
