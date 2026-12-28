import numpy as np
import pandas as pd
import pytest

from pitch_replay.match_stats import (
    entries_22, load_phases, load_visits, locate_phases, mark_possession, match_summary,
    scrum_results, territory,
)
from pitch_replay.web import write_report
from pitch_replay.tracking import FRAME_COLUMNS, Clip, MatchMeta, Segment, TeamMeta, save_clip

FPS = 6.0


def line(times, x, sign=1):
    return pd.DataFrame(
        {"t": times, "x": x, "y": 0.0, "active": True, "duration": 1.0, "home_sign": sign}
    )


def test_visits_merge_short_absences_and_take_the_points():
    times = np.arange(0.0, 200.0)
    x = np.zeros(200)
    x[20:30] = 35  # home attacks right: opposition 22 starts at x = 28
    x[35:40] = 40  # back 5 s later
    x[100:110] = -40
    events = pd.DataFrame(
        {"t": [45.0, 100.0, 105.0], "team": ["home", "home", "home"],
         "type": ["try", "conversion", "penalty_goal"]}
    )
    found = entries_22(line(times, x), 100.0, events)
    assert found.team.tolist() == ["home", "away"]
    assert found.points.tolist() == [7, 0]


def test_a_close_up_or_a_conversion_does_not_start_a_new_visit():
    times = np.r_[np.arange(0.0, 10), np.arange(30.0, 40), np.arange(70.0, 80), np.arange(200.0, 210)]
    events = pd.DataFrame({"t": [38.0, 85.0], "team": "home", "type": ["try", "conversion"]})
    found = entries_22(line(times, 40.0), 100.0, events)
    assert found.start_s.tolist() == [0.0, 200.0]
    assert found.points.tolist() == [7, 0]


def test_a_try_counts_in_one_of_two_close_visits():
    times = np.arange(0.0, 60.0)
    x = np.zeros(60)
    x[10:20] = x[28:40] = 40
    events = pd.DataFrame({"t": [30.0], "team": "home", "type": ["try"]})
    assert entries_22(line(times, x), 100.0, events).points.tolist() == [0, 5]


def test_a_lineout_in_midfield_is_not_placed():
    phases = pd.DataFrame({"start_s": [0, 0], "end_s": [5, 5], "type": ["lineout", "scrum"]})
    placed = locate_phases(line(np.arange(5.0), 10.0), phases, 70.0)
    assert np.isnan(placed.x[0]) and placed.x[1] == 10


def test_territory_follows_the_direction_of_attack():
    table = pd.concat([line([0, 1, 2], 10.0), line([3], 10.0, sign=-1)])
    result = territory(table, 100.0)
    assert result["home"]["opposition_half_share"] == pytest.approx(0.75)
    assert result["away"]["opposition_half_share"] == pytest.approx(0.25)


def test_summary_measures_running_from_saved_clips(tmp_path):
    n, rows = 60, []
    for player in range(20):
        role = "home" if player < 10 else "away"
        speed = 3.0 if role == "home" else 6.0
        for f in range(n):
            rows.append(
                (f, f / FPS, player + 1, role, speed * f / FPS, player * 2.0 - 20, True, 1.0)
            )
    meta = MatchMeta(
        FPS, TeamMeta("A", "#112233"), TeamMeta("B", "#DDEEFF"), "test", n,
        [Segment(0, n - 1, True, None)], 100.0, 70.0, video_start_s=30.0,
        home_attacks="right", sport="rugby", in_goal=10.0,
    )
    save_clip(Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS)), tmp_path / "clip")
    phases = pd.DataFrame({"start_s": [31, 500], "end_s": [33, 510], "type": "scrum", "team": "home"})
    result = match_summary([tmp_path / "clip"], phases=phases)
    assert result["filmed_s"] == pytest.approx(10.0)
    assert result["running"]["home"]["metres_per_player_minute"] == pytest.approx(180, rel=0.01)
    assert result["running"]["home"]["high_speed_metres_per_player_minute"] == 0
    assert result["running"]["away"]["high_speed_metres_per_player_minute"] == pytest.approx(360, rel=0.01)
    assert [o["t"] for o in result["outline"]] == [30.0, 35.0]
    result["teams"]["home"] = "</script>A"
    page = write_report(result, tmp_path / "site" / "report.html", intro="Test", lang="fr")
    text = page.read_text()
    assert "window.REPORT=" in text and "</script>A" not in text
    assert result["phases"][0]["x"] is not None and result["phases"][1]["x"] is None


def test_scrums_count_penalties_and_leave_resets_out(tmp_path):
    file = tmp_path / "phases.csv"
    rows = ["home,won", "home,penalty_won", "home,penalty_lost", "home,reset", "home,", "away,lost"]
    file.write_text("start_s,end_s,type,team,outcome\n" + "".join(f"0,5,scrum,{r}\n" for r in rows))
    result = scrum_results(load_phases(file))
    assert result["home"] == {
        "completed": 3, "won": 2, "penalties_won": 1, "penalties_conceded": 1, "resets": 1, "unknown": 1,
    }
    assert result["away"]["completed"] == 1 and result["away"]["won"] == 0
    file.write_text("start_s,end_s,type,team,outcome\n0,5,scrum,home,maybe\n")
    with pytest.raises(ValueError, match="maybe"):
        load_phases(file)


def test_the_ball_is_confirmed_by_points_set_pieces_or_a_witness(tmp_path):
    entries = pd.DataFrame(
        {"team": "home", "start_s": [0, 100, 200, 300, 400], "end_s": [50, 150, 250, 350, 450],
         "points": [7, 0, 0, 0, 0]}
    )
    phases = pd.DataFrame({"start_s": [97, 210], "team": ["home", "away"]})
    file = tmp_path / "visits.csv"
    file.write_text("t,possession,note\n120,away,\n310,away,kick\n410,,unclear\n")
    found = mark_possession(entries, phases, load_visits(file))
    assert found.ball.tolist() == [True, True, None, False, None]
    assert found.note.tolist() == [None, None, None, "kick", "unclear"]
    file.write_text("t,possession,note\n120,both,\n")
    with pytest.raises(ValueError, match="both"):
        load_visits(file)
