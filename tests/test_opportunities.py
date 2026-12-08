"""Tests for exit opportunities: one row per defender and completed pass, at the release.

A synthetic match with one pass: the passer (10) releases at frame 5, the receiver (11)
controls at frame 15. Defender 21 starts a pressing engagement at frame 10, mid-flight.
Defender 22 does nothing. Goalkeeper 20 is never a candidate.
"""
import numpy as np
import pandas as pd
import pytest

from step_out_or_hold.arrival import arrival_time
from step_out_or_hold.data import Match
from step_out_or_hold.opportunities import exit_opportunities

A, D = 1, 2   # team ids


def _match():
    meta = {"players": [
        {"id": 10, "team_id": A, "player_role": {"acronym": "CM"}},
        {"id": 11, "team_id": A, "player_role": {"acronym": "LW"}},
        {"id": 20, "team_id": D, "player_role": {"acronym": "GK"}},
        {"id": 21, "team_id": D, "player_role": {"acronym": "RB"}},
        {"id": 22, "team_id": D, "player_role": {"acronym": "CB"}},
    ]}
    frames = np.arange(0, 21)
    ball = pd.DataFrame({"frame": frames, "period": pd.array([1] * 21, dtype="Int64"),
                         "x": 0.0, "y": 0.0, "z": 0.0, "is_detected": pd.array([True] * 21, dtype="boolean")})
    rows = []
    for f in frames:
        rows += [(f, 1, 10, 0.0, 0.0, True),            # passer, standing
                 (f, 1, 11, 10.0 + 0.1 * f, 5.0, True),  # receiver, 1 m/s along x
                 (f, 1, 20, -40.0, 0.0, True),           # goalkeeper
                 (f, 1, 21, 15.0 - 0.2 * f, 8.0, True),  # defender towards the receiver, 2 m/s
                 (f, 1, 22, 25.0, -10.0, f != 5)]        # defender, standing, not detected at the release
    players = pd.DataFrame(rows, columns=["frame", "period", "player_id", "x", "y", "is_detected"])
    players["period"] = players.period.astype("Int64")
    ctx = dict(attacking_side="left_to_right", channel_start="wide_left", third_start="middle_third",
               pass_direction_received="forward", team_in_possession_phase_type="create", game_state="drawing",
               minute_start=12, player_position=None, period=1, frame_physical_start=np.nan,
               associated_player_possession_event_id=np.nan, event_subtype=None, pass_direction="forward")
    events = pd.DataFrame([
        {**ctx, "event_id": "p1", "event_type": "player_possession", "player_id": 10, "team_id": A,
         "frame_start": 0, "frame_end": 5, "end_type": "pass", "pass_outcome": "successful",
         "game_interruption_before": np.nan, "player_position": "CM"},
        {**ctx, "event_id": "p2", "event_type": "player_possession", "player_id": 11, "team_id": A,
         "frame_start": 15, "frame_end": 18, "end_type": "pass", "pass_outcome": "successful",
         "game_interruption_before": np.nan, "player_position": "LW"},
        {**ctx, "event_id": "e1", "event_type": "on_ball_engagement", "event_subtype": "pressing",
         "player_id": 21, "team_id": D, "frame_start": 10, "frame_end": 17, "frame_physical_start": 9,
         "associated_player_possession_event_id": "p2", "end_type": None, "pass_outcome": None,
         "game_interruption_before": np.nan},
    ])
    return Match(1, meta, players, ball, events)


@pytest.fixture(scope="module")
def pairs():
    return exit_opportunities(_match())


def test_one_row_per_outfield_defender(pairs):
    assert sorted(pairs.defender_id) == [21, 22]
    assert (pairs.event_id == "p2").all() and (pairs.attacking_team_id == A).all()


def test_snapshot_at_release_and_target_at_reception(pairs):
    r = pairs.set_index("defender_id").loc[21]
    assert (r.release_frame, r.reception_frame, r.flight_time) == (5, 15, 1.0)
    assert (r.x, r.y) == (14.0, 8.0)
    assert r.vx == pytest.approx(-2.0) and r.vy == pytest.approx(0.0)
    assert (r.target_x, r.target_y) == (11.5, 5.0)
    assert (r.passer_x, r.passer_y) == (0.0, 0.0)
    assert r.receiver_x == pytest.approx(10.5) and r.receiver_vx == pytest.approx(1.0)
    assert r.arrival_time == pytest.approx(arrival_time((14.0, 8.0), (-2.0, 0.0), (11.5, 5.0)))
    assert r.distance_to_target == pytest.approx(np.hypot(2.5, 3.0))


def test_exit_in_flight_comes_from_the_engagement(pairs):
    p = pairs.set_index("defender_id")
    assert p.loc[21, "exits"] and p.loc[21, "exits_in_flight"]
    assert (p.loc[21, "exit_type"], p.loc[21, "exit_start_frame"]) == ("pressing", 10)
    assert not p.loc[22, "exits"] and not p.loc[22, "exits_in_flight"] and pd.isna(p.loc[22, "exit_type"])


def test_detection_and_context_are_kept(pairs):
    p = pairs.set_index("defender_id")
    assert p.loc[21, "detected"] and not p.loc[22, "detected"]
    assert p.loc[21, "channel_start"] == "wide_left" and p.loc[21, "game_state"] == "drawing"


# --- situations ---------------------------------------------------------------------

from step_out_or_hold.opportunities import calibrate_threshold, situations  # noqa: E402


def _pair(event, defender, arrival, exit_type=None, start=None, detected=True):
    exits = exit_type is not None
    return dict(match_id=1, event_id=event, defender_id=defender, defending_team_id=2, attacking_team_id=1,
                x=0.0, y=0.0, vx=0.0, vy=0.0, detected=detected, target_x=10.0, target_y=25.0,
                passer_x=0.0, passer_y=20.0, receiver_x=9.0, receiver_y=25.0, receiver_vx=-2.0, receiver_vy=0.0,
                receiver_detected=True, release_frame=100, reception_frame=113, possession_end_frame=120,
                flight_time=1.3, first_time=False, exits=exits, exit_start_frame=100 + start if exits else np.nan,
                exit_type=exit_type, exits_in_flight=exits and start <= 13, arrival_time=arrival,
                distance_to_target=8.0, attacking_side="left_to_right", channel_start="wide_right",
                third_start="middle_third", pass_direction_received="forward",
                team_in_possession_phase_type="build_up", game_state="winning", minute_start=30)


def _pairs():
    return pd.DataFrame([
        _pair("step", 1, 1.5, "pressing", 5), _pair("step", 2, 1.9),
        _pair("hold", 1, 1.2), _pair("hold", 2, 2.0),
        _pair("mixed", 1, 1.4, "pressure", 6), _pair("mixed", 2, 1.8, "recovery_press", 7),
        _pair("running", 1, 1.0, "pressing", 2),
        _pair("above", 1, 1.7), _pair("above", 2, 3.0, "pressing", 6),
        _pair("nobody", 1, 3.5), _pair("nobody", 2, 4.0),
    ])


def test_groups_follow_the_rules():
    S = situations(_pairs(), threshold=2.18).set_index("event_id")
    assert S.group.to_dict() == {"above": "excluded", "hold": "hold", "mixed": "mixed",
                                 "running": "excluded", "step": "step out"}   # "nobody": no candidate


def test_confounders_and_types():
    s = situations(_pairs(), threshold=2.18).set_index("event_id").loc["hold"]
    assert (s.n_could, s.fastest_arrival_time) == (2, 1.2)
    assert s.depth == 10.0 and s.distance_from_centre == 25.0
    assert s.pass_length == pytest.approx(np.hypot(10, 5))
    assert s.receiver_towards_goal == -2.0 and s.receiver_type == "retreating"
    assert s.corridor == "wide" and s.build_up and s.defending_game_state == "behind"


def test_threshold_is_the_90th_percentile_of_exits_in_flight():
    P = pd.DataFrame([_pair(f"e{i}", 1, 0.1 * i, "pressing", 5) for i in range(1, 11)]
                     + [_pair("late", 1, 9.0, "pressing", 20), _pair("other", 1, 9.0, "recovery_press", 5)])
    assert calibrate_threshold(P) == pytest.approx(np.quantile(0.1 * np.arange(1, 11), 0.9))
