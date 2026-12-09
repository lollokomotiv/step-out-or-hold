"""Tests for outcomes: how the receiver's possession ends, and metres gained by the attack.

Synthetic match, team 1 attacks left to right, team 2 right to left. The ball moves 1 m
per frame along x from frame 0, so metres gained = frames elapsed (sign by direction).

- r1 (team 1, frames 100-110): forward pass, the attack keeps the ball: measured to 5 s.
- r2 (team 1, frames 300-305): possession lost at 305, team 2 takes it at 309: measured to 305.
- r3 (team 2, frames 500-504): sideways pass; a stoppage at 520 ends the measure.
"""
import numpy as np
import pandas as pd
import pytest

from step_out_or_hold.data import Match
from step_out_or_hold.outcomes import outcome_class, outcomes


def _poss(eid, team, start, end, end_type, pass_outcome=None, pass_direction=None, side="left_to_right",
          interruption_after=None):
    return dict(event_id=eid, event_type="player_possession", team_id=team, frame_start=start, frame_end=end,
                end_type=end_type, pass_outcome=pass_outcome, pass_direction=pass_direction, attacking_side=side,
                game_interruption_after=interruption_after)


def _match():
    frames = np.arange(0, 700)
    ball = pd.DataFrame({"frame": frames, "period": pd.array([1] * 700, dtype="Int64"), "x": frames.astype(float),
                         "y": 0.0, "z": 0.0, "is_detected": pd.array([True] * 700, dtype="boolean")})
    events = pd.DataFrame([
        _poss("r1", 1, 100, 110, "pass", "successful", "forward"),
        _poss("n1", 1, 112, 180, "pass", "successful", "backward"),
        _poss("r2", 1, 300, 305, "possession_loss"),
        _poss("o2", 2, 309, 330, "pass", "successful", "forward", side="right_to_left"),
        _poss("r3", 2, 500, 504, "pass", "successful", "sideway_left", side="right_to_left"),
        _poss("n3", 2, 506, 520, "pass", "successful", "forward", side="right_to_left", interruption_after="out"),
    ])
    return Match(1, {"players": []}, pd.DataFrame(columns=["frame", "period", "player_id", "x", "y", "is_detected"]),
                 ball, events)


@pytest.fixture(scope="module")
def out():
    return outcomes(_match(), ["r1", "r2", "r3"]).set_index("event_id")


def test_outcome_classes():
    assert outcome_class("pass", "successful", "forward") == "forward"
    assert outcome_class("shot", None, None) == "forward"
    assert outcome_class("pass", "successful", "backward") == "back or sideways"
    assert outcome_class("pass", "unsuccessful", "forward") == "loses ball"
    assert outcome_class("pass", "offside", "forward") == "loses ball"
    assert outcome_class("possession_loss", None, None) == "loses ball"
    assert outcome_class("clearance", None, None) == "loses ball"
    assert outcome_class("foul_suffered", None, None) == "foul won"
    assert outcome_class("unknown", None, None) == "excluded"


def test_measured_for_five_seconds_when_nothing_happens(out):
    r = out.loc["r1"]
    assert (r.outcome, r.measure_end, r.seconds_measured, r.metres_gained) == ("forward", "5 s", 5.0, 50.0)


def test_measure_stops_at_the_loss(out):
    r = out.loc["r2"]
    assert (r.outcome, r.measure_end, r.metres_gained) == ("loses ball", "loss", 5.0)


def test_measure_stops_at_a_stoppage_and_follows_the_attacking_direction(out):
    r = out.loc["r3"]
    assert (r.outcome, r.measure_end, r.metres_gained) == ("back or sideways", "stoppage", -20.0)
    assert r.ball_detected_at_end
