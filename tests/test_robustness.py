import numpy as np
import pandas as pd
import pytest

from step_out_or_hold.opportunities import situations
from step_out_or_hold.robustness import GROUPS, robustness


def _random_pairs(n_events=900, n_matches=6, seed=0):
    """Two defenders per pass, random positions, arrival times and exits."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_events):
        m = e % n_matches
        flight = rng.uniform(0.5, 2.5)
        reception = 100 + int(round(10 * flight))
        tx, ty = rng.uniform(-50, 50), rng.uniform(-34, 34)
        common = dict(match_id=m, event_id=e, defending_team_id=m % 3, attacking_team_id=(m + 1) % 3,
                      target_x=tx, target_y=ty, passer_x=tx - rng.uniform(5, 30), passer_y=rng.uniform(-34, 34),
                      receiver_x=tx + rng.normal(), receiver_y=ty + rng.normal(),
                      receiver_vx=rng.normal(0, 2), receiver_vy=rng.normal(0, 2),
                      receiver_detected=rng.random() < 0.8, release_frame=100, reception_frame=reception,
                      possession_end_frame=reception + 10, flight_time=flight, first_time=False,
                      attacking_side="left_to_right", channel_start=rng.choice(["wide_left", "center"]),
                      third_start=rng.choice(["defensive_third", "middle_third", "attacking_third"]),
                      pass_direction_received=rng.choice(["forward", "backward"]),
                      team_in_possession_phase_type=rng.choice(["build_up", "create", "finish"]),
                      game_state=rng.choice(["winning", "drawing", "losing"]), minute_start=int(rng.integers(90)))
        for d in (1, 2):
            exits = rng.random() < 0.5
            start = int(rng.integers(0, 20)) if exits else None
            rows.append(dict(common, defender_id=10 * d, x=0.0, y=0.0, vx=0.0, vy=0.0,
                             detected=rng.random() < 0.9, exits=exits,
                             exit_start_frame=100 + start if exits else np.nan,
                             exit_type=rng.choice(["pressure", "pressing", "recovery_press", "counter_press"])
                             if exits else None,
                             exits_in_flight=exits and 100 + start <= reception,
                             arrival_time=rng.uniform(0.5, 3.5), distance_to_target=rng.uniform(2, 25)))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data():
    pairs = _random_pairs()
    rng = np.random.default_rng(1)
    events = pairs.drop_duplicates("event_id")[["match_id", "event_id"]]
    outcomes = events.assign(outcome=rng.choice(["loses ball", "forward", "back or sideways"], len(events)),
                             metres_gained=rng.normal(5, 10, len(events)))
    return pairs, outcomes, robustness(pairs, outcomes, n_boot=3)


def _n(R, variant):
    r = R[R.variant == variant].iloc[0]
    return r.n_step_out, r.n_hold


def test_every_variant_outcome_and_group(data):
    *_, R = data
    assert list(R.variant.unique()) == [
        "base", "A threshold in metres", "B running exits count", "C mixed as step out", "D all exit types",
        "E detected", "E extrapolated", "E detected - extrapolated", "G threshold relative to the ball (post hoc)"]
    for _, g in R.groupby("variant", sort=False):
        assert list(g.group) == GROUPS * 3
        assert list(g.outcome.unique()) == ["loses ball", "forward", "metres"]


def test_each_variant_changes_its_rule(data):
    pairs, _, R = data
    S = situations(pairs)
    step, hold = _n(R, "base")
    assert _n(R, "C mixed as step out") == (step + (S.group == "mixed").sum(), hold)
    assert _n(R, "B running exits count")[0] >= step
    assert _n(R, "D all exit types")[0] >= step
    assert _n(R, "A threshold in metres") != (step, hold)
    assert _n(R, "G threshold relative to the ball (post hoc)") != (step, hold)


def test_detected_and_extrapolated_split_the_comparison(data):
    *_, R = data
    a, b, total = _n(R, "E detected"), _n(R, "E extrapolated"), _n(R, "E detected - extrapolated")
    assert (a[0] + b[0], a[1] + b[1]) == total == _n(R, "base")
    E = R[R.variant.str.startswith("E")].set_index(["variant", "outcome", "group"]).estimate
    diff = E["E detected"] - E["E extrapolated"]
    np.testing.assert_allclose(E["E detected - extrapolated"], diff)
