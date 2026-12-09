import numpy as np
import pandas as pd
import pytest

from step_out_or_hold.estimate import CONTINUOUS, comparison_table, estimate_effects


def _table(n=6000, n_matches=12, seed=0, propensity_slope=1.0):
    """Synthetic comparison table with a known effect and one real confounder (depth).

    Deeper situations see more step outs and, by themselves, fewer metres gained, so the
    raw difference is biased. True effect on metres: +3 central, -1 wide.
    """
    rng = np.random.default_rng(seed)
    T = pd.DataFrame({c: rng.normal(size=n) for c in CONTINUOUS})
    T["match_id"] = rng.integers(n_matches, size=n)
    T["event_id"] = np.arange(n)
    T["defending_team_id"] = T.match_id % 4
    T["attacking_team_id"] = (T.match_id + 1) % 4
    T["pass_direction_received"] = rng.choice(["forward", "backward"], n)
    T["phase"] = rng.choice(["build_up", "create", "other"], n)
    T["defending_game_state"] = rng.choice(["ahead", "level", "behind"], n)
    T["receiver_type"] = rng.choice(["retreating", "static", "advancing"], n)
    T["corridor"] = rng.choice(["wide", "central"], n)
    T["build_up"] = T.phase == "build_up"
    t = rng.random(n) < 1 / (1 + np.exp(-propensity_slope * T.depth))
    T["group"] = np.where(t, "step out", "hold")
    effect = np.where(T.corridor == "wide", -1.0, 3.0)
    T["metres_gained"] = effect * t - 4 * T.depth + rng.normal(size=n)
    T["outcome"] = np.where(rng.random(n) < 0.2 + 0.1 * t, "loses ball", "forward")
    return T


def _split(T):
    situations = T.drop(columns=["outcome", "metres_gained"])
    return situations, T[["match_id", "event_id", "outcome", "metres_gained"]]


@pytest.fixture(scope="module")
def result():
    return estimate_effects(comparison_table(*_split(_table())), n_boot=50, seed=1)


def _row(result, outcome, group):
    E = result.effects
    return E[(E.outcome == outcome) & (E.group == group)].iloc[0]


def test_comparison_table_keeps_step_out_and_hold_with_confounders():
    T = _table(n=100)
    T.loc[0, "group"] = "mixed"
    T.loc[1, "depth"] = np.nan
    C = comparison_table(*_split(T))
    assert len(C) == 98
    assert set(C.t) == {0.0, 1.0}
    assert (C.t == (C.group == "step out")).all()


def test_recovers_effect_where_raw_difference_is_biased(result):
    s = result.summary.set_index("outcome")
    assert s.loc["metres", "unadjusted"] < 0   # confounding by depth flips the sign
    true = 0.5 * 3 + 0.5 * (-1)
    assert _row(result, "metres", "all").estimate == pytest.approx(true, abs=0.15)


def test_effect_by_type_and_difference(result):
    assert _row(result, "metres", "central").estimate == pytest.approx(3, abs=0.2)
    assert _row(result, "metres", "wide").estimate == pytest.approx(-1, abs=0.2)
    assert _row(result, "metres", "wide - central").estimate == pytest.approx(-4, abs=0.3)


def test_binary_outcome_is_a_share(result):
    assert _row(result, "loses ball", "all").estimate == pytest.approx(0.1, abs=0.04)
    assert _row(result, "forward", "all").estimate == pytest.approx(-0.1, abs=0.04)


def test_every_outcome_and_group():
    from step_out_or_hold.estimate import COMPARISONS, OUTCOMES
    groups = ["all", "retreating", "static", "advancing", "wide", "central", "build-up"] + \
             [f"{a} - {b}" for a, b in COMPARISONS]
    E = estimate_effects(comparison_table(*_split(_table(n=1500))), n_boot=5).effects
    assert list(E.outcome.unique()) == list(OUTCOMES)
    assert all(list(g.group) == groups for _, g in E.groupby("outcome", sort=False))


def test_intervals_contain_estimate_and_are_reproducible(result):
    E = result.effects
    assert ((E.ci_low <= E.estimate) & (E.estimate <= E.ci_high)).mean() > 0.9
    assert ((E.loo_min <= E.estimate) & (E.estimate <= E.loo_max)).all()
    again = estimate_effects(comparison_table(*_split(_table())), n_boot=50, seed=1)
    pd.testing.assert_frame_equal(E, again.effects)


def test_overlap_limits_leave_out_extreme_propensities():
    strong = estimate_effects(comparison_table(*_split(_table(propensity_slope=4))), n_boot=2).summary
    weak = estimate_effects(comparison_table(*_split(_table(propensity_slope=0.2))), n_boot=2).summary
    assert (strong.outside_overlap > 0).all()
    assert (weak.outside_overlap == 0).all()
    assert (strong.n + strong.outside_overlap <= 6000).all()


def test_excluded_outcomes_drop_from_shares_not_from_metres():
    T = _table(n=1500)
    T.loc[:99, "outcome"] = "excluded"
    s = estimate_effects(comparison_table(*_split(T)), n_boot=2).summary.set_index("outcome")
    assert s.loc["loses ball", "n"] + s.loc["loses ball", "outside_overlap"] == 1400
    assert s.loc["metres", "n"] + s.loc["metres", "outside_overlap"] == 1500


def test_missing_category_is_the_same_whether_none_or_nan():
    T = _table(n=1500)
    a, b = T.copy(), T.copy()
    a["pass_direction_received"] = a.pass_direction_received.astype(object)
    a.loc[:49, "pass_direction_received"] = None
    b.loc[:49, "pass_direction_received"] = np.nan
    ea = estimate_effects(comparison_table(*_split(a)), n_boot=2).effects
    eb = estimate_effects(comparison_table(*_split(b)), n_boot=2).effects
    pd.testing.assert_frame_equal(ea, eb)
