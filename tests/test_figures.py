import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest
from matplotlib.text import Text

from step_out_or_hold.estimate import Effects
from step_out_or_hold.data import load_match
from step_out_or_hold.figures import EXAMPLES, effects_figure, opportunity_figure
from step_out_or_hold.opportunities import exit_opportunities, situations

GROUPS = ["all", "central", "wide", "retreating", "static", "advancing", "retreating - advancing", "wide - central"]


def _effects(metres_low=-5.0, metres_all=-4.1):
    """Effects with known values. Binary outcomes are shares, metres are metres gained by the attack."""
    rows = []
    values = {"loses ball": dict(all=0.016, central=0.043, wide=-0.015, retreating=0.015, static=0.022,
                                 advancing=0.008, **{"retreating - advancing": 0.006, "wide - central": -0.058}),
              "forward": dict(all=-0.028, central=-0.065, wide=0.017, retreating=-0.02, static=-0.03,
                              advancing=-0.01, **{"retreating - advancing": 0.0, "wide - central": 0.082}),
              "metres": dict(all=metres_all, central=-4.0, wide=-4.3, retreating=-3.0, static=-4.0, advancing=-5.7,
                             **{"retreating - advancing": 2.7, "wide - central": -0.3})}
    for outcome, by_group in values.items():
        for g in GROUPS:
            v = by_group[g]
            half = 0.02 if outcome != "metres" else 1.0
            lo, hi = v - half, v + half
            if outcome == "metres" and g == "all":
                lo = metres_low
            rows.append(dict(outcome=outcome, group=g, estimate=v, ci_low=lo, ci_high=hi))
    summary = pd.DataFrame({"outcome": ["loses ball", "forward", "metres"], "n": [5355, 5355, 5359],
                            "outside_overlap": [4, 4, 4], "unadjusted": [0.0, 0.0, 0.0]})
    return Effects(pd.DataFrame(rows), summary)


def _texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


@pytest.fixture(scope="module")
def texts():
    return _texts(effects_figure(_effects(), n_matches=20))


def test_effects_figure_labels_every_metres_estimate_as_metres_denied(texts):
    for label in ["+4.1 m", "+4.0 m", "+4.3 m", "+3.0 m", "+5.7 m"]:
        assert label in texts


def test_effects_figure_shows_the_difference_retreating_advancing(texts):
    assert any(t.startswith("+2.7 m") for t in texts)


def test_effects_figure_counts_passes_and_matches_in_the_footer(texts):
    assert any("5,363 passes, 20 " in t for t in texts)


def test_effects_figure_title_takes_the_overall_metres():
    texts = _texts(effects_figure(_effects(metres_all=-6.2, metres_low=-7.0), n_matches=20))
    assert any("6 metres" in t for t in texts)


def test_effects_figure_states_every_interval_above_zero_only_when_true(texts):
    claim = "Every estimate above zero, every interval too"
    assert claim in texts
    crossing = _texts(effects_figure(_effects(metres_low=-5.0, metres_all=-0.5), n_matches=20))
    assert claim not in crossing


THRESHOLD = 2.183717   # calibrated on the 20 matches of the open data


@pytest.fixture(scope="module")
def examples():
    matches = {m: load_match(m) for m, _ in EXAMPLES.values()}
    return pd.concat([exit_opportunities(m) for m in matches.values()], ignore_index=True), matches


@pytest.mark.network
def test_examples_are_one_step_out_and_one_hold(examples):
    pairs, _ = examples
    S = situations(pairs, THRESHOLD).set_index(["match_id", "event_id"])
    for group, key in EXAMPLES.items():
        assert S.loc[key, "group"] == group


@pytest.mark.network
def test_opportunity_figure_numbers_come_from_the_examples(examples):
    pairs, matches = examples
    texts = _texts(opportunity_figure(pairs, THRESHOLD, matches))
    assert texts.count("1.8 s to the receiver") == 2          # arrival times 1.77 and 1.76 s
    assert "He presses the receiver 0.4 s after the release" in texts
    assert "pass in flight, 1.3 s" in texts
    assert "Same chance, two decisions" in texts


@pytest.mark.network
def test_opportunity_figure_refuses_an_example_that_is_not_its_group(examples):
    pairs, matches = examples
    with pytest.raises(ValueError):
        opportunity_figure(pairs, 1.0, matches)   # with 1 s nobody could step out
