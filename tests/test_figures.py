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


def _effects(metres_low=-5.0, metres_all=-4.1, overrides=None):
    """Effects with known values. Binary outcomes are shares, metres are metres gained by the attack.

    overrides: {(outcome, group): (estimate, ci_low, ci_high)} replacing the default row.
    """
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
            v, lo, hi = (overrides or {}).get((outcome, g), (v, lo, hi))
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


def test_effects_figure_names_the_difference_in_the_bracket(texts):
    bracket = [t for t in texts if t.startswith("+2.7 m")]
    assert bracket and "advancing" in bracket[0] and "retreating" in bracket[0]


def test_effects_figure_says_metres_are_measured_up_to_5_s(texts):
    assert any("up to 5 s" in t for t in texts)


def test_effects_figure_title_claims_central_only_when_the_intervals_say_so(texts):
    claim = "but wins the ball only in central areas"
    assert any(claim in t for t in texts)
    wide_wins_too = {("loses ball", "wide"): (0.05, 0.02, 0.08)}
    assert not any(claim in t for t in _texts(effects_figure(_effects(overrides=wide_wins_too), n_matches=20)))
    central_unclear = {("loses ball", "central"): (0.01, -0.01, 0.03)}
    assert not any(claim in t for t in _texts(effects_figure(_effects(overrides=central_unclear), n_matches=20)))


def test_effects_figure_title_says_everywhere_only_when_every_area_denies_metres():
    wide_unclear = {("metres", "wide"): (-1.0, -2.5, 0.5)}
    assert not any("everywhere" in t for t in _texts(effects_figure(_effects(overrides=wide_unclear),
                                                                   n_matches=20)))


def test_effects_figure_axes_hold_every_interval():
    large = {("loses ball", "central"): (0.15, 0.11, 0.19), ("metres", "advancing"): (-12.0, -14.0, -10.0)}
    fig = effects_figure(_effects(overrides=large), n_matches=20)
    for ax in fig.axes:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        for line in ax.lines:
            xs, ys = line.get_xdata(), line.get_ydata()
            assert x0 <= min(xs) and max(xs) <= x1 and y0 <= min(ys) and max(ys) <= y1


@pytest.mark.parametrize("overrides", [None, {("metres", "advancing"): (-12.0, -14.0, -10.0)}])
def test_effects_figure_keeps_every_text_inside_the_canvas(overrides):
    fig = effects_figure(_effects(overrides=overrides), n_matches=20)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    for t in fig.findobj(Text):
        if t.get_text() and t.get_visible():
            box = t.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= width and box.y0 >= 0 and box.y1 <= height, t.get_text()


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
def test_opportunity_figure_refuses_when_the_fastest_defender_is_not_the_one_who_steps_out(examples):
    pairs, matches = examples
    key = EXAMPLES["step out"]
    rows = pairs[(pairs.match_id == key[0]) & (pairs.event_id == key[1]) & ~pairs.exits_in_flight]
    faster = pairs.copy()
    faster.loc[rows.index[0], "arrival_time"] = 0.5   # a defender who holds becomes the fastest
    with pytest.raises(ValueError):
        opportunity_figure(faster, THRESHOLD, matches)


@pytest.mark.network
def test_opportunity_figure_refuses_an_example_that_is_not_its_group(examples):
    pairs, matches = examples
    with pytest.raises(ValueError):
        opportunity_figure(pairs, 1.0, matches)   # with 1 s nobody could step out
