"""Robustness checks: does the reading change if one rule changes?

Each variant changes a single rule of the main comparison and redoes everything: groups,
confounders, AIPW, match bootstrap. A to E were fixed before the results; G was added
after them and is labelled post hoc.

- A: "could step out" = within DISTANCE_THRESHOLD (15.8 m) of the reception point, instead of arrival time;
- B: exits already running at the release count as stepping out;
- C: the mixed situations join the step out group;
- D: recovery and counter presses count as stepping out too;
- E: situations where the receiver and every defender who could step out are detected at
  the release, against the others (positions partly extrapolated), and the difference;
- F: the match in place of the two teams in every model. It is not a row here: it is the
  per_match column of estimate.estimate_effects, a point estimate without interval;
- G (post hoc): the threshold applies to arrival time minus flight time, so that the
  margin after the ball arrives is the same for short and long passes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .estimate import N_BOOT, OUTCOMES, _estimates, _prepare, _resample_matches, comparison_table
from .opportunities import situations

GROUPS = ["all", "central", "wide", "retreating", "static", "advancing", "wide - central"]
SEED = 20261203
SEED_POST_HOC = 20261208
ALL_EXIT_TYPES = ("pressure", "pressing", "recovery_press", "counter_press")


def robustness(pairs: pd.DataFrame, outcomes: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Every variant, with the main comparison ("base") for reference.

    pairs: exit_opportunities of all matches; outcomes: their outcomes. Columns: variant,
    outcome, group, estimate, ci_low, ci_high (match bootstrap), n_step_out, n_hold.
    """
    base = situations(pairs)
    rng = np.random.default_rng(SEED)
    rows = []
    rows += _variant("base", base, outcomes, n_boot, rng)
    rows += _variant("A threshold in metres", situations(pairs, in_metres=True), outcomes, n_boot, rng)
    rows += _variant("B running exits count", situations(pairs, already_counts=True), outcomes, n_boot, rng)
    rows += _variant("C mixed as step out", base.assign(group=base.group.replace({"mixed": "step out"})),
                     outcomes, n_boot, rng)
    rows += _variant("D all exit types", situations(pairs, exit_types=ALL_EXIT_TYPES), outcomes, n_boot, rng)
    rows += _detected_vs_extrapolated(base, outcomes, n_boot, rng)
    rows += _variant("G threshold relative to the ball (post hoc)", situations(pairs, relative=True),
                     outcomes, n_boot, np.random.default_rng(SEED_POST_HOC))
    return pd.DataFrame(rows)


def _estimates_by_group(X, t, Y, types, rows):
    est = _estimates(X, t, Y, types, rows)
    return {(o, g): est[(o, g)] for o in OUTCOMES for g in GROUPS}


def _summary(variant, base, boot, t):
    B = pd.DataFrame(boot)
    rows = []
    for (outcome, group), v in base.items():
        lo, hi = np.nanpercentile(B[(outcome, group)], [2.5, 97.5])
        rows.append(dict(variant=variant, outcome=outcome, group=group, estimate=v, ci_low=lo, ci_high=hi,
                         n_step_out=int(t.sum()), n_hold=int((1 - t).sum())))
    return rows


def _variant(name, S, outcomes, n_boot, rng):
    X, t, Y, types, match = _prepare(comparison_table(S, outcomes))
    base = _estimates_by_group(X, t, Y, types, np.arange(len(t)))
    boot = [_estimates_by_group(X, t, Y, types, _resample_matches(match, rng)) for _ in range(n_boot)]
    return _summary(name, base, boot, t)


def _detected_vs_extrapolated(S, outcomes, n_boot, rng):
    C = comparison_table(S, outcomes)
    X, t, Y, types, match = _prepare(C)
    detected = (C.receiver_detected & C.candidates_all_detected).to_numpy(bool)

    def three(rows):
        a = _estimates_by_group(X, t, Y, types, rows[detected[rows]])
        b = _estimates_by_group(X, t, Y, types, rows[~detected[rows]])
        return a, b, {k: a[k] - b[k] for k in a}

    base = three(np.arange(len(C)))
    boot = [three(_resample_matches(match, rng)) for _ in range(n_boot)]
    names = ["E detected", "E extrapolated", "E detected - extrapolated"]
    masks = [detected, ~detected, np.ones(len(C), bool)]
    return [r for i in range(3) for r in _summary(names[i], base[i], [b[i] for b in boot], t[masks[i]])]
