"""Step out or hold: the effect of stepping out, at equal confounders (AIPW).

For each outcome y the estimand is

    effect = E[y | someone steps out in every situation] - E[y | nobody steps out in any]

estimated with the doubly robust AIPW estimator. For situation i:

    psi_i = m1(x_i) - m0(x_i) + t_i (y_i - m1(x_i)) / e(x_i) - (1 - t_i) (y_i - m0(x_i)) / (1 - e(x_i))

e(x) is the probability that someone steps out (propensity model), m1 and m0 the
expected outcome with and without a step out (outcome models, fitted separately on the
two groups). The effect is the mean of psi; the mean within a type of situation is the
effect for that type. The estimate is consistent if either model is right.

All regressions are ridge with a light penalty (LAMBDA on standardised columns), so that a
team missing from a bootstrap sample leaves its column at zero instead of diverging.
Uncertainty: bootstrap over matches (all models refitted), plus one match left out at a
time. Control: the match in place of the two teams in every model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CONTINUOUS = ["depth", "distance_from_centre", "fastest_arrival_time", "n_could", "pass_length", "flight_time",
              "receiver_towards_goal", "receiver_towards_ball", "receiver_speed"]
CATEGORICAL = ["pass_direction_received", "phase", "defending_game_state", "defending_team_id",
               "attacking_team_id", "receiver_type", "corridor"]
# Reference level of each categorical (the dropped dummy), fixed so that the estimates do not
# depend on the alphabetical order of the levels.
# With the ridge penalty the choice moves estimates in the second decimal at most.
REFERENCE = {"phase": "other", "defending_game_state": "level", "receiver_type": "retreating",
             "corridor": "central"}
OVERLAP = (0.05, 0.95)   # situations with e(x) outside these limits are left out
LAMBDA = 1.0
OUTCOMES = {"loses ball": True, "forward": True, "metres": False}   # name -> binary
COMPARISONS = [("retreating", "advancing"), ("retreating", "static"), ("wide", "central")]
N_BOOT = 2000
SEED = 20261202


@dataclass(frozen=True)
class Effects:
    """effects: one row per outcome and group (a type of situation, or a difference of two).
    summary: per outcome, situations used, left out by the overlap limits, and the raw
    difference between step out and hold without any adjustment."""
    effects: pd.DataFrame
    summary: pd.DataFrame


def comparison_table(situations: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Step out and hold situations with every continuous confounder, joined to their outcomes.

    On the open data at DATA_COMMIT, 20 of 5,383 situations lack a confounder. t = 1 for step out.
    """
    C = situations[situations.group.isin(["step out", "hold"])].dropna(subset=CONTINUOUS).reset_index(drop=True)
    C = C.assign(t=(C.group == "step out").astype(float))
    return C.merge(outcomes[["match_id", "event_id", "outcome", "metres_gained"]], how="left")


def estimate_effects(table: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> Effects:
    """Effect of stepping out on each outcome, overall and by type of situation.

    table is the output of comparison_table. Columns of `effects`: outcome, group,
    estimate, ci_low, ci_high (2.5 and 97.5 percentiles of the match bootstrap),
    loo_min, loo_max (range with one match left out at a time), per_match (the estimate
    with the match in place of the two teams: robustness variant F). Binary outcomes are
    shares (0.01 = 1 point).

    Groups: "all"; the types fixed before the results, by receiver movement (retreating,
    static, advancing) and by corridor (central, wide); their differences (COMPARISONS).
    "build-up" is exploratory: a small type (326 step out, 289 hold on the open data at
    DATA_COMMIT), reported but not part of the confirmatory reading.
    """
    X, t, Y, types, match = _prepare(table)
    every = np.arange(len(table))
    base = _estimates(X, t, Y, types, every)
    per_match = _estimates(_design(table, per_match=True), t, Y, types, every)
    rng = np.random.default_rng(seed)
    boot = pd.DataFrame([_estimates(X, t, Y, types, _resample_matches(match, rng)) for _ in range(n_boot)])
    loo = pd.DataFrame([_estimates(X, t, Y, types, np.flatnonzero(match != m)) for m in np.unique(match)])

    rows = []
    for (outcome, group), v in base.items():
        if group.startswith("_"):
            continue
        lo, hi = np.percentile(boot[(outcome, group)], [2.5, 97.5])
        rows.append(dict(outcome=outcome, group=group, estimate=v, ci_low=lo, ci_high=hi,
                         loo_min=loo[(outcome, group)].min(), loo_max=loo[(outcome, group)].max(),
                         per_match=per_match[(outcome, group)]))
    summary = pd.DataFrame([dict(outcome=o, n=base[(o, "_n")], outside_overlap=base[(o, "_outside")],
                                 unadjusted=_unadjusted(Y[o], t)) for o in OUTCOMES])
    return Effects(pd.DataFrame(rows), summary)


def _prepare(table: pd.DataFrame):
    """Design matrix, treatment, outcomes, type masks and match of a comparison table."""
    ok = table.outcome != "excluded"
    Y = {"loses ball": np.where(ok, (table.outcome == "loses ball").astype(float), np.nan),
         "forward": np.where(ok, (table.outcome == "forward").astype(float), np.nan),
         "metres": table.metres_gained.to_numpy(float)}
    types = {"retreating": table.receiver_type == "retreating", "static": table.receiver_type == "static",
             "advancing": table.receiver_type == "advancing", "wide": table.corridor == "wide",
             "central": table.corridor == "central", "build-up": table.build_up.astype(bool)}
    types = {k: v.to_numpy() for k, v in types.items()}
    return _design(table), table.t.to_numpy(), Y, types, table.match_id.to_numpy()


def _design(C: pd.DataFrame, per_match: bool = False) -> np.ndarray:
    """Intercept, standardised continuous confounders, dummies of the categorical ones.

    per_match=True is the control: the match in place of the two teams.
    """
    cat = [c for c in CATEGORICAL if not c.endswith("team_id")] + ["match_id"] if per_match else CATEGORICAL
    Xc = C[CONTINUOUS].astype(float)
    Xc = (Xc - Xc.mean()) / Xc.std()
    D = C[cat].astype(object).where(C[cat].notna(), "missing").astype(str)   # None and NaN alike
    for c in D:
        levels = sorted(D[c].unique())
        if c in REFERENCE:
            levels = [REFERENCE[c]] + [v for v in levels if v != REFERENCE[c]]
        D[c] = pd.Categorical(D[c], categories=levels)
    Xd = pd.get_dummies(D, drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(C)), Xc.to_numpy(), Xd.to_numpy()])


def _estimates(X, t, Y, types, rows) -> dict:
    """Every estimate on a set of rows (indices, possibly repeated)."""
    out = {}
    Xr, tr = X[rows], t[rows]
    for name, binary in OUTCOMES.items():
        y = Y[name][rows]
        ok = np.isfinite(y)
        Xo, to, yo = Xr[ok], tr[ok], y[ok]
        psi, inside = _scores(Xo, to, yo, _expit(Xo @ _logistic(Xo, to)), binary)
        out[(name, "all")] = psi.mean()
        g = {k: v[rows][ok][inside] for k, v in types.items()}
        for k, m in g.items():
            out[(name, k)] = psi[m].mean()
        for a, b in COMPARISONS:
            out[(name, f"{a} - {b}")] = psi[g[a]].mean() - psi[g[b]].mean()
        out[(name, "_outside")] = int((~inside).sum())
        out[(name, "_n")] = int(inside.sum())
    return out


def _scores(X, t, y, e, binary):
    """psi_i of AIPW on the situations within the overlap limits. Returns (psi, mask)."""
    inside = (e >= OVERLAP[0]) & (e <= OVERLAP[1])
    X, t, y, e = X[inside], t[inside], y[inside], e[inside]
    if binary:
        m1, m0 = _expit(X @ _logistic(X[t == 1], y[t == 1])), _expit(X @ _logistic(X[t == 0], y[t == 0]))
    else:
        m1, m0 = X @ _linear(X[t == 1], y[t == 1]), X @ _linear(X[t == 0], y[t == 0])
    return m1 + t * (y - m1) / e - (m0 + (1 - t) * (y - m0) / (1 - e)), inside


def _expit(z):
    return 1 / (1 + np.exp(-z))


def _penalty(k):
    pen = np.full(k, LAMBDA)
    pen[0] = 0   # intercept not penalised
    return pen


def _logistic(X, y, iterations=50):
    """Ridge logistic regression by Newton steps."""
    pen = _penalty(X.shape[1])
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(iterations):
        p = _expit(X @ b)
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen), X.T @ (y - p) - pen * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def _linear(X, y):
    pen = _penalty(X.shape[1])
    return np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)


def _unadjusted(y, t):
    ok = np.isfinite(y)
    return y[ok & (t == 1)].mean() - y[ok & (t == 0)].mean()


def _resample_matches(match, rng):
    """Row indices of a bootstrap sample: matches drawn with replacement, all their rows."""
    unique = np.unique(match)
    drawn = rng.choice(unique, len(unique), replace=True)
    return np.concatenate([np.flatnonzero(match == m) for m in drawn])
