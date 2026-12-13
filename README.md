# Step out or hold

Step out and you might win the ball. Step out and you might leave a gap behind you.

When a pass is in flight and a defender can reach the receiver, should he step out or hold his position? And **where on the pitch** does stepping out pay off?

What follows is an analysis of that choice over 20 A-League matches, and the **open-source package** behind it: from SkillCorner tracking and dynamic events, it finds every defender who could step out on every pass, and what happened next.

## What the data doesn't record

Coaches already say it: step out centrally, show the attacker wide. Testing that rule hits a gap in the data: **SkillCorner records who presses, not who could have pressed and held.** A defender who holds leaves no event, so comparing passes with and without a press mixes decisions to hold with situations where nobody was close enough.

So the unit is the decision: a completed pass during which at least one defender could step out. He then steps out or holds, and the question is how the receiver's possession ends, in comparable situations.

## Method

**Who could step out.** At the release of each completed pass, I take every outfield defender's position and velocity and compute how long he needs to reach the point where the receiver controls the ball. Motion model: Fujimura & Sugihara (2005), with the parameters of Narizuka et al. A defender **could step out** if he needs under 2.18 s, the 90th percentile of the arrival times of those who did step out. The threshold is about reaching the receiver, not the ball: in the figure, both defenders need 1.8 s while the pass is in the air for 1.3 s.

![Same chance, two decisions](docs/who_could_step_out.png)

**Groups.**

- **Step out**: SkillCorner records a press (pressure or pressing) by such a defender, starting during the flight (1,893 passes).
- **Hold**: no engagement during the flight; a press after the reception is allowed (3,490).
- Passes with any other engagement during the flight are left out.

**Outcomes**, fixed before the comparison: whether the receiver's possession ends with the ball won by the defence, or with a forward pass or shot, and how many metres the ball gains in the 5 s after the reception, stopping at a stoppage or a loss.

**Comparison.** Defenders do not step out at random: the situations where they step out differ from those where they hold. So each step out is weighed against holds in similar situations, with three models:

- one predicts the chance of a step out;
- two predict the outcome, with and without one.

The estimate combines them (AIPW, doubly robust: it holds if either the step-out model or the outcome models are right). All three are ridge regressions on what is known at the release:

- where the pass goes on the pitch, its length, direction and flight time;
- the fastest arrival time and how many defenders could step out;
- the receiver's speed and direction of run;
- phase of play, game state and teams.

Areas and receiver movement were fixed in the [protocol](https://github.com/lollokomotiv/sport_code_repo/blob/6a8887c/analytics_cup_project/plans/01-scegliere-la-domanda.md) before the results: central (centre and half-spaces) or wide; receiver retreating, static or advancing. Brackets are 95% intervals from resampling whole matches.

## Results

![Effects of stepping out](docs/effects.png)

Stepping out denies the attack 4.1 m [3.2, 5.0] in the 5 s after the reception, with no detectable difference between central and wide areas. Against an advancing receiver it denies 2.7 m [0.8, 4.7] more than against a retreating one.

How the receiver's possession ends depends on the area. In central areas, stepping out wins the ball 4.3 percentage points more often [+1.9, +6.4] and prevents 6.5 points of forward plays [3.4, 9.0]. Out wide, neither effect is distinguishable from zero, and the gap between the areas is clear on both: 5.8 points [2.1, 8.7] on balls won, 8.2 [4.2, 11.5] on forward plays. Over all passes, stepping out prevents 2.8 points of forward plays [0.7, 4.7]; the effect on balls won is not established: +1.6 [−0.5, +3.6].

The central-wide contrast holds with any one match left out, and in every robustness variant: distance instead of time, more engagement types, running presses or mixed passes as step outs, a threshold relative to flight time (added after the results).

## Limits

- Observational: the models adjust for what the tracking measures, not for instructions, cover or body orientation.
- SkillCorner may miss some step outs: in 2.3% of holds, a defender runs at the receiver like those who step out (workbench, notebook 17).
- Intercepted passes have no receiver, so they are not compared; if holding causes more interceptions, the comparison favours stepping out. The central result survives up to 1.5 times as many interceptions without a step out (workbench, notebook 13), a ratio this data cannot pin down.
- Broadcast tracking: in 22% of situations the receiver or a defender who could step out is extrapolated at the release. Fully detected situations give similar estimates; the two subsets differ beyond noise in 1 of 21 comparisons, and the extrapolated ones alone cannot separate the areas.
- 20 matches, one league, one season. The smallest detectable effect on balls won is about 3 percentage points overall and 5 within a type (workbench, notebook 10): "not established" is not "no effect". Central balls won (4.3) sits below it: the sign holds, the size is likely overstated.
- These are average effects by type of situation, not a rule for a single action.

## Reproduce

Python 3.10 or later.

```bash
git clone https://github.com/lollokomotiv/step-out-or-hold
cd step-out-or-hold
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/python -m step_out_or_hold run          # results/: estimates and figures
.venv/bin/python -m step_out_or_hold robustness   # results/robustness.csv
```

The first run downloads the 20 matches (about 2 GB) from [SkillCorner/opendata](https://github.com/SkillCorner/opendata) at a pinned commit and caches them in `~/.cache/step_out_or_hold` (set `STEP_OUT_OR_HOLD_CACHE` to move it): about 15 minutes, then about a minute for `run` and five for `robustness`. `--n-boot 200` gives the same estimates with rougher intervals. Tests: `pip install ".[test]"`, then `pytest` (offline) and `pytest -m network`.

Files are read with pandas, not kloppy: `load_open_data` drops `is_detected` (open PR #668) and cannot pin a data commit.

## Reuse

One module per step: `data`, `arrival`, `opportunities`, `outcomes`, `estimate`, `robustness`, `figures`. `arrival_time` works with any tracking data. `exit_opportunities` turns a SkillCorner match (tracking and dynamic events) into a table of who could step out on each pass; `situations` recalibrates the threshold on new data.

## Data, licence, credits

Code: MIT. Libraries: numpy, pandas, matplotlib, mplsoccer (MIT), skillcornerviz (MIT; its Roboto font is Apache 2.0). Exploration notebooks and checks, in Italian: [workbench](https://github.com/lollokomotiv/sport_code_repo/tree/main/analytics_cup_project).
