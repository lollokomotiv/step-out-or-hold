# Step out or hold

When a pass is in flight and a defender can reach the receiver, should he step out or hold his position? And where on the pitch does stepping out pay off?

Broadcast tracking and dynamic events from the 20 A-League 2024/25 matches of SkillCorner open data.

## Why it needs a comparison group

Coaches already have a rule of thumb: step out in central areas, show the attacker wide. Testing it runs into a gap in the data. SkillCorner records who presses, but a defender who could have pressed and held his position leaves no event. Comparing passes with and without a press mixes real decisions to hold with situations where nobody was close enough.

So the unit here is the decision: a completed pass during which at least one defender could reach the receiver in time. In some of these passes he steps out, in others he holds. The question becomes how the action ends in each case, at equal situation.

## Method

**Who could step out.** At the release of each completed pass, I take every outfield defender's position and velocity and compute how long he needs to reach the point where the receiver controls the ball. The motion model is Fujimura & Sugihara (2005) with the parameters of Narizuka et al. (1 s⁻¹, 10 m/s top speed). A defender could step out if this arrival time is below 2.18 s, the 90th percentile among defenders who did step out during the flight.

![Same chance, two decisions](docs/who_could_step_out.png)

**Groups.** Step out: a pressure or pressing engagement by a defender who could step out, starting during the flight (1,893 passes). Hold: no engagement of any kind during the flight (3,490). Passes with other engagements (already running at the release, other types, or by a defender out of reach) are left out.

**Outcomes**, fixed before the comparison: whether the receiver's team loses the ball, whether the possession ends with a forward pass or a shot, and how many metres the ball gains in the 5 s after the reception, stopping at a stoppage or a loss.

**Comparison.** Defenders do not step out at random. The effect is estimated with AIPW, a doubly robust estimator, adjusting for pitch position, pass length, direction and flight time, the fastest arrival time, how many defenders could step out, the receiver's speed and orientation, phase of play, game state and teams. Intervals are 95%, from 2,000 bootstrap samples over matches. The types of situation (central or wide corridor; receiver retreating, static or advancing) were fixed before looking at the results.

## Results

![Effects of stepping out](docs/effects.png)

Stepping out denies the attack about 4 metres in the 5 s after the reception: 4.1 m [3.2, 5.0] overall, with no difference between central and wide areas. Against an advancing receiver it denies 2.7 m [0.8, 4.7] more than against a retreating one.

How the possession ends depends on the area. In central areas, stepping out wins the ball 4.3 points more often [+1.9, +6.4] and prevents 6.5 points of forward plays [3.4, 9.0]. Out wide, neither effect is distinguishable from zero, and the gap between the two areas is clear on both: 5.8 points [2.1, 8.7] on balls won, 8.2 [4.2, 11.5] on forward plays. Over all passes, the effect on balls won is not established: +1.6 [−0.5, +3.6].

The central-wide contrast holds with any one match left out, and in every robustness variant: distance instead of arrival time, other engagement types, presses already running at the release counted as stepping out, and a threshold relative to the flight time (added after the results). Only the small subset with extrapolated positions is too noisy to separate the areas.

## Limits

- Observational data. AIPW adjusts for what the tracking measures, not for instructions, cover behind the defender or body orientation.
- Only completed passes are compared. If holding leads to more interceptions, the comparison favours stepping out. The central result survives as long as passes are intercepted at most 1.5 times as often when nobody steps out; these data cannot pin that ratio down.
- Broadcast tracking: in 22% of situations the receiver or a defender who could step out is extrapolated at the release. Estimates on fully detected situations match the others.
- 20 matches, one league, one season. The smallest detectable effect on balls won is about 3 points overall and 5 within a type, so "not established" does not mean "no effect".
- These are average effects by type of situation, not a rule for a single action.

## Reproduce

Python 3.10 or later.

```bash
git clone https://github.com/lollokomotiv/step-out-or-hold
cd step-out-or-hold
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/python -m step_out_or_hold run          # estimates and both figures in results/
.venv/bin/python -m step_out_or_hold robustness   # every variant in results/robustness.csv
```

The first run downloads the 20 matches (about 2 GB) from [SkillCorner/opendata](https://github.com/SkillCorner/opendata) at a pinned commit and caches them in `~/.cache/step_out_or_hold` (set `STEP_OUT_OR_HOLD_CACHE` to move it): about 15 minutes, then about a minute per run. `--n-boot 200` gives the same estimates with rougher intervals. Tests: `pip install ".[test]"`, then `pytest` (offline) and `pytest -m network`.

The files are read with pandas rather than kloppy: `load_open_data` drops `is_detected` (open PR #668) and cannot pin a data commit.

## Reuse

One module per step: `data`, `arrival`, `opportunities`, `outcomes`, `estimate`, `robustness`, `figures`. Two pieces work on any tracking data: `arrival_time`, and `exit_opportunities`, which turns a match into a table of the defenders who could step out on each pass. The threshold is recalibrated on new data unless given.

## Data, licence, credits

Data: SkillCorner open data. Code: MIT. Libraries: numpy, pandas, matplotlib, mplsoccer (MIT), skillcornerviz (MIT; its Roboto font is Apache 2.0). Exploration notebooks and checks, in Italian: [workbench](https://github.com/lollokomotiv/sport_code_repo/tree/main/analytics_cup_project).
