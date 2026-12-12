"""Command line: reproduce the results from the SkillCorner open data.

    python -m step_out_or_hold run          effects.csv, summary.csv, effects.png, who_could_step_out.png
    python -m step_out_or_hold robustness   robustness.csv

The first run downloads the 20 matches (about 2 GB) into the cache, see data.cache_dir().
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from .data import load_match, match_ids
from .estimate import N_BOOT, comparison_table, estimate_effects
from .figures import EXAMPLES, effects_figure, opportunity_figure
from .opportunities import calibrate_threshold, exit_opportunities, situations
from .outcomes import outcomes
from .robustness import robustness


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m step_out_or_hold", description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["run", "robustness"],
                        help="run: effects and the two figures; robustness: every variant of the analysis")
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    parser.add_argument("--n-boot", type=int, default=N_BOOT,
                        help=f"bootstrap replicates (default: {N_BOOT}; fewer gives the same estimates, "
                             "rougher intervals)")
    args = parser.parse_args(argv)
    if args.n_boot < 1:
        parser.error("--n-boot must be at least 1")
    args.out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    pairs, results, examples = collect()
    if args.command == "run":
        run(pairs, results, examples, args.out, args.n_boot)
    else:
        _say(f"robustness: {args.n_boot} bootstrap replicates per variant")
        table = robustness(pairs, results, n_boot=args.n_boot)
        table.to_csv(args.out / "robustness.csv", index=False)
        _say(f"wrote {args.out / 'robustness.csv'}: {table.variant.nunique()} variants")
    _say(f"done in {time.time() - start:.0f} s")


def collect():
    """Defender x pass pairs and outcomes of every match, plus the two example matches."""
    pairs, results, examples = [], [], {}
    ids = match_ids()
    for k, match_id in enumerate(ids, 1):
        _say(f"match {k}/{len(ids)}: {match_id}")
        match = load_match(match_id)
        p = exit_opportunities(match)
        pairs.append(p)
        results.append(outcomes(match, p.event_id.unique()))
        if match_id in {m for m, _ in EXAMPLES.values()}:
            examples[match_id] = match
    return pd.concat(pairs, ignore_index=True), pd.concat(results, ignore_index=True), examples


def run(pairs, results, examples, out: Path, n_boot: int) -> None:
    threshold = calibrate_threshold(pairs)
    S = situations(pairs, threshold)
    counts = S.group.value_counts()
    _say(f"threshold {threshold:.2f} s; step out {counts.get('step out', 0)}, hold {counts.get('hold', 0)}")
    _say(f"estimating: {n_boot} bootstrap replicates")
    effects = estimate_effects(comparison_table(S, results), n_boot=n_boot)
    effects.effects.to_csv(out / "effects.csv", index=False)
    effects.summary.to_csv(out / "summary.csv", index=False)
    figures = {"effects.png": effects_figure(effects, n_matches=pairs.match_id.nunique()),
               "who_could_step_out.png": opportunity_figure(pairs, threshold, examples)}
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=200, facecolor=fig.get_facecolor())
    _say(f"wrote effects.csv, summary.csv, effects.png, who_could_step_out.png in {out}")


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
