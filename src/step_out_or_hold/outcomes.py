"""How the action ends after the reception.

Two outcomes, fixed before comparing the groups:

- outcome: how the receiver's possession ends, from the SkillCorner possession event.
  "loses ball" (possession lost, pass unsuccessful or offside, clearance), "back or
  sideways" (successful pass not forward), "forward" (a forward pass that is not unsuccessful or offside, including
  the few with no recorded pass outcome, or a shot),
  "foul won"; anything else is "excluded";
- metres_gained: how far the ball moves towards the opponents' goal, from the tracking,
  between the reception and the first of three moments: 5 s later, a stoppage, the loss of
  the ball. Stopping at the loss matters: otherwise an intercepted forward pass would count
  the metres of its flight as metres gained by the attack.

Light tails were a requirement: with expected possession value (EPV) a few actions
dominated the average; with metres, on the open data at DATA_COMMIT, the top 10% of situations carry 30% of
the total.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Match

WINDOW = 50   # frames: 5 s at 10 fps


def outcome_class(end_type, pass_outcome, pass_direction) -> str:
    """Outcome of one possession from its end type, pass outcome and pass direction."""
    if end_type in ("possession_loss", "clearance") or (end_type == "pass" and pass_outcome in ("unsuccessful", "offside")):
        return "loses ball"
    if end_type == "shot" or (end_type == "pass" and pass_direction == "forward"):
        return "forward"
    if end_type == "pass" and pass_outcome == "successful":
        return "back or sideways"
    if end_type == "foul_suffered":
        return "foul won"
    return "excluded"


def outcomes(match: Match, event_ids) -> pd.DataFrame:
    """Outcomes of the given receiver possessions (event ids of player_possession events).

    Columns: match_id, event_id, end_type, pass_outcome, pass_direction, outcome,
    metres_gained, measure_end ("5 s", "stoppage" or "loss"), seconds_measured,
    stoppage_within_5s, loss_within_5s, ball_detected_at_end.
    """
    ev = match.events
    poss = ev[ev.event_type == "player_possession"].set_index("event_id")
    chain = poss.sort_values("frame_start")[["team_id", "frame_start", "frame_end", "end_type", "pass_outcome"]]
    chain = chain.assign(loses=chain.end_type.isin(["possession_loss", "clearance"])
                         | ((chain.end_type == "pass") & chain.pass_outcome.isin(["unsuccessful", "offside"])))
    stops = np.sort(ev.loc[ev.game_interruption_after.notna(), "frame_end"].to_numpy())
    ball = match.ball.set_index("frame")
    ball_x, ball_seen = ball.x, ball.is_detected.fillna(False)

    rows = []
    for eid in event_ids:
        q = poss.loc[eid]
        start = int(q.frame_start)
        limit = start + WINDOW
        k = np.searchsorted(stops, start)
        f_stop = int(stops[k]) if k < len(stops) and stops[k] <= limit else None

        after = chain[chain.frame_start > start]
        opp = after[after.team_id != q.team_id]
        losses = []
        # 1) the first possession of the attack (from the receiver on) that ends losing the ball
        own = chain[(chain.frame_start >= start) & (chain.team_id == q.team_id)]
        if len(opp):
            own = own[own.frame_start < opp.frame_start.iloc[0]]
        lost = own[own.loses]
        if len(lost) and lost.frame_end.iloc[0] <= limit:
            losses.append(int(lost.frame_end.iloc[0]))
        # 2) the opponents take the ball: end of the attack's last possession before them
        if len(opp) and opp.frame_start.iloc[0] <= limit:
            before = after[(after.team_id == q.team_id) & (after.frame_end < opp.frame_start.iloc[0])]
            losses.append(int(max([q.frame_end] + before.frame_end.tolist())))
        f_loss = min(losses) if losses else None

        candidates = {"5 s": limit, "stoppage": f_stop, "loss": f_loss}
        end_reason, end = min(((m, f) for m, f in candidates.items() if f is not None), key=lambda c: c[1])
        sign = 1 if q.attacking_side == "left_to_right" else -1
        rows.append(dict(
            match_id=match.match_id, event_id=eid, end_type=q.end_type, pass_outcome=q.pass_outcome,
            pass_direction=q.pass_direction, outcome=outcome_class(q.end_type, q.pass_outcome, q.pass_direction),
            metres_gained=sign * (ball_x.get(end, np.nan) - ball_x.get(start, np.nan)),
            measure_end=end_reason, seconds_measured=(end - start) / 10,
            stoppage_within_5s=f_stop is not None, loss_within_5s=f_loss is not None,
            ball_detected_at_end=bool(ball_seen.get(end, False))))
    return pd.DataFrame(rows)
