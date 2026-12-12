"""Exit opportunities: every defender at the moment a completed pass is released.

SkillCorner records who presses (on-ball engagements), not who could have pressed and held
instead: a defender who stays in position produces no event. To compare stepping out with
holding, we photograph every outfield defender at the release of each completed pass and
measure how long they would need to reach the point where the receiver controls the ball
(the arrival time). Whether and when they stepped out comes from the engagements.

Why the release and not the reception: most engagements start while the ball is still in
the air, so at the reception a defender's position already reflects the choice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .arrival import arrival_time, velocity
from .data import Match

EXIT_TYPES = ("pressure", "pressing", "counter_press", "recovery_press")
CONTEXT = ["attacking_side", "channel_start", "third_start", "pass_direction_received",
           "team_in_possession_phase_type", "game_state", "minute_start"]


def exit_opportunities(match: Match) -> pd.DataFrame:
    """One row per outfield defender and completed pass in open play.

    Perimeter: a successful pass to a teammate who is not the goalkeeper, no stoppage
    before the pass, receiver tracked at the reception. Defenders: outfield players of the
    other team who are tracked at the release.

    Columns: match_id, event_id (the receiver's possession), defender_id, defending_team_id,
    attacking_team_id; at the release: x, y, vx, vy, detected, passer_x/y, receiver_x/y/vx/vy,
    receiver_detected; target_x/y (receiver at the reception); release_frame, reception_frame,
    possession_end_frame, flight_time (s), first_time; exits (an exit engagement on the
    receiver's possession), exit_start_frame, exit_type (the first one), exits_in_flight
    (it starts by the reception); arrival_time (s), distance_to_target (m); the receiver
    possession's context (CONTEXT).
    """
    k = _kinematics(match)
    team = {p["id"]: p["team_id"] for p in match.meta["players"]}
    goalkeepers = {p["id"] for p in match.meta["players"] if p["player_role"]["acronym"] == "GK"}
    ev = match.events
    eng = ev[ev.event_type == "on_ball_engagement"]
    first_exit = (eng[eng.event_subtype.isin(EXIT_TYPES)].sort_values("frame_start")
                  .groupby(["associated_player_possession_event_id", "player_id"])[["frame_start", "event_subtype"]]
                  .first())
    first_exit = dict(zip(first_exit.index, first_exit.itertuples(index=False)))
    poss = ev[ev.event_type == "player_possession"].sort_values(["period", "frame_start"]).reset_index(drop=True)

    rows = []
    for p, q in zip(poss.iloc[:-1].itertuples(), poss.iloc[1:].itertuples()):
        if p.end_type != "pass" or pd.notna(p.game_interruption_before) or q.period != p.period:
            continue
        if q.team_id != p.team_id or p.pass_outcome != "successful" or q.player_position == "GK":
            continue
        ir, ig = int(p.frame_end) - k.f0, int(q.frame_start) - k.f0
        jr, jp = k.col.get(q.player_id), k.col.get(p.player_id)
        if jr is None or not np.isfinite(k.X[ig, jr]):
            continue
        passer = (k.X[ir, jp], k.Y[ir, jp]) if jp is not None else (np.nan, np.nan)
        common = dict(match_id=match.match_id, event_id=q.event_id, attacking_team_id=q.team_id,
                      passer_x=passer[0], passer_y=passer[1],
                      receiver_x=k.X[ir, jr], receiver_y=k.Y[ir, jr], receiver_vx=k.VX[ir, jr],
                      receiver_vy=k.VY[ir, jr], receiver_detected=bool(k.D[ir, jr]),
                      target_x=k.X[ig, jr], target_y=k.Y[ig, jr],
                      release_frame=int(p.frame_end), reception_frame=int(q.frame_start),
                      possession_end_frame=int(q.frame_end), flight_time=(q.frame_start - p.frame_end) / 10,
                      first_time=q.frame_start == q.frame_end, **{c: getattr(q, c) for c in CONTEXT})
        for d, t in team.items():
            if t == q.team_id or d in goalkeepers or d not in k.col or not np.isfinite(k.X[ir, k.col[d]]):
                continue
            j, u = k.col[d], first_exit.get((q.event_id, d))
            rows.append(dict(common, defender_id=d, defending_team_id=t, x=k.X[ir, j], y=k.Y[ir, j],
                             vx=k.VX[ir, j], vy=k.VY[ir, j], detected=bool(k.D[ir, j]),
                             exits=u is not None, exit_start_frame=u.frame_start if u else np.nan,
                             exit_type=u.event_subtype if u else None))

    P = pd.DataFrame(rows)
    if P.empty:
        return P
    P["arrival_time"] = arrival_time(P[["x", "y"]].to_numpy(), P[["vx", "vy"]].to_numpy(),
                                     P[["target_x", "target_y"]].to_numpy())
    P["distance_to_target"] = np.hypot(P.x - P.target_x, P.y - P.target_y)
    P["exits_in_flight"] = P.exits & (P.exit_start_frame <= P.reception_frame)
    return P


class _Kinematics:
    """Frame × player arrays: position, velocity, detection; f0 is the first frame."""

    def __init__(self, f0, col, X, Y, VX, VY, D):
        self.f0, self.col, self.X, self.Y, self.VX, self.VY, self.D = f0, col, X, Y, VX, VY, D


def _kinematics(match: Match) -> _Kinematics:
    f0 = int(match.ball.frame.min())
    n = int(match.ball.frame.max()) - f0 + 1
    period = np.zeros(n, dtype=int)
    period[match.ball.frame.to_numpy() - f0] = match.ball.period.fillna(0).to_numpy(int)
    ids = np.sort(match.players.player_id.unique())
    col = {int(pid): j for j, pid in enumerate(ids)}
    i = match.players.frame.to_numpy() - f0
    j = np.searchsorted(ids, match.players.player_id.to_numpy())
    X, Y = np.full((n, len(ids)), np.nan), np.full((n, len(ids)), np.nan)
    D = np.zeros((n, len(ids)), dtype=bool)
    X[i, j], Y[i, j], D[i, j] = match.players.x, match.players.y, match.players.is_detected
    VX, VY = np.full_like(X, np.nan), np.full_like(Y, np.nan)
    for per in np.unique(period[period > 0]):            # velocities never cross the half-time break
        rows = np.flatnonzero(period == per)
        a, b = rows[0], rows[-1] + 1
        if b - a >= 2:
            VX[a:b], VY[a:b] = velocity(X[a:b], Y[a:b])
    return _Kinematics(f0, col, X, Y, VX, VY, D)


# --- From defender rows to situations -------------------------------------------------

MAIN_EXIT_TYPES = ("pressure", "pressing")
DISTANCE_THRESHOLD = 15.8     # m, robustness variant A: "could step out" by distance, without velocity.
                              # 90th percentile of the distance to the reception point among the same
                              # exits that calibrate the arrival-time threshold (open data at DATA_COMMIT)
RECEIVER_MOVING = 1.0         # m/s along the goal axis: below -1 retreating, above +1 advancing
_RARE_PHASES = {"chaotic", "direct", "disruption", "set_play", "transition", "quick_break"}


def calibrate_threshold(pairs: pd.DataFrame, relative: bool = False) -> float:
    """90th percentile of the arrival time among pressure/pressing exits that start in flight.

    relative=True (robustness variant G): of arrival time minus flight time instead.
    """
    ref = pairs.exits_in_flight & pairs.exit_type.isin(MAIN_EXIT_TYPES)
    value = pairs.arrival_time - pairs.flight_time if relative else pairs.arrival_time
    return float(value[ref].quantile(0.9))


def situations(pairs: pd.DataFrame, threshold: float | None = None, *, in_metres: bool = False,
               relative: bool = False, exit_types=MAIN_EXIT_TYPES, already_counts: bool = False) -> pd.DataFrame:
    """One row per pass with at least one defender who could step out.

    A defender could step out if their arrival time is below the threshold (2.18 s on the
    open data at DATA_COMMIT, calibrated from `pairs` when not given). A new exit is a pressure or pressing
    engagement that starts during the flight, more than 2 frames after the release (earlier
    starts were already running when the ball left: SkillCorner opens them at +2 frames).

    group: "step out" = at least one new exit by a defender who could step out, and no exit
    already running or of another type (further new exits, by anyone, keep the pass in this
    group); "mixed" = the same new exit plus an exit already running or of another type;
    "hold" = no exit of any kind during the flight; "excluded" = no new exit by a defender
    who could step out, but some other exit (already running, another type, or a new exit
    by a defender above the threshold).

    The keyword arguments are the robustness variants: in_metres (A), already_counts (B),
    exit_types with all four types (D), relative (G, threshold on arrival minus flight time).
    """
    P = pairs.copy()
    if threshold is None:
        threshold = DISTANCE_THRESHOLD if in_metres else calibrate_threshold(P, relative)
    running = P.exits_in_flight & (P.exit_start_frame - P.release_frame <= 2)
    of_type = P.exits_in_flight & P.exit_type.isin(exit_types)
    new = of_type if already_counts else of_type & ~running
    P["exit_kind"] = np.select([new, running, P.exits_in_flight], ["new", "running", "other"], "none")
    if in_metres:
        P["could"] = P.distance_to_target < threshold
    elif relative:
        P["could"] = P.arrival_time - P.flight_time < threshold
    else:
        P["could"] = P.arrival_time < threshold
    P["new_below"] = (P.exit_kind == "new") & P.could
    P["other_exit"] = P.exit_kind.isin(["running", "other"])
    P["new_above"] = (P.exit_kind == "new") & ~P.could
    P["detected_if_could"] = P.detected | ~P.could

    first = ["defending_team_id", "attacking_team_id", "target_x", "target_y", "passer_x", "passer_y",
             "receiver_x", "receiver_y", "receiver_vx", "receiver_vy", "receiver_detected", "flight_time",
             *CONTEXT]
    g = P.groupby(["match_id", "event_id"])
    S = g[first].first().join(g.agg(
        new_below=("new_below", "any"), other_exit=("other_exit", "any"), new_above=("new_above", "any"),
        any_could=("could", "any"), fastest_arrival_time=("arrival_time", "min"), n_could=("could", "sum"),
        share_defenders_detected=("detected", "mean"),
        candidates_all_detected=("detected_if_could", "all"))).reset_index()
    S = S[S.any_could].drop(columns="any_could").reset_index(drop=True)
    S["group"] = np.select(
        [S.new_below & ~S.other_exit, S.new_below & S.other_exit, ~S.other_exit & ~S.new_above],
        ["step out", "mixed", "hold"], "excluded")

    # confounders, known at the release
    sign = np.where(S.attacking_side == "left_to_right", 1, -1)
    S["depth"] = sign * S.target_x                       # + towards the goal of the defending team
    S["distance_from_centre"] = S.target_y.abs()
    S["pass_length"] = np.hypot(S.target_x - S.passer_x, S.target_y - S.passer_y)
    to_passer = np.hypot(S.passer_x - S.receiver_x, S.passer_y - S.receiver_y)
    S["receiver_speed"] = np.hypot(S.receiver_vx, S.receiver_vy)
    S["receiver_towards_ball"] = (S.receiver_vx * (S.passer_x - S.receiver_x)
                                  + S.receiver_vy * (S.passer_y - S.receiver_y)) / to_passer
    S["receiver_towards_goal"] = sign * S.receiver_vx
    S["receiver_distance_to_target"] = np.hypot(S.target_x - S.receiver_x, S.target_y - S.receiver_y)
    phase = S.team_in_possession_phase_type
    S["phase"] = phase.where(~phase.isin(_RARE_PHASES), "other")
    S["defending_game_state"] = S.game_state.map({"winning": "behind", "losing": "ahead", "drawing": "level"})

    # situation types, fixed before the results
    S["receiver_type"] = np.select([S.receiver_towards_goal < -RECEIVER_MOVING,
                                    S.receiver_towards_goal > RECEIVER_MOVING], ["retreating", "advancing"], "static")
    S["corridor"] = np.where(S.channel_start.str.startswith("wide"), "wide", "central")
    S["build_up"] = phase == "build_up"
    return S
