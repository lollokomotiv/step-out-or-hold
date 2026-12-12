"""The two figures of the README, in the SkillCorner visual style (skillcornerviz colours).

effects_figure: the effect of stepping out on how the receiver's possession ends and on the
metres the attack gains. Every number comes from the estimates; every sentence in the title
and under the panels is written only when the intervals support it, and the axes grow to
hold every interval.

opportunity_figure: two passes where a defender could step out, one where he does and one
where he holds, with the zone he can reach in time drawn on the pitch.
"""
from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from mplsoccer import Pitch

from .arrival import arrival_time
from .data import Match
from .estimate import Effects
from .opportunities import MAIN_EXIT_TYPES, situations

# The two passes of who_could_step_out.png: (match_id, event_id of the receiver's possession)
EXAMPLES = {"step out": (2006229, "8_897"), "hold": (1886347, "8_974")}

# Font, from the files shipped with skillcornerviz: Roboto (Apache 2.0). skillcornerviz also
# ships Shentox, SkillCorner's own font, which is proprietary.
FONT = "Roboto"

# SkillCorner palette (skillcornerviz.utils.skillcorner_colors, constants)
INK = "#001400"
MUTED = "#6B6F6A"
GREEN = "#00C800"          # physical pitch, base
GREEN_TEXT = "#008000"     # 40% shadow
GREEN_DARK = "#003800"     # 80% shadow
GREEN_LIGHT = "#99E59A"    # 40% tint
GREEN_TINT = "#CDF3CD"     # 20% tint

# mark colour, label colour
_STYLE = {"all": (GREEN_DARK, GREEN_DARK), "central": (GREEN, GREEN_TEXT), "wide": (GREEN_LIGHT, MUTED),
          "retreating": (GREEN_DARK, INK), "static": (GREEN_DARK, INK), "advancing": (GREEN_DARK, INK)}
_NAMES = {"all": "All passes", "central": "Central", "wide": "Wide",
          "retreating": "Retreating", "static": "Static", "advancing": "Advancing"}


def use_font() -> None:
    """Register FONT from the skillcornerviz resources; keep matplotlib's default if it is missing."""
    try:
        folder = files("skillcornerviz") / "resources" / FONT
        for f in folder.iterdir():
            if f.name.endswith((".ttf", ".otf")):
                font_manager.fontManager.addfont(str(f))
        plt.rcParams["font.family"] = FONT
    except (ModuleNotFoundError, FileNotFoundError):
        pass


def effects_figure(effects: Effects, n_matches: int) -> plt.Figure:
    """Balls won x forward plays prevented (left), metres denied by area and by receiver movement (right).

    Everything is drawn so that right and up mean better for the defence: balls won are the
    effect on "loses ball", forward plays prevented and metres denied are minus the effect.
    """
    use_font()
    E = effects.effects.set_index(["outcome", "group"])

    def get(outcome, group, sign=1, scale=1):
        r = E.loc[(outcome, group)]
        lo, hi = sorted(sign * scale * np.array([r.ci_low, r.ci_high]))
        return sign * scale * r.estimate, lo, hi

    fig = plt.figure(figsize=(11, 6.6), facecolor="white")
    left = fig.add_gridspec(1, 1, left=0.075, right=0.48998, top=0.71, bottom=0.145)
    right = fig.add_gridspec(2, 1, hspace=0.62, left=0.65, right=0.975, top=0.635, bottom=0.145)
    ax = fig.add_subplot(left[0])
    top, bottom = fig.add_subplot(right[0]), fig.add_subplot(right[1])

    # left: how the receiver's possession ends; the square grows to hold every interval
    quadrant = ["wide", "all", "central"]
    extent = max(max(abs(v) for v in get("loses ball", g, 1, 100) + get("forward", g, -1, 100)) for g in quadrant)
    L = max(12, int(np.ceil(extent)) + 2)
    ax.add_patch(plt.Rectangle((0, 0), L, L, color=GREEN_TINT, alpha=0.45, lw=0, zorder=0))
    ax.axhline(0, color=INK, lw=1, ls="--", alpha=0.6, zorder=1)
    ax.axvline(0, color=INK, lw=1, ls="--", alpha=0.6, zorder=1)
    ax.text(L - 0.5, L - 0.5, "Stepping out\npays off", ha="right", va="top", color=GREEN_TEXT, fontsize=13.5,
            weight="bold")
    ax.text(-L + 0.5, -L + 0.6, "Stepping out\nbackfires", ha="left", va="bottom", color=MUTED, fontsize=13.5,
            weight="bold", alpha=0.8)
    for g, side in zip(quadrant, ["left", "right", "right"]):
        mark, label = _STYLE[g]
        x, xl, xh = get("loses ball", g, 1, 100)
        y, yl, yh = get("forward", g, -1, 100)
        ax.plot([xl, xh], [y, y], color=mark, lw=4, solid_capstyle="round", zorder=2)
        ax.plot([x, x], [yl, yh], color=mark, lw=4, solid_capstyle="round", zorder=2)
        ax.scatter(x, y, s=190, color=mark, edgecolor="white", lw=2, zorder=3)
        ax.text(xh + 0.4 if side == "right" else xl - 0.4, y, _NAMES[g], ha="left" if side == "right" else "right",
                va="center", fontsize=13, weight="bold", color=label, zorder=4)
    ax.set(xlim=(-L, L), ylim=(-L, L))
    ax.set_aspect("equal")
    ticks = list(range(-5 * (L // 5), 5 * (L // 5) + 1, 5))
    ax.set_xticks(ticks, [_signed(v, 0) for v in ticks])
    ax.set_yticks(ticks, [_signed(v, 0) for v in ticks])
    _clean(ax)
    ax.grid(color=INK, alpha=0.2, lw=0.5, ls="--")
    ax.set_xlabel("Balls won by the defence, points", fontsize=11.5, color=INK, labelpad=8)
    ax.set_ylabel("Forward plays prevented, points", fontsize=11.5, color=INK, labelpad=4)
    ax.set_title("How the receiver's possession ends", loc="left", fontsize=14.5, weight="bold", color=INK, pad=24)
    if all(_excludes_zero(E.loc[(o, "wide - central")]) for o in ("loses ball", "forward")):
        ax.text(0, 1.025, "Central and wide differ beyond noise on both axes", transform=ax.transAxes,
                fontsize=10.5, color=MUTED)

    # right: metres denied, two panels on one scale that holds every interval, labels and bracket
    by_area, by_movement = ["all", "central", "wide"], ["retreating", "static", "advancing"]
    denied = {g: get("metres", g, -1) for g in by_area + by_movement}
    right_end = max(11, max(denied[g][2] for g in by_area) + 3.5, max(denied[g][2] for g in by_movement) + 4)
    left_end = min(-1, min(v[1] for v in denied.values()) - 1)
    _metres_panel(top, by_area, "By area", denied)
    labels = _metres_panel(bottom, by_movement, "By the receiver's movement", denied)
    # metres gained, retreating minus advancing = metres denied, advancing minus retreating
    d, dl, dh = get("metres", "retreating - advancing")
    bracket = bottom.plot([], [], color=MUTED, lw=1, clip_on=False)[0]
    note = bottom.text(0, 1, f"{_signed(d)} m\n[{_signed(dl)}, {_signed(dh)}]\nadvancing\n− retreating",
                       va="center", fontsize=9.5, color=MUTED)
    _fit_bracket(fig, (top, bottom), labels, bracket, note, left_end, right_end)
    bottom.set_xlabel("Metres denied to the attack, up to 5 s after the reception", fontsize=11.5, color=INK,
                      labelpad=8)
    fig.text(0.65, 0.755, "Territory", fontsize=14.5, weight="bold", color=INK)
    if all(v[1] > 0 for v in denied.values()):
        fig.text(0.65, 0.722, "Every estimate above zero, every interval too", fontsize=10.5, color=MUTED)

    # header and footer
    fig.text(0.04, 0.955, _title(E, denied), fontsize=20, weight="bold", color=INK, va="top", linespacing=1.15)
    fig.text(0.04, 0.845, "Effect of a defender stepping out while the pass is in flight, against holding his "
             "position, at equal situation.", fontsize=11.5, color=MUTED, va="top")
    s = effects.summary.set_index("outcome").loc["metres"]
    passes = int(s.n + s.outside_overlap)
    fig.text(0.04, 0.022, f"Dot: estimate (AIPW). Line: 95% interval, bootstrap over matches. {passes:,} passes, "
             f"{n_matches} A-League 2024/25 matches, SkillCorner open data.", fontsize=9, color=MUTED, va="bottom")
    return fig


def _title(E, denied) -> str:
    """Headline with only the claims the intervals support."""
    everywhere = denied["central"][1] > 0 and denied["wide"][1] > 0
    central_only = E.loc[("loses ball", "central")].ci_low > 0 and E.loc[("loses ball", "wide")].ci_low <= 0
    metres = f"Stepping out denies the attack {denied['all'][0]:.0f} metres everywhere"
    if everywhere and central_only:
        return f"{metres},\nbut wins the ball only in central areas"
    if everywhere:
        return metres
    if central_only:
        return "Stepping out wins the ball only in central areas"
    return "What stepping out changes, central and wide"


# dark theme of who_could_step_out.png (skillcornerviz digital pitch greens)
_BG, _LINES, _SOFT, _FG = "#001400", "#1D4A28", "#A9B8AC", "white"
_DEFENDER, _ATTACKER, _HIGHLIGHT = "#1A8036", "#D9D9D6", "#32FE6B"
_ZONE = (0.196, 0.996, 0.42)


def opportunity_figure(pairs: pd.DataFrame, threshold: float, matches: Mapping[int, Match]) -> plt.Figure:
    """The two EXAMPLES, at the moment the pass leaves.

    pairs: exit_opportunities of (at least) the two example passes. threshold: the arrival
    time below which a defender could step out. matches: the two example matches, by id.
    The green zone is where the fastest defender can arrive within the threshold; the
    receiver is inside it in both passes. Raises ValueError if an example is no longer a
    situation of its group (different data or threshold).
    """
    use_font()
    keys = list(EXAMPLES.values())
    P = pairs.set_index(["match_id", "event_id"]).loc[keys].reset_index()
    S = situations(P, threshold).set_index(["match_id", "event_id"])
    for group, key in EXAMPLES.items():
        if key not in S.index or S.loc[key, "group"] != group:
            raise ValueError(f"example {key} is not a '{group}' situation with threshold {threshold:.2f} s")

    fig = plt.figure(figsize=(12, 6.6), facecolor=_BG)
    grid = fig.add_gridspec(1, 2, wspace=0.06, left=0.03, right=0.97, top=0.70, bottom=0.07)
    step_out = P[(P.match_id == EXAMPLES["step out"][0]) & (P.event_id == EXAMPLES["step out"][1])]
    hold = P[(P.match_id == EXAMPLES["hold"][0]) & (P.event_id == EXAMPLES["hold"][1])]
    fastest = step_out.loc[step_out.arrival_time.idxmin()]   # the defender drawn and labelled
    if not (fastest.exits_in_flight and fastest.exit_type in MAIN_EXIT_TYPES and fastest.arrival_time < threshold):
        raise ValueError(f"in example {EXAMPLES['step out']} the fastest defender is not the one who steps out")
    delay = (fastest.exit_start_frame - fastest.release_frame) / 10
    left = _example_panel(fig.add_subplot(grid[0]), step_out, matches[EXAMPLES["step out"][0]], threshold,
                          "Steps out", f"He presses the receiver {delay:.1f} s after the release", label_above=True)
    right = _example_panel(fig.add_subplot(grid[1]), hold, matches[EXAMPLES["hold"][0]], threshold,
                           "Holds", "He keeps his position: nobody steps out", label_above=False)

    fig.text(0.03, 0.955, "Same chance, two decisions", color=_FG, fontsize=21, va="top", weight="bold")
    fig.text(0.03, 0.885, "Green zone: where the defender can get in time to step out, from his position and "
             "running speed as the pass leaves.\nIn both passes the receiver is inside it. On the left the "
             "defender steps out, on the right he holds.", color=_SOFT, fontsize=11, va="top", linespacing=1.5)
    fig.text(0.97, 0.965, "SkillCorner open data · A-League 2024/25", color=_SOFT, fontsize=9, ha="right",
             va="top")
    flights = {f"{left:.1f}", f"{right:.1f}"}
    flight = f"pass in flight, {flights.pop()} s" if len(flights) == 1 else "pass in flight"
    handles = [Line2D([], [], ls="", marker="o", ms=9, color=_DEFENDER, mec=_BG, label="defenders"),
               Line2D([], [], ls="", marker="o", ms=9, color=_ATTACKER, mec=_BG, label="attackers"),
               Line2D([], [], ls="", marker="o", ms=10, color=_HIGHLIGHT, mec=_BG, label="defender who could step out"),
               Line2D([], [], color=_HIGHLIGHT, lw=3, label="his run during the flight"),
               Line2D([], [], color=_FG, lw=1.6, ls=(0, (4, 3)), label=flight),
               Line2D([], [], color=_SOFT, lw=2, alpha=0.6, label="tail: last 0.5 s of movement")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.025, 0.0), ncol=6, frameon=False,
               labelcolor=_SOFT, fontsize=10, handlelength=1.8, columnspacing=1.6)
    return fig


def _example_panel(ax, rows, match, threshold, head, sub, label_above) -> float:
    """One example on the pitch, attacking left to right. Returns the flight time of the pass."""
    halo = [patheffects.withStroke(linewidth=3, foreground=_BG)]
    r0 = rows.iloc[0]
    release, reception = int(r0.release_frame), int(r0.reception_frame)
    team = {p["id"]: p["team_id"] for p in match.meta["players"]}
    s = 1.0 if r0.attacking_side == "left_to_right" else -1.0
    Pitch(pitch_type="skillcorner", pitch_length=match.meta["pitch_length"], pitch_width=match.meta["pitch_width"],
          pitch_color=_BG, line_color=_LINES, linewidth=1.3, goal_type="box", line_zorder=1).draw(ax=ax)
    tx, ty, px, py = s * r0.target_x, s * r0.target_y, s * r0.passer_x, s * r0.passer_y
    x0 = min(px, tx) - 7
    xlim, ylim = (x0, x0 + 50), (ty - 19, ty + 19)

    # zone the fastest defender reaches within the threshold, darker where he arrives sooner
    gx, gy = np.meshgrid(np.linspace(*xlim, 400), np.linspace(*ylim, 300))
    c = rows.loc[rows.arrival_time.idxmin()]
    T = arrival_time(np.array([s * c.x, s * c.y]), np.array([s * c.vx, s * c.vy]),
                     np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    levels = np.linspace(0, threshold, 60)
    alphas = np.linspace(0.30, 0.054, len(levels) - 1)
    ax.contourf(gx, gy, T, levels=levels, colors=[(*_ZONE, a) for a in alphas], zorder=2,
                antialiased=True)
    ax.contour(gx, gy, T, levels=[threshold], colors=[_HIGHLIGHT], linewidths=2.0, zorder=2)

    pl = match.players
    at_release = pl[pl.frame == release].set_index("player_id")
    before = pl[pl.frame == release - 5].set_index("player_id")      # 0.5 s earlier: where he comes from
    run = pl[(pl.frame >= release) & (pl.frame <= reception) & (pl.player_id == c.defender_id)].sort_values("frame")
    ax.annotate("", xy=(tx, ty), xytext=(px, py), zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=_FG, lw=1.6, ls=(0, (4, 3)), mutation_scale=15,
                                shrinkA=7, shrinkB=9))
    for pid, p in at_release.iterrows():
        colour = _HIGHLIGHT if pid == c.defender_id else (_DEFENDER if team.get(pid) != r0.attacking_team_id
                                                           else _ATTACKER)
        x, y = s * p.x, s * p.y
        if pid in before.index:
            ax.plot([s * before.loc[pid].x, x], [s * before.loc[pid].y, y], color=colour, lw=2, alpha=0.35,
                    solid_capstyle="round", zorder=4)
        ax.scatter(x, y, s=150 if pid == c.defender_id else 95, color=colour, edgecolor=_BG, linewidth=1.6, zorder=6)
    xs, ys = s * run.x.to_numpy(), s * run.y.to_numpy()
    ax.plot(xs, ys, color=_HIGHLIGHT, lw=3, solid_capstyle="round", zorder=5)
    if np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) > 1.5:
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color=_HIGHLIGHT, lw=3, mutation_scale=18))
    ax.scatter(tx, ty, s=330, facecolor="none", edgecolor=_FG, lw=1.8, zorder=7)

    ax.text(tx - 1.8, ty - 0.3, "receiver", color=_FG, fontsize=10, ha="right", va="top", path_effects=halo,
            zorder=8)
    ax.text(s * c.x, s * c.y + (1.9 if label_above else -2.4), f"{c.arrival_time:.1f} s to the receiver",
            va="center", ha="center", color=_HIGHLIGHT, fontsize=10.5, weight="bold", path_effects=halo, zorder=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.text(0, 1.10, head, transform=ax.transAxes, color=_FG, fontsize=17, weight="bold")
    ax.text(0, 1.035, sub, transform=ax.transAxes, color=_SOFT, fontsize=10.5)
    return float(r0.flight_time)


def _metres_panel(ax, groups, title, denied):
    """One row per group, estimate and interval of the metres denied; returns the value labels."""
    ax.axvline(0, color=INK, lw=1, ls="--", alpha=0.6, zorder=1)
    labels = []
    for k, g in enumerate(groups):
        mark, label = _STYLE[g]
        y = len(groups) - 1 - k
        m, lo, hi = denied[g]
        ax.plot([lo, hi], [y, y], color=mark, lw=4, solid_capstyle="round", zorder=2)
        ax.scatter(m, y, s=150, color=mark, edgecolor="white", lw=2, zorder=3)
        labels.append(ax.text(hi + 0.3, y, f"{_signed(m)} m", ha="left", va="center", fontsize=11, weight="bold",
                              color=label))
    ax.set_yticks(range(len(groups))[::-1], [_NAMES[g] for g in groups])
    ax.set_ylim(-0.6, len(groups) - 0.4)
    _clean(ax)
    for tick, g in zip(ax.get_yticklabels(), groups):
        tick.set_color(_STYLE[g][1])
        tick.set_fontweight("bold")
        tick.set_fontsize(12)
    ax.tick_params(axis="y", pad=8)
    ax.grid(axis="x", color=INK, alpha=0.2, lw=0.5, ls="--")
    ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK, pad=8)
    return labels


def _fit_bracket(fig, panels, labels, bracket, note, left_end, right_end, gap=6, margin=16):
    """Bracket just right of the value labels, its note inside the figure: widen the metres scale until both fit.

    Text has a fixed size in pixels and the scale is in metres, so the fit is measured on the drawn figure, which
    keeps it right whatever the font.
    """
    for _ in range(20):
        ticks = list(range(int(np.ceil(left_end / 2)) * 2, int(np.floor(right_end / 2)) * 2 + 1, 2))
        for ax in panels:
            ax.set_xlim(left_end, right_end)
            ax.set_xticks(ticks, [_signed(v, 0) for v in ticks])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax = panels[-1]
        to_data = ax.transData.inverted()
        edge = max(t.get_window_extent(renderer).x1 for t in labels) + gap
        xb, tip = (to_data.transform((edge + dx, 0))[0] for dx in (gap, 0))
        bracket.set_data([tip, xb, xb, tip], [2, 2, 0, 0])
        note.set_x(to_data.transform((edge + 2 * gap, 0))[0])
        overflow = note.get_window_extent(renderer).x1 - (fig.bbox.width - margin)
        if overflow <= 0:
            return
        metres_per_pixel = (right_end - left_end) / ax.get_window_extent(renderer).width
        right_end += max(0.25, overflow * metres_per_pixel)


def _clean(ax):
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, labelsize=10, length=0)


def _excludes_zero(row) -> bool:
    return row.ci_low > 0 or row.ci_high < 0


def _signed(v, digits=1) -> str:
    if digits == 0 and v == 0:
        return "0"
    return f"{v:+.{digits}f}".replace("-", "−")
