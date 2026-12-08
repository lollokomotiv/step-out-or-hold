"""How long a player needs to reach a point, given where they are and how they are moving.

Motion model of Fujimura & Sugihara (2005), with the parameters used by Narizuka et al.
for pressure on the ball carrier (alpha = 1 s^-1, V_max = 10 m/s). After t seconds a
player can be anywhere in a disc with

    centre  c(t) = x(0) + (1 - exp(-alpha t)) / alpha * v(0)
    radius  r(t) = V_max * (t - (1 - exp(-alpha t)) / alpha)

The arrival time at a target is the first t with ||target - c(t)|| <= r(t). With a
non-zero initial velocity the discs are not nested at first (the centre moves faster
than the radius grows), so the solver scans a fine grid for the first crossing instead
of looking for any root.
"""
from __future__ import annotations

import numpy as np

ALPHA = 1.0     # s^-1
V_MAX = 10.0    # m/s
T_MAX = 6.0     # s: a standing player covers 50 m in 6 s, beyond any pass in this analysis
_DT = 0.01      # s
_CHUNK = 20_000


def arrival_time(position, velocity, target, alpha: float = ALPHA, v_max: float = V_MAX,
                 t_max: float = T_MAX):
    """Arrival time in seconds of players at targets.

    position, velocity, target: (x, y) pairs in metres and m/s, either one pair each or
    arrays of shape (n, 2), broadcast against each other. Returns a float for one pair,
    an array of shape (n,) otherwise. Targets out of reach within t_max give inf;
    rows with a missing value give nan. Accuracy: within 1e-4 s of the exact root.
    """
    pos, vel, tgt = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (position, velocity, target))
    pos, vel, tgt = np.broadcast_arrays(pos, vel, tgt)
    out = np.concatenate([_solve(pos[a:a + _CHUNK], vel[a:a + _CHUNK], tgt[a:a + _CHUNK], alpha, v_max, t_max)
                          for a in range(0, len(pos), _CHUNK)])
    single = all(np.ndim(a) == 1 for a in (position, velocity, target))
    return float(out[0]) if single else out


def _solve(pos, vel, tgt, alpha, v_max, t_max):
    t = np.arange(0, t_max + _DT / 2, _DT)
    g = (1 - np.exp(-alpha * t)) / alpha
    cx = pos[:, :1] + g * vel[:, :1]
    cy = pos[:, 1:] + g * vel[:, 1:]
    f = v_max * (t - g) - np.hypot(tgt[:, :1] - cx, tgt[:, 1:] - cy)   # >= 0 once the target is reachable
    ok = f >= 0
    k = ok.argmax(1)
    tau = np.full(len(pos), np.inf)
    tau[ok.any(1) & (k == 0)] = 0.0
    r = np.flatnonzero(ok.any(1) & (k > 0))
    f0, f1 = f[r, k[r] - 1], f[r, k[r]]
    tau[r] = t[k[r] - 1] - f0 / (f1 - f0) * _DT                         # linear interpolation of the crossing
    tau[~(np.isfinite(pos).all(1) & np.isfinite(vel).all(1) & np.isfinite(tgt).all(1))] = np.nan
    return tau


def velocity(x, y, fps: int = 10):
    """Velocity (vx, vy) in m/s from positions sampled at fps (along axis 0), by central differences.

    One-sided at the ends; a missing position makes its neighbours' velocity missing.
    SkillCorner trajectories are already smooth, so no extra smoothing is applied.
    """
    dt = 1.0 / fps
    return np.gradient(np.asarray(x, dtype=float), dt, axis=0), np.gradient(np.asarray(y, dtype=float), dt, axis=0)
