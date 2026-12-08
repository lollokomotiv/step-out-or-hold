"""Tests for the arrival-time model (Fujimura & Sugihara motion model, as used by Narizuka et al.).

Cases with a known answer, independent of SkillCorner data:

    c(t) = x(0) + (1 - exp(-a t)) / a * v(0)
    r(t) = V_max * (t - (1 - exp(-a t)) / a)

The arrival time at x is the first t with ||x - c(t)|| <= r(t).
"""
import math

import numpy as np
import pytest

from step_out_or_hold.arrival import ALPHA, V_MAX, arrival_time, velocity

TOL = 1e-4


def test_parameters_are_the_published_ones():
    assert ALPHA == 1.0 and V_MAX == 10.0


@pytest.mark.parametrize("d, expected", [(1, 0.483183), (5, 1.198290), (10, 1.841406), (20, 2.947531)])
def test_standing_player_reference_values(d, expected):
    assert arrival_time((0, 0), (0, 0), (d, 0)) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("d", [0.3, 2, 7, 15, 35])
def test_standing_player_solves_the_model_equation(d):
    t = arrival_time((0, 0), (0, 0), (0, d))
    assert abs(V_MAX * (t - (1 - math.exp(-ALPHA * t)) / ALPHA) - d) < 1e-3


def test_zero_distance_is_zero_time():
    assert arrival_time((3, -2), (0, 0), (3, -2)) == 0.0


def test_increasing_in_distance():
    times = [arrival_time((0, 0), (0, 0), (d, 0)) for d in [0.5, 1, 2, 5, 10, 20, 40]]
    assert all(a < b for a, b in zip(times, times[1:]))


def test_running_towards_is_faster_sideways_in_between_away_is_slower():
    towards = arrival_time((0, 0), (5, 0), (10, 0))
    sideways = arrival_time((0, 0), (0, 5), (10, 0))
    away = arrival_time((0, 0), (-5, 0), (10, 0))
    assert towards < arrival_time((0, 0), (0, 0), (10, 0)) < away
    assert towards < sideways < away


def test_invariant_to_translation_and_rotation():
    a = arrival_time((0, 0), (2, 1), (8, 3))
    assert arrival_time((30, -20), (2, 1), (38, -17)) == pytest.approx(a, abs=TOL)
    ang = math.radians(37)
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    pos, vel, tgt = np.array([1.0, 2.0]), np.array([3.0, -1.0]), np.array([9.0, 6.0])
    assert arrival_time(R @ pos, R @ vel, R @ tgt) == pytest.approx(arrival_time(pos, vel, tgt), abs=TOL)


def test_vectorised_rows_match_single_calls():
    pos = np.array([[0, 0], [10, 5], [-3, 2]], float)
    vel = np.array([[0, 0], [-4, 0], [1, 6]], float)
    tgt = np.array([[5, 0], [0, 0], [-3, 12]], float)
    many = arrival_time(pos, vel, tgt)
    assert many.shape == (3,)
    assert many == pytest.approx([arrival_time(p, v, t) for p, v, t in zip(pos, vel, tgt)])


def test_out_of_reach_is_inf_and_missing_input_is_nan():
    assert arrival_time((0, 0), (0, 0), (100, 0)) == np.inf          # beyond t_max = 6 s
    assert np.isnan(arrival_time((np.nan, 0), (0, 0), (5, 0)))


def test_velocity_uniform_motion_and_standing_still():
    t = np.arange(30) / 10
    vx, vy = velocity(2.0 * t + 5, -1.5 * t + 1, fps=10)
    assert np.allclose(vx, 2.0) and np.allclose(vy, -1.5)
    vx, vy = velocity(np.full(20, 12.0), np.full(20, -3.0))
    assert np.allclose(vx, 0) and np.allclose(vy, 0) and len(vx) == 20
