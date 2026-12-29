"""Physics checked against closed-form answers, not against saved simulator output."""

import numpy as np
import pytest

from blindflight.dynamics import QuadParams, Quadrotor, QuadState

DT = 0.004
CALM = np.zeros(3)


def fly(quad, state, command, seconds, wind=CALM, dt=DT):
    for _ in range(round(seconds / dt)):
        state = quad.step(state, command, wind, dt)
    return state


def test_free_fall_without_drag_matches_half_g_t_squared():
    end = fly(Quadrotor(QuadParams(drag=0.0)), QuadState(), np.zeros(4), 2.0)
    assert end.position[2] == pytest.approx(-0.5 * 9.81 * 2.0**2, rel=1e-6)


def test_terminal_velocity_is_where_drag_equals_weight():
    p = QuadParams()
    end = fly(Quadrotor(p), QuadState(), np.zeros(4), 20.0)
    assert end.velocity[2] == pytest.approx(-np.sqrt(p.mass * 9.81 / p.drag), rel=1e-3)


def test_hover_thrust_holds_position():
    p = QuadParams()
    hover = np.full(4, p.mass * 9.81 / 4)
    end = fly(Quadrotor(p), QuadState(motor_thrust=hover.copy()), hover, 5.0)
    assert np.allclose(end.position, 0, atol=1e-9)


def test_motor_reaches_63_percent_after_one_time_constant():
    p = QuadParams()
    end = fly(Quadrotor(p), QuadState(), np.full(4, 2.0), p.motor_time_constant, dt=0.001)
    assert end.motor_thrust[0] == pytest.approx(2.0 * (1 - np.exp(-1)), rel=1e-4)


@pytest.mark.parametrize("motors, axis", [([1, 0, 1, 0], 0), ([0, 0, 1, 1], 1), ([1, 0, 0, 1], 2)])
def test_each_motor_pair_turns_only_its_own_axis_positively(motors, axis):
    thrust = np.array(motors, dtype=float)
    end = fly(Quadrotor(), QuadState(motor_thrust=thrust.copy()), thrust, 0.02)
    assert end.body_rates[axis] > 0
    assert np.allclose(np.delete(end.body_rates, axis), 0, atol=1e-9)


def test_tumbling_without_torque_conserves_angular_momentum():
    p = QuadParams(drag=0.0)
    inertia = np.array(p.inertia)
    start = QuadState(body_rates=np.array([3.0, 1.0, 5.0]))
    end = fly(Quadrotor(p), start, np.zeros(4), 3.0)
    before = start.rotation @ (inertia * start.body_rates)
    after = end.rotation @ (inertia * end.body_rates)
    assert np.allclose(before, after, rtol=1e-4)


def test_accelerometer_reads_g_in_hover_and_zero_in_free_fall():
    quad = Quadrotor()
    hover = QuadState(motor_thrust=np.full(4, quad.params.mass * 9.81 / 4))
    assert np.allclose(quad.specific_force(hover, CALM), [0, 0, 9.81])
    assert np.allclose(quad.specific_force(QuadState(), CALM), 0)
