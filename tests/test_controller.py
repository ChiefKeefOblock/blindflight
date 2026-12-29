import numpy as np
import pytest

from blindflight.controller import Controller, attitude_from_thrust
from blindflight.dynamics import QuadParams, Quadrotor, QuadState


@pytest.fixture
def controller():
    return Controller(QuadParams())


def test_mixer_delivers_the_requested_thrust_and_torque(controller):
    wanted = np.array([8.0, 0.05, -0.03, 0.01])
    motors = controller.mix(wanted[0], wanted[1:])
    assert np.allclose(controller.params.allocation @ motors, wanted)


@pytest.mark.parametrize("thrust", [0.0, 24.0])
def test_mixer_keeps_torque_when_thrust_saturates(controller, thrust):
    torque = np.array([0.1, 0.0, 0.0])
    motors = controller.mix(thrust, torque)
    assert motors.min() >= 0 and motors.max() <= controller.params.max_motor_thrust
    assert np.allclose((controller.params.allocation @ motors)[1:], torque)


def test_attitude_target_is_a_rotation_along_the_thrust():
    direction = np.array([1.0, -2.0, 9.0])
    R = attitude_from_thrust(direction, 0.7)
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1)
    assert np.allclose(R[:, 2], direction / np.linalg.norm(direction))


def test_flies_to_a_point_and_stops_there(controller):
    quad = Quadrotor()
    state = QuadState(motor_thrust=np.full(4, 1.96))
    target = np.array([3.0, -2.0, 1.5])
    for _ in range(2000):
        command = controller.fly_to(
            target, 0.5, state.position, state.velocity, state.rotation, state.body_rates
        )
        state = quad.step(state, command, np.zeros(3), 0.004)
    assert np.allclose(state.position, target, atol=0.01)
    assert np.allclose(state.velocity, 0, atol=0.01)
