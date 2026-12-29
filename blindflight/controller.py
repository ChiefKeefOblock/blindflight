"""Cascaded flight control: position -> velocity -> attitude -> body rate -> motors.

Each loop runs faster than the one outside it. That separation is what lets the gains be
tuned one loop at a time.
"""

from dataclasses import dataclass

import numpy as np

from .dynamics import QuadParams, cross


@dataclass(frozen=True)
class Gains:
    position: float = 1.2  # 1/s
    velocity: float = 3.0  # 1/s
    attitude: float = 8.0  # 1/s
    rate: float = 20.0  # 1/s, must stay below 1 / motor_time_constant
    max_speed: float = 6.0  # m/s
    max_acceleration: float = 8.0  # m/s^2


def attitude_from_thrust(direction: np.ndarray, yaw: float) -> np.ndarray:
    """Rotation whose z axis follows `direction` and whose nose points as near `yaw` as it can."""
    z = direction / np.sqrt(direction @ direction)
    y = cross(z, np.array([np.cos(yaw), np.sin(yaw), 0.0]))
    y /= np.sqrt(y @ y)
    return np.column_stack([cross(y, z), y, z])


class Controller:
    def __init__(self, params: QuadParams, gains: Gains | None = None):
        self.params = params
        self.gains = gains or Gains()
        self._mixer = np.linalg.inv(params.allocation)
        self._inertia = np.array(params.inertia)

    def fly_to(
        self,
        target: np.ndarray,
        yaw: float,
        position: np.ndarray,
        velocity: np.ndarray,
        rotation: np.ndarray,
        rates: np.ndarray,
    ) -> np.ndarray:
        g = self.gains
        velocity_target = _limit(g.position * (target - position), g.max_speed)
        acceleration = _limit(g.velocity * (velocity_target - velocity), g.max_acceleration)
        force = self.params.mass * (acceleration + np.array([0.0, 0.0, 9.81]))
        # Project onto the current thrust axis: while still rotating, do not push the wrong way.
        thrust = max(0.0, force @ rotation[:, 2])
        return self.hold_attitude(attitude_from_thrust(force, yaw), thrust, rotation, rates)

    def hold_attitude(
        self,
        target: np.ndarray,
        thrust: float,
        rotation: np.ndarray,
        rates: np.ndarray,
        yaw_rate: float = 0.0,
    ) -> np.ndarray:
        """Motor thrusts that drive `rotation` to `target`. All arguments use body rates in rad/s."""
        e = target.T @ rotation - rotation.T @ target
        error = 0.5 * np.array([e[2, 1], e[0, 2], e[1, 0]])
        rate_target = -self.gains.attitude * error + np.array([0.0, 0.0, yaw_rate])
        torque = self._inertia * self.gains.rate * (rate_target - rates)
        torque += cross(rates, self._inertia * rates)
        return self.mix(thrust, torque)

    def mix(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        """Split thrust and torque over the motors.

        If a motor would saturate, move all four together first. That gives up some total
        thrust to keep the torque, because losing attitude control loses the vehicle.
        """
        motors = self._mixer @ np.concatenate([[thrust], torque])
        limit = self.params.max_motor_thrust
        if motors.max() > limit:
            motors -= motors.max() - limit
        if motors.min() < 0.0:
            motors -= motors.min()
        return np.clip(motors, 0.0, limit)


def _limit(v: np.ndarray, maximum: float) -> np.ndarray:
    size = np.sqrt(v @ v)
    return v if size <= maximum else v * (maximum / size)
