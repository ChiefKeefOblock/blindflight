"""Rigid-body quadrotor physics.

Frames: world is x-east, y-north, z-up. Body is x-forward, y-left, z-up.
Quaternions are [w, x, y, z] and rotate body vectors into the world.
"""

from dataclasses import dataclass, field

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass(frozen=True)
class QuadParams:
    mass: float = 0.8  # kg
    inertia: tuple[float, float, float] = (4e-3, 4e-3, 7e-3)  # kg m^2, body axes
    motor_offset: float = 0.085  # m, motor distance from centre along both x and y
    max_motor_thrust: float = 6.0  # N
    motor_time_constant: float = 0.03  # s, first-order lag
    yaw_torque_ratio: float = 0.015  # N m of reaction torque per N of thrust
    drag: float = 0.02  # N / (m/s)^2, isotropic quadratic drag

    @property
    def allocation(self) -> np.ndarray:
        """Maps thrusts [front-left, front-right, rear-left, rear-right] to
        [total thrust, roll torque, pitch torque, yaw torque]."""
        d, k = self.motor_offset, self.yaw_torque_ratio
        return np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [d, -d, d, -d],
                [-d, -d, d, d],
                [k, -k, -k, k],
            ]
        )


@dataclass
class QuadState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    body_rates: np.ndarray = field(default_factory=lambda: np.zeros(3))
    motor_thrust: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def to_vector(self) -> np.ndarray:
        return np.concatenate(
            [self.position, self.velocity, self.quaternion, self.body_rates, self.motor_thrust]
        )

    @classmethod
    def from_vector(cls, x: np.ndarray) -> "QuadState":
        return cls(x[0:3].copy(), x[3:6].copy(), x[6:10].copy(), x[10:13].copy(), x[13:17].copy())

    @property
    def rotation(self) -> np.ndarray:
        return rotation_from_quaternion(self.quaternion)


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two 3-vectors. np.cross is several times slower at this size."""
    return np.array(
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    )


def rotation_from_quaternion(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.sqrt(q @ q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def quaternion_from_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class Quadrotor:
    def __init__(self, params: QuadParams | None = None):
        self.params = params or QuadParams()
        self._allocation = self.params.allocation
        self._inertia = np.array(self.params.inertia)

    def specific_force(self, state: QuadState, wind: np.ndarray) -> np.ndarray:
        """Acceleration from everything except gravity, in the body frame.

        This is what an ideal accelerometer reads: +g when hovering, 0 in free fall.
        """
        p = self.params
        airspeed = state.velocity - wind
        drag = -p.drag * np.sqrt(airspeed @ airspeed) * airspeed
        force = state.rotation.T @ drag
        force[2] += state.motor_thrust.sum()
        return force / p.mass

    def derivative(self, x: np.ndarray, motor_command: np.ndarray, wind: np.ndarray) -> np.ndarray:
        state = QuadState.from_vector(x)
        w = state.body_rates
        acceleration = state.rotation @ self.specific_force(state, wind) + GRAVITY

        qw, qx, qy, qz = state.quaternion
        q_dot = 0.5 * np.array(
            [
                -qx * w[0] - qy * w[1] - qz * w[2],
                qw * w[0] + qy * w[2] - qz * w[1],
                qw * w[1] - qx * w[2] + qz * w[0],
                qw * w[2] + qx * w[1] - qy * w[0],
            ]
        )
        torque = (self._allocation @ state.motor_thrust)[1:]
        # Euler's equation. The cross term couples the axes when spinning about more than one.
        rates_dot = (torque - cross(w, self._inertia * w)) / self._inertia
        motor_dot = (motor_command - state.motor_thrust) / self.params.motor_time_constant
        return np.concatenate([state.velocity, acceleration, q_dot, rates_dot, motor_dot])

    def step(
        self, state: QuadState, motor_command: np.ndarray, wind: np.ndarray, dt: float
    ) -> QuadState:
        """Advance by dt with 4th-order Runge-Kutta, holding command and wind constant."""
        u = np.clip(motor_command, 0.0, self.params.max_motor_thrust)
        x = state.to_vector()
        k1 = self.derivative(x, u, wind)
        k2 = self.derivative(x + 0.5 * dt * k1, u, wind)
        k3 = self.derivative(x + 0.5 * dt * k2, u, wind)
        k4 = self.derivative(x + dt * k3, u, wind)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[6:10] /= np.sqrt(x[6:10] @ x[6:10])
        return QuadState.from_vector(x)
