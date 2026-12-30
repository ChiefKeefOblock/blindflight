"""Kalman filter for position, velocity and accelerometer bias.

The accelerometer is integrated to predict motion, and GPS or gate sightings correct the drift.
Attitude comes in from outside, which keeps the filter linear.
"""

import numpy as np

from .dynamics import GRAVITY
from .sensors import SensorParams

GATE_99_9 = 16.27  # chi-squared, 3 degrees of freedom


class Estimator:
    def __init__(self, position: np.ndarray, velocity: np.ndarray, sensors: SensorParams):
        self.sensors = sensors
        self.x = np.concatenate([position, velocity, np.zeros(3)])
        self.P = np.diag([sensors.start_error**2] * 6 + [sensors.accel_bias**2] * 3)
        self.rejected = 0

    @property
    def position(self) -> np.ndarray:
        return self.x[:3]

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6]

    def predict(self, accelerometer: np.ndarray, rotation: np.ndarray, dt: float) -> None:
        acceleration = rotation @ (accelerometer - self.x[6:]) + GRAVITY
        self.x[:3] += self.x[3:6] * dt + 0.5 * acceleration * dt**2
        self.x[3:6] += acceleration * dt

        F = np.eye(9)
        F[:3, 3:6] = np.eye(3) * dt
        F[:3, 6:] = -0.5 * rotation * dt**2
        F[3:6, 6:] = -rotation * dt
        s = self.sensors
        # An attitude error tips gravity sideways. It is correlated over attitude_error_time, so
        # its effect on velocity grows like white noise with this density, not like one sample.
        tilt = 2 * (9.81 * s.attitude_error) ** 2 * s.attitude_error_time
        velocity_noise = (s.accel_noise * dt) ** 2 + tilt * dt
        self.P = F @ self.P @ F.T
        self.P[range(3, 6), range(3, 6)] += velocity_noise

    def update_gps(self, measured: np.ndarray) -> bool:
        return self._update(measured, np.eye(3) * self.sensors.gps_noise**2)

    def update_gate(self, relative: np.ndarray, center: np.ndarray, rotation: np.ndarray) -> bool:
        """Turn "the gate is there relative to me" into "so I am here"."""
        distance = np.sqrt(relative @ relative)
        sigma = np.hypot(
            self.sensors.camera_sigma(distance), self.sensors.attitude_error * distance
        )
        return self._update(center - rotation @ relative, np.eye(3) * sigma**2)

    def _update(self, measured_position: np.ndarray, R: np.ndarray) -> bool:
        innovation = measured_position - self.x[:3]
        S_inv = np.linalg.inv(self.P[:3, :3] + R)
        if innovation @ S_inv @ innovation > GATE_99_9:
            self.rejected += 1
            return False
        K = self.P[:, :3] @ S_inv
        self.x += K @ innovation
        A = np.eye(9)
        A[:, :3] -= K
        self.P = A @ self.P @ A.T + K @ R @ K.T  # Joseph form keeps P symmetric
        return True

    def nees(self, position: np.ndarray, velocity: np.ndarray) -> float:
        """Squared error scaled by claimed uncertainty. Averages 6 if the filter is honest."""
        e = self.x[:6] - np.concatenate([position, velocity])
        return float(e @ np.linalg.solve(self.P[:6, :6], e))
