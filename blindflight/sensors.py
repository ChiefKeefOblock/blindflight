"""Simulated sensors. These see the true state; nothing downstream of them may."""

from dataclasses import dataclass

import numpy as np

from .course import Gate


@dataclass(frozen=True)
class SensorParams:
    accel_noise: float = 0.2  # m/s^2 per sample
    accel_bias: float = 0.15  # m/s^2, constant for a flight
    attitude_error: float = 0.01  # rad, slowly wandering
    attitude_error_time: float = 5.0  # s, how slowly
    gyro_noise: float = 0.02  # rad/s per sample
    gyro_bias: float = 0.01  # rad/s, constant for a flight
    start_error: float = 0.1  # m and m/s, error in the position and velocity given at launch
    gps_noise: float = 0.5  # m
    gps_period: float = 0.2  # s
    camera_period: float = 0.1  # s
    camera_range: float = 20.0  # m
    camera_min_range: float = 0.7  # m
    camera_half_fov: float = np.radians(50)
    camera_noise_base: float = 0.03  # m
    camera_noise_per_metre: float = 0.03  # m per m of range
    camera_dropout: float = 0.1  # chance a visible gate is not detected

    def camera_sigma(self, distance: float) -> float:
        return self.camera_noise_base + self.camera_noise_per_metre * distance


class Sensors:
    def __init__(self, params: SensorParams, rng: np.random.Generator):
        self.params = params
        self.rng = rng
        self.bias = rng.normal(0, params.accel_bias, 3)
        self.gyro_bias = rng.normal(0, params.gyro_bias, 3)
        self._tilt = rng.normal(0, params.attitude_error, 3)

    def accelerometer(self, specific_force: np.ndarray) -> np.ndarray:
        return specific_force + self.bias + self.rng.normal(0, self.params.accel_noise, 3)

    def gyro(self, body_rates: np.ndarray) -> np.ndarray:
        return body_rates + self.gyro_bias + self.rng.normal(0, self.params.gyro_noise, 3)

    def attitude(self, rotation: np.ndarray, dt: float) -> np.ndarray:
        """Attitude as an onboard AHRS would report it: right to within about half a degree."""
        p = self.params
        decay = np.exp(-dt / p.attitude_error_time)
        kick = p.attitude_error * np.sqrt(1 - decay**2)
        self._tilt = decay * self._tilt + self.rng.normal(0, kick, 3)
        x, y, z = self._tilt
        angle = np.sqrt(self._tilt @ self._tilt)
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        small = np.eye(3) + np.sinc(angle / np.pi) * k
        small += 0.5 * np.sinc(angle / (2 * np.pi)) ** 2 * k @ k
        return small @ rotation

    def start(self, value: np.ndarray) -> np.ndarray:
        """Position or velocity as it was known at launch."""
        return value + self.rng.normal(0, self.params.start_error, 3)

    def gps(self, position: np.ndarray) -> np.ndarray:
        return position + self.rng.normal(0, self.params.gps_noise, 3)

    def camera(
        self, position: np.ndarray, rotation: np.ndarray, course: list[Gate]
    ) -> list[tuple[int, np.ndarray]]:
        """Gates in view, as (gate index, gate centre relative to the drone in body axes).

        Stands in for a detector plus a pose solve on gates of known size with ID markers.
        """
        p = self.params
        seen = []
        for i, gate in enumerate(course):
            relative = rotation.T @ (gate.center - position)
            distance = np.sqrt(relative @ relative)
            if not p.camera_min_range < distance < p.camera_range:
                continue
            if relative[0] < distance * np.cos(p.camera_half_fov):
                continue
            if self.rng.random() < p.camera_dropout:
                continue
            seen.append((i, relative + self.rng.normal(0, p.camera_sigma(distance), 3)))
        return seen
