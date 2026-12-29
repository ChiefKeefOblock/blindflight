"""Race gates and the rule for flying through them."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gate:
    center: np.ndarray
    yaw: float  # direction of travel through the gate
    half_size: float = 1.0  # m, square opening

    @property
    def normal(self) -> np.ndarray:
        return np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])

    @property
    def corners(self) -> np.ndarray:
        side = np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0]) * self.half_size
        up = np.array([0.0, 0.0, self.half_size])
        c = self.center
        return np.array([c - side - up, c + side - up, c + side + up, c - side + up])

    def distance_past(self, position: np.ndarray) -> float:
        """Signed distance beyond the gate plane. Negative while approaching."""
        return float((position - self.center) @ self.normal)

    def flown_through(self, before: np.ndarray, after: np.ndarray) -> bool:
        a, b = self.distance_past(before), self.distance_past(after)
        if not (a < 0 <= b):
            return False
        hit = before + (after - before) * (a / (a - b)) - self.center
        sideways = hit @ np.array([-np.sin(self.yaw), np.cos(self.yaw), 0.0])
        return bool(abs(sideways) <= self.half_size and abs(hit[2]) <= self.half_size)


def loop_course(gates: int = 8, radius: float = 20.0) -> list[Gate]:
    """A counter-clockwise loop of gates at varying heights."""
    course = []
    for i in range(gates):
        angle = 2 * np.pi * i / gates
        height = 3.0 + 1.0 * np.sin(2 * angle)
        center = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        course.append(Gate(center, angle + np.pi / 2))
    return course
