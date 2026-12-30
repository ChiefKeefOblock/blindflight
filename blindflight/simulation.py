"""Ties physics, sensors, estimator and autopilot into one loop.

The autopilot flies on the estimate. Only scoring and the sensors look at the truth.
"""

from dataclasses import dataclass, field

import numpy as np

from .controller import Controller
from .course import Gate, loop_course
from .dynamics import Quadrotor, QuadState, quaternion_from_yaw
from .estimator import Estimator
from .sensors import SensorParams, Sensors


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.004  # s
    laps: int = 2
    gps_lost_at: float | None = None  # s, None keeps GPS for the whole flight
    use_camera: bool = True
    wind_speed: float = 2.0  # m/s, steady part
    gust: float = 1.0  # m/s, standard deviation
    gust_time: float = 1.5  # s
    time_limit: float = 80.0  # s
    finish_grace: float = 0.5  # s, keep flying after the autopilot thinks it has finished
    sensors: SensorParams = field(default_factory=SensorParams)


class Simulation:
    def __init__(self, config: SimConfig, seed: int, course: list[Gate] | None = None):
        self.config = config
        self.course = course or loop_course()
        self.rng = np.random.default_rng(seed)
        self.quad = Quadrotor()
        self.controller = Controller(self.quad.params)
        self.sensors = Sensors(config.sensors, self.rng)

        first = self.course[0]
        hover = np.full(4, self.quad.params.mass * 9.81 / 4)
        self.state = QuadState(
            position=first.center - 8 * first.normal,
            quaternion=quaternion_from_yaw(first.yaw),
            motor_thrust=hover,
        )
        self.estimator = Estimator(
            self.sensors.start(self.state.position),
            self.sensors.start(self.state.velocity),
            config.sensors,
        )
        self.attitude = self.sensors.attitude(self.state.rotation, 0.0)
        self.body_rates = self.sensors.gyro(self.state.body_rates)
        direction = self.rng.uniform(0, 2 * np.pi)
        self._steady_wind = config.wind_speed * np.array([np.cos(direction), np.sin(direction), 0])
        self._gust = np.zeros(3)

        self.time = 0.0
        self.ticks = 0
        self.gates_passed = 0  # judged on the true position
        self.gates_believed = 0  # judged by the autopilot on its estimate
        self.missed = False
        self.crashed = False
        self._finish_time = np.inf
        self.gps_on = True
        self.camera_on = config.use_camera

    @property
    def total_gates(self) -> int:
        return self.config.laps * len(self.course)

    @property
    def done(self) -> bool:
        # The estimate can cross the last gate centimetres before the drone does, so stopping
        # the moment the autopilot believes it has finished would fail good flights.
        finished = self.time >= self._finish_time + self.config.finish_grace
        return finished or self.missed or self.crashed or self.time >= self.config.time_limit

    @property
    def success(self) -> bool:
        return self.gates_passed >= self.total_gates and not (self.missed or self.crashed)

    def step(self, motor_command: np.ndarray | None = None) -> None:
        """Advance one tick. Without a command, the autopilot flies."""
        c = self.config
        if c.gps_lost_at is not None and self.time >= c.gps_lost_at:
            self.gps_on = False
        if motor_command is None:
            motor_command = self.autopilot()

        wind = self._wind()
        before = self.state.position
        self.state = self.quad.step(self.state, motor_command, wind, c.dt)
        self.time += c.dt
        self.ticks += 1
        self._sense(wind)

        if self.gates_passed < self.total_gates:
            gate = self.course[self.gates_passed % len(self.course)]
            if gate.flown_through(before, self.state.position):
                self.gates_passed += 1
            elif gate.distance_past(before) < 0 <= gate.distance_past(self.state.position):
                self.missed = True
        self.crashed = self.crashed or self.state.position[2] <= 0

    def autopilot(self) -> np.ndarray:
        position = self.estimator.position
        gate = self.course[self.gates_believed % len(self.course)]
        if gate.distance_past(position) >= 0:
            self.gates_believed += 1
            if self.gates_believed == self.total_gates:
                self._finish_time = self.time
            gate = self.course[self.gates_believed % len(self.course)]
        # Chase a point on the gate's centre line, a fixed distance ahead of the drone.
        ahead = min(gate.distance_past(position) + 5.0, 3.0)
        target = gate.center + ahead * gate.normal
        # Look at the gate so the camera can see it, but fly straight once it is too close.
        to_gate = gate.center - position
        near = to_gate @ to_gate < 2.5**2
        yaw = gate.yaw if near else np.arctan2(to_gate[1], to_gate[0])
        return self.controller.fly_to(
            target, yaw, position, self.estimator.velocity, self.attitude, self.body_rates
        )

    def _wind(self) -> np.ndarray:
        c = self.config
        decay = np.exp(-c.dt / c.gust_time)
        self._gust = decay * self._gust
        self._gust += self.rng.normal(0, c.gust * np.sqrt(1 - decay**2), 3)
        return self._steady_wind + self._gust

    def _sense(self, wind: np.ndarray) -> None:
        dt = self.config.dt
        s = self.config.sensors
        self.attitude = self.sensors.attitude(self.state.rotation, dt)
        self.body_rates = self.sensors.gyro(self.state.body_rates)
        force = self.quad.specific_force(self.state, wind)
        self.estimator.predict(self.sensors.accelerometer(force), self.attitude, dt)
        if self.gps_on and self.ticks % round(s.gps_period / dt) == 0:
            self.estimator.update_gps(self.sensors.gps(self.state.position))
        if self.camera_on and self.ticks % round(s.camera_period / dt) == 0:
            for i, relative in self.sensors.camera(
                self.state.position, self.state.rotation, self.course
            ):
                self.estimator.update_gate(relative, self.course[i].center, self.attitude)
