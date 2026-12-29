import numpy as np

from blindflight.course import Gate
from blindflight.estimator import Estimator
from blindflight.sensors import SensorParams, Sensors

STILL = np.array([0.0, 0.0, 9.81])  # accelerometer reading at rest


def at_rest():
    return Estimator(np.zeros(3), np.zeros(3), SensorParams())


def test_uncorrected_bias_drifts_as_half_b_t_squared():
    est = at_rest()
    for _ in range(2500):
        est.predict(STILL + [0.1, 0, 0], np.eye(3), 0.004)
    assert np.isclose(est.position[0], 0.5 * 0.1 * 10**2, rtol=1e-6)


def test_uncertainty_grows_without_fixes_and_shrinks_with_one():
    est = at_rest()
    start = np.trace(est.P[:3, :3])
    for _ in range(500):
        est.predict(STILL, np.eye(3), 0.004)
    drifted = np.trace(est.P[:3, :3])
    est.update_gps(np.zeros(3))
    assert np.trace(est.P[:3, :3]) < drifted and drifted > start


def test_position_fixes_reveal_the_accelerometer_bias():
    est = at_rest()
    for i in range(10000):
        est.predict(STILL + [0.1, -0.1, 0.05], np.eye(3), 0.004)
        if i % 25 == 0:
            est.update_gps(np.zeros(3))
    assert np.allclose(est.x[6:], [0.1, -0.1, 0.05], atol=0.02)


def test_gate_sighting_gives_position_when_the_drone_is_turned():
    est = at_rest()
    true_position = np.array([0.2, -0.1, 0.1])
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # facing north
    center = np.array([0.0, 5.0, 1.0])
    for _ in range(200):
        est.update_gate(rotation.T @ (center - true_position), center, rotation)
    assert np.allclose(est.position, true_position, atol=0.03)


def test_wild_measurement_is_rejected():
    est = at_rest()
    assert not est.update_gps(np.array([50.0, 0, 0]))
    assert est.rejected == 1 and np.allclose(est.position, 0)


def test_camera_sees_ahead_but_not_behind_or_too_far():
    sensors = Sensors(SensorParams(camera_dropout=0.0), np.random.default_rng(0))
    course = [Gate(np.array([x, 0.0, 0.0]), 0.0) for x in (5.0, -5.0, 50.0)]
    assert [i for i, _ in sensors.camera(np.zeros(3), np.eye(3), course)] == [0]


def test_reported_attitude_stays_a_rotation_near_the_truth():
    sensors = Sensors(SensorParams(), np.random.default_rng(0))
    for _ in range(500):
        R = sensors.attitude(np.eye(3), 0.004)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert 0 < np.arccos((np.trace(R) - 1) / 2) < 0.06
