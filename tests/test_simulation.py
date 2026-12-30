import numpy as np
import pytest

from blindflight.course import Gate
from blindflight.dynamics import QuadState
from blindflight.simulation import SimConfig, Simulation


def run(config, seed):
    sim = Simulation(config, seed)
    while not sim.done:
        sim.step()
    return sim


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ([-1, 0, 0], [1, 0, 0], True),
        ([1, 0, 0], [-1, 0, 0], False),  # wrong way
        ([-1, 1.5, 0], [1, 1.5, 0], False),  # beside it
        ([-1, 0, 1.5], [1, 0, 1.5], False),  # above it
        ([-2, 0, 0], [-1, 0, 0], False),  # not there yet
    ],
)
def test_gate_counts_only_a_forward_pass_through_the_opening(start, end, expected):
    gate = Gate(np.zeros(3), 0.0)
    assert gate.flown_through(np.array(start, float), np.array(end, float)) is expected


def test_same_seed_gives_the_same_flight():
    a, b = Simulation(SimConfig(), 7), Simulation(SimConfig(), 7)
    for _ in range(500):
        a.step()
        b.step()
    assert np.array_equal(a.state.to_vector(), b.state.to_vector())


def test_autopilot_never_reads_the_true_state():
    a, b = Simulation(SimConfig(), 7), Simulation(SimConfig(), 7)
    for sim in (a, b):
        for _ in range(500):
            sim.step()
    # Corrupt the truth in one of them. Same sensor history, so the command must not change.
    b.state = QuadState(np.full(3, 9.0), np.full(3, 9.0), body_rates=np.full(3, 9.0))
    assert np.array_equal(a.autopilot(), b.autopilot())


def test_filter_does_not_start_from_the_exact_truth():
    sim = Simulation(SimConfig(), 7)
    assert 0 < np.linalg.norm(sim.estimator.position - sim.state.position) < 0.5
    assert 0 < np.linalg.norm(sim.estimator.velocity - sim.state.velocity) < 0.5


def test_camera_completes_the_course_after_gps_is_lost():
    # Seed 3 once failed at gate 16: the run ended when the estimate crossed, before the drone.
    sim = run(SimConfig(gps_lost_at=4.0), seed=3)
    assert sim.success and sim.gates_passed == 16


def test_dead_reckoning_alone_does_not():
    assert not run(SimConfig(gps_lost_at=4.0, use_camera=False), seed=3).success
