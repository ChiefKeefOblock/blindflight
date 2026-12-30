"""Fly many randomised flights per scenario and report how often the course is completed.

python -m blindflight.benchmark --flights 40
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from .simulation import SimConfig, Simulation

SCENARIOS = {
    "GPS only": SimConfig(use_camera=False),
    "GPS and camera": SimConfig(),
    "GPS lost, no camera": SimConfig(use_camera=False, gps_lost_at=4.0),
    "GPS lost, camera": SimConfig(gps_lost_at=4.0),
}


@dataclass(frozen=True)
class Result:
    success: bool
    gates: int
    rms_error: float  # m, estimated vs true position
    nees: float
    time: float


def fly(job: tuple[SimConfig, int]) -> Result:
    config, seed = job
    sim = Simulation(config, seed)
    squared_error, nees = [], []
    while not sim.done:
        sim.step()
        if sim.ticks % 25 == 0:
            e = sim.estimator.position - sim.state.position
            squared_error.append(e @ e)
            nees.append(sim.estimator.nees(sim.state.position, sim.state.velocity))
    return Result(
        sim.success,
        sim.gates_passed,
        float(np.sqrt(np.mean(squared_error))),
        float(np.mean(nees)),
        sim.time,
    )


def success_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval. Unlike the textbook formula it stays sensible at 0% and 100%."""
    p = successes / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flights", type=int, default=40, help="flights per scenario")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    jobs = [(config, seed) for config in SCENARIOS.values() for seed in range(args.flights)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(fly, jobs))

    print("| Scenario | Completed | 95% interval | Median gates | Median RMS error | Mean NEES |")
    print("|---|---|---|---|---|---|")
    for i, name in enumerate(SCENARIOS):
        rows = results[i * args.flights : (i + 1) * args.flights]
        wins = sum(r.success for r in rows)
        low, high = success_interval(wins, len(rows))
        print(
            f"| {name} | {wins}/{len(rows)} | {low:.0%} to {high:.0%} "
            f"| {np.median([r.gates for r in rows]):.0f}/16 "
            f"| {np.median([r.rms_error for r in rows]):.2f} m "
            f"| {np.mean([r.nees for r in rows]):.1f} |"
        )


if __name__ == "__main__":
    main()
