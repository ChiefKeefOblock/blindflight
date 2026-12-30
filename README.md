# blindflight

A quadrotor simulator that asks one question: can a drone finish a race course after its GPS is jammed?

The drone flies two laps of eight gates in gusting wind. Four seconds in, GPS disappears. From then on it has an accelerometer, a gyro, an attitude reference, and a camera that can spot nearby gates.

## Result

30 randomised flights per scenario. Wind, gusts and sensor errors differ on every flight.

| Scenario | Completed | 95% interval | Median gates | Median RMS error |
|---|---|---|---|---|
| GPS throughout, no camera | 29/30 | 83% to 99% | 16/16 | 0.43 m |
| GPS throughout, camera | 30/30 | 89% to 100% | 16/16 | 0.20 m |
| GPS lost, no camera | 0/30 | 0% to 11% | 2/16 | 1.22 m |
| GPS lost, camera | 30/30 | 89% to 100% | 16/16 | 0.22 m |

A flight ends at its first missed gate, so the 1.22 m error covers only the short time before the drone went off course. The intervals for the first and last rows overlap, so this does not show that the camera beats GPS on completion.

Reproduce it with `python -m blindflight.benchmark --flights 30`. It takes a minute or two.

## Run it

Needs Python 3.11 or newer.

    python -m venv .venv
    .venv\Scripts\activate          # Windows; use `source .venv/bin/activate` elsewhere
    pip install -e ".[dev]"
    pytest

## How it works

| File | Job |
|---|---|
| `dynamics.py` | Rigid-body motion, motor lag and drag, integrated with RK4 at 250 Hz |
| `controller.py` | Position, velocity, attitude and rate loops, then the motor mixer |
| `sensors.py` | Accelerometer, gyro, attitude, GPS and camera, each with errors |
| `estimator.py` | 9-state Kalman filter for position, velocity and accelerometer bias |
| `simulation.py` | The main loop, autopilot and scoring |
| `benchmark.py` | Randomised flights in parallel |

The autopilot only sees the filter's estimate and noisy attitude and gyro readings, never the true state, and a test checks this. The filter starts with a launch position and velocity that are slightly wrong. Scoring uses the true position, so a drone that is confidently wrong fails.

The physics tests compare against closed-form answers (free fall, terminal velocity, conservation of angular momentum), not saved simulator output.

## What is not realistic

- **The camera does not process images.** It returns a noisy position for each gate in view, and it always knows which gate it is looking at.
- **The drone knows the gate map.** This is localisation against known landmarks, not mapping.
- **Attitude comes from a simulated reference** with about half a degree of error per axis. It is not estimated here.
- **The gyro is simple.** It has white noise and a constant bias, but no vibration, which is what makes real drone gyros hard to use.
- **GPS noise is independent between readings.** Real GPS error wanders slowly.
- **The filter is too cautious.** Its normalised error (NEES) averages 3 to 4, where 6 would mean its stated uncertainty matches its real error.
- **Nothing is fitted to a real drone.** Mass, inertia, drag and noise are plausible values, not measurements.
