import os
from collections import defaultdict

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from blindflight.game import Game, clip_near, manual_command, project
from blindflight.simulation import SimConfig, Simulation


def test_projection_puts_left_and_up_on_the_correct_sides():
    right, down, forward = project(np.array([[5.0, 1.0, 2.0]]), np.zeros(3), np.eye(3))[0]
    assert right < 0 and down < 0 and forward == 5


def test_segments_are_cut_at_the_near_plane():
    ahead, behind = np.array([0.0, 0, 1]), np.array([0.0, 0, -1])
    assert clip_near(behind, behind) is None
    a, b = clip_near(behind, ahead)
    assert a[2] == pytest.approx(0.1) and b[2] == 1


@pytest.mark.parametrize(
    "key, axis, sign",
    [
        (pygame.K_w, 0, 1),
        (pygame.K_s, 0, -1),
        (pygame.K_a, 1, 1),
        (pygame.K_d, 1, -1),
        (pygame.K_UP, 2, 1),
        (pygame.K_DOWN, 2, -1),
    ],
)
def test_keys_move_the_drone_the_expected_way(key, axis, sign):
    sim = Simulation(SimConfig(wind_speed=0, gust=0), 0)
    keys = defaultdict(bool, {key: True})
    start = sim.state.rotation.T @ sim.state.position
    heading = sim.state.rotation
    for _ in range(150):
        sim.step(manual_command(sim, keys))
    moved = heading.T @ sim.state.position - start
    assert np.argmax(np.abs(moved)) == axis and np.sign(moved[axis]) == sign


def test_jamming_and_restart():
    game = Game()
    game.handle(pygame.K_g)
    game.advance(1.0)
    game.draw()
    assert not game.sim.gps_on and game.sim.time == pytest.approx(1.0)
    game.handle(pygame.K_r)
    assert game.sim.gps_on and game.sim.time == 0


def test_main_loop_runs_and_quits():
    game = Game()
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    game.run()
    assert not game.autopilot
