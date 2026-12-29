"""Fly the course yourself, or watch the autopilot and jam its GPS.

python -m blindflight.game
"""

import argparse

import numpy as np
import pygame

from .controller import attitude_from_thrust
from .simulation import SimConfig, Simulation

SIZE = (1100, 700)
FOCAL = 520.0  # px
NEAR = 0.1  # m
MAX_TILT = np.radians(35)

SKY, GRID, TEXT = (16, 21, 31), (45, 58, 78), (222, 230, 240)
NEXT, OTHER = (255, 176, 59), (92, 112, 140)
TRUTH, ESTIMATE, WARNING = (92, 214, 150), (90, 170, 255), (255, 107, 107)

MOUSE_RADIUS = 250.0  # px from the window centre to full deflection
MOUSE_DEAD_ZONE = 0.08  # fraction of full deflection

HELP = "P autopilot   G jam GPS   C camera   R restart   |   WASD tilt   mouse turn / climb"


def project(points: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """World points to camera axes: right, down, forward."""
    body = (points - position) @ rotation
    return np.column_stack([-body[:, 1], -body[:, 2], body[:, 0]])


def clip_near(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Cut a camera-space segment at the near plane. None if it is all behind the camera."""
    if a[2] < NEAR and b[2] < NEAR:
        return None
    if a[2] < NEAR:
        a = a + (b - a) * (NEAR - a[2]) / (b[2] - a[2])
    elif b[2] < NEAR:
        b = b + (a - b) * (NEAR - b[2]) / (a[2] - b[2])
    return a, b


def mouse_stick(cursor: tuple[int, int]) -> tuple[float, float]:
    """Cursor position as (turn left, climb), each from -1 to 1 and zero near the centre."""

    def deflection(pixels: float) -> float:
        size = min(abs(pixels) / MOUSE_RADIUS, 1.0)
        # Start from zero at the edge of the dead zone, so there is no jump when leaving it.
        return float(np.sign(pixels) * max(0.0, size - MOUSE_DEAD_ZONE) / (1 - MOUSE_DEAD_ZONE))

    return deflection(SIZE[0] / 2 - cursor[0]), deflection(SIZE[1] / 2 - cursor[1])


def manual_command(sim: Simulation, keys, stick: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Self-levelling flight: WASD tilts, the mouse stick or arrow keys turn and climb."""

    def axis(positive: int, negative: int) -> float:
        return float(keys[positive]) - float(keys[negative])

    R = sim.attitude
    yaw = np.arctan2(R[1, 0], R[0, 0])
    lean = np.tan(MAX_TILT) * np.array([axis(pygame.K_w, pygame.K_s), axis(pygame.K_a, pygame.K_d)])
    c, s = np.cos(yaw), np.sin(yaw)
    direction = np.array([c * lean[0] - s * lean[1], s * lean[0] + c * lean[1], 1.0])
    # True climb rate stands in for a barometer, which this simulator does not model.
    climb = np.clip(axis(pygame.K_UP, pygame.K_DOWN) + stick[1], -1, 1)
    climb_error = 3.0 * climb - sim.state.velocity[2]
    lift = sim.quad.params.mass * (9.81 + 4.0 * climb_error)
    thrust = np.clip(lift / max(R[2, 2], 0.5), 0.0, 4 * sim.quad.params.max_motor_thrust)
    turn = 2.0 * np.clip(axis(pygame.K_LEFT, pygame.K_RIGHT) + stick[0], -1, 1)
    return sim.controller.hold_attitude(
        attitude_from_thrust(direction, yaw), thrust, R, sim.state.body_rates, turn
    )


class Game:
    def __init__(self, seed: int = 0):
        pygame.init()
        self.screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("blindflight")
        self.font = pygame.font.SysFont("consolas", 17)
        self.seed = seed
        self.autopilot = True
        self.restart()

    def restart(self) -> None:
        self.sim = Simulation(SimConfig(time_limit=np.inf), self.seed)
        self.trail: list[tuple[np.ndarray, np.ndarray]] = []
        self._center_mouse()

    def _center_mouse(self) -> None:
        """Start manual flight with the stick neutral, wherever the cursor was."""
        if not self.autopilot:
            pygame.mouse.set_pos(SIZE[0] // 2, SIZE[1] // 2)

    @property
    def stick(self) -> tuple[float, float]:
        # Let go of the stick when the cursor leaves the window.
        return mouse_stick(pygame.mouse.get_pos()) if pygame.mouse.get_focused() else (0.0, 0.0)

    @property
    def over(self) -> bool:
        # A pilot who misses a gate may turn round and try again. The autopilot cannot.
        s = self.sim
        finished = s.gates_passed >= s.total_gates
        return finished or s.crashed or (self.autopilot and s.done)

    def handle(self, key: int) -> None:
        if key == pygame.K_p:
            self.autopilot = not self.autopilot
            if self.autopilot:  # aim for the gate the pilot was on
                self.sim.gates_believed = self.sim.gates_passed
                self.sim.missed = False
            self._center_mouse()
        elif key == pygame.K_g:
            self.sim.gps_on = not self.sim.gps_on
        elif key == pygame.K_c:
            self.sim.camera_on = not self.sim.camera_on
        elif key == pygame.K_r:
            self.restart()

    def advance(self, seconds: float) -> None:
        keys, stick = pygame.key.get_pressed(), self.stick
        for _ in range(round(seconds / self.sim.config.dt)):
            if self.over:
                return
            self.sim.step(None if self.autopilot else manual_command(self.sim, keys, stick))
            if self.sim.ticks % 25 == 0:
                self.trail.append((self.sim.state.position, self.sim.estimator.position.copy()))
                self.trail = self.trail[-300:]

    def draw(self) -> None:
        self.screen.fill(SKY)
        for i in range(-40, 41, 5):
            self._line3d([i, -40, 0], [i, 40, 0], GRID, 1)
            self._line3d([-40, i, 0], [40, i, 0], GRID, 1)
        current = self.sim.gates_passed % len(self.sim.course)
        for i, gate in enumerate(self.sim.course):
            color, width = (NEXT, 5) if i == current else (OTHER, 2)
            corners = gate.corners
            for j in range(4):
                self._line3d(corners[j], corners[(j + 1) % 4], color, width)
        if not self.autopilot:
            self._draw_stick()
        self._draw_map(current)
        self._draw_text()

    def _draw_stick(self) -> None:
        """Dead zone at the centre, with a line out to the current deflection."""
        x, y = SIZE[0] // 2, SIZE[1] // 2
        turn, climb = self.stick
        end = (x - turn * MOUSE_RADIUS, y - climb * MOUSE_RADIUS)
        pygame.draw.circle(self.screen, OTHER, (x, y), round(MOUSE_RADIUS * MOUSE_DEAD_ZONE), 1)
        pygame.draw.line(self.screen, TEXT, (x, y), end)
        pygame.draw.circle(self.screen, TEXT, end, 4)

    def _line3d(self, a, b, color, width) -> None:
        state = self.sim.state
        ends = project(np.array([a, b], dtype=float), state.position, state.rotation)
        clipped = clip_near(*ends)
        if clipped is None:
            return
        center = np.array(SIZE) / 2
        points = [center + FOCAL * p[:2] / p[2] for p in clipped]
        # Points near the camera plane project millions of pixels away, so clip to the window.
        visible = self.screen.get_rect().inflate(200, 200).clipline(*points)
        if visible:
            pygame.draw.line(self.screen, color, *visible, width)

    def _draw_map(self, current: int) -> None:
        side = 230
        panel = pygame.Rect(SIZE[0] - side - 16, 16, side, side)
        pygame.draw.rect(self.screen, (24, 31, 44), panel)
        self.screen.set_clip(panel)

        def to_map(p):
            return (panel.centerx + p[0] * 4, panel.centery - p[1] * 4)

        for i, gate in enumerate(self.sim.course):
            c = gate.corners
            pygame.draw.line(
                self.screen, NEXT if i == current else OTHER, to_map(c[0]), to_map(c[1]), 3
            )
        for index, color in ((0, TRUTH), (1, ESTIMATE)):
            if len(self.trail) > 1:
                points = [to_map(pair[index]) for pair in self.trail]
                pygame.draw.lines(self.screen, color, False, points)
        pygame.draw.circle(self.screen, TRUTH, to_map(self.sim.state.position), 5)
        pygame.draw.circle(self.screen, ESTIMATE, to_map(self.sim.estimator.position), 5, 2)
        self.screen.set_clip(None)
        self._text("Metres east, north", (panel.left, panel.bottom + 8), TEXT)
        rows = (
            ("Actual", self.sim.state.position, TRUTH, 0),
            ("Believed", self.sim.estimator.position, ESTIMATE, 2),
        )
        for i, (label, position, color, outline) in enumerate(rows):
            y = panel.bottom + 32 + 24 * i
            pygame.draw.circle(self.screen, color, (panel.left + 6, y + 9), 5, outline)
            text = f"{label:<8} {position[0]:5.1f}, {position[1]:5.1f}"
            self._text(text, (panel.left + 20, y), color)

    def _draw_text(self) -> None:
        s = self.sim
        error = np.linalg.norm(s.estimator.position - s.state.position)
        speed = np.linalg.norm(s.state.velocity)
        rows = [
            (f"Gate {min(s.gates_passed + 1, s.total_gates)}/{s.total_gates}", TEXT),
            (f"Time {s.time:5.1f} s", TEXT),
            (f"Speed {speed:4.1f} m/s   Height {s.state.position[2]:4.1f} m", TEXT),
            ("Autopilot" if self.autopilot else "Manual", TEXT),
            ("GPS on", TEXT) if s.gps_on else ("GPS JAMMED", WARNING),
            ("Camera on", TEXT) if s.camera_on else ("CAMERA OFF", WARNING),
            (f"Position error {error:.2f} m", WARNING if error > 1 else TEXT),
        ]
        for i, (text, color) in enumerate(rows):
            self._text(text, (16, 16 + 24 * i), color)
        self._text(HELP, (16, SIZE[1] - 32), TEXT)
        if self.over:
            message = "Course complete" if s.gates_passed >= s.total_gates else "Off course"
            if s.crashed:
                message = "Crashed"
            self._text(f"{message}. Press R to fly again.", (SIZE[0] // 2 - 170, 120), NEXT)

    def _text(self, text: str, where: tuple[int, int], color) -> None:
        self.screen.blit(self.font.render(text, True, color), where)

    def run(self) -> None:
        clock = pygame.time.Clock()
        behind = 0.0
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    self.handle(event.key)
            # Carry the leftover so game time tracks real time. Cap it so a stall cannot snowball.
            behind = min(behind + clock.tick(60) / 1000, 0.05)
            dt = self.sim.config.dt
            ticks = int(behind / dt)
            self.advance(ticks * dt)
            behind -= ticks * dt
            self.draw()
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="changes wind and sensor errors")
    Game(parser.parse_args().seed).run()
    pygame.quit()


if __name__ == "__main__":
    main()
