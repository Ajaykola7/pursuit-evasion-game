"""The rules.

A car drives at speed 1 and cannot turn tighter than a circle of radius 1. A
runner is slower but can change direction at once. The car wants to get within
`capture` of the runner as soon as possible; the runner wants to delay that.

Everything that matters is where the runner is as seen from the car: x ahead,
y to the left. Steering u is between -1 (hard right) and 1 (hard left). The
runner chooses a direction psi, also as seen from the car.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Game:
    runner_speed: float = 0.5                  # relative to the car
    capture: float = 0.4                       # relative to the car's turning radius

    def __post_init__(self):
        if not 0 < self.runner_speed < 1 or not self.capture > 0:
            raise ValueError("the runner must be slower than the car and the capture distance positive")

    def capture_needed(self):
        """Isaacs' condition: with a smaller capture distance than this, the runner can dodge for ever."""
        g = self.runner_speed
        return float(np.sqrt(1 - g * g) + g * np.arcsin(g) - 1)

    def barrier(self, before):
        """The exact barrier on the left side (y > 0); mirror it for the right.

        From a point just outside this curve the runner slips past the car, from
        just inside it is caught. Found by running the closest possible miss
        backwards: `before` is the time left until the runner grazes the capture
        circle, with the car turning as hard as it can and the runner going straight.
        """
        t = np.asarray(before, float)
        graze = np.arccos(self.runner_speed)                       # at this angle the distance stops shrinking
        along = self.capture - self.runner_speed * t
        dx, dy = along * np.cos(graze) + np.sin(t), along * np.sin(graze) - 1 + np.cos(t)
        return np.stack([np.cos(t) * dx - np.sin(t) * dy, np.sin(t) * dx + np.cos(t) * dy], -1)

    def step(self, state, u, psi, dt):
        """Exact motion for dt with steering and the runner's absolute direction held still."""
        u = np.asarray(u, float)
        half = 0.5 * u * dt
        chord = dt * np.sinc(half / np.pi)
        px = state[..., 0] + self.runner_speed * dt * np.cos(psi) - chord * np.cos(half)
        py = state[..., 1] + self.runner_speed * dt * np.sin(psi) - chord * np.sin(half)
        c, s = np.cos(u * dt), np.sin(u * dt)
        return np.stack([c * px + s * py, -s * px + c * py], -1)

    def caught(self, state):
        return np.hypot(state[..., 0], state[..., 1]) <= self.capture


def play(game, start, pursuer, evader, dt=0.02, limit=40.0):
    """Run many chases at once. Strategies map states (n, 2) to steering or direction.

    Returns the capture time of each, infinite where the runner was still free at the limit.
    """
    state = np.array(start, float)
    time = np.full(len(state), np.inf)
    running = np.flatnonzero(~game.caught(state))
    time[game.caught(state)] = 0.0
    for k in range(int(round(limit / dt))):
        if len(running) == 0:
            break
        s = state[running]
        u = np.clip(pursuer(s), -1, 1)
        s = game.step(s, u, evader(s), dt)
        state[running] = s
        done = game.caught(s)
        time[running[done]] = (k + 1) * dt
        running = running[~done]
    return time


def absolute_paths(game, start, pursuer, evader, dt=0.02, limit=40.0):
    """One chase in the world frame, for drawing: car poses (x, y, heading) and runner positions."""
    car, state = np.zeros(3), np.array(start, float)
    cars, runners = [car.copy()], [state.copy()]
    for _ in range(int(round(limit / dt))):
        if game.caught(state):
            break
        u = float(np.clip(pursuer(state[None])[0], -1, 1))
        psi = float(evader(state[None])[0])
        state = game.step(state, u, psi, dt)
        half = 0.5 * u * dt
        chord = dt * np.sinc(half / np.pi)
        car = np.array([car[0] + chord * np.cos(car[2] + half), car[1] + chord * np.sin(car[2] + half), car[2] + u * dt])
        c, s = np.cos(car[2]), np.sin(car[2])
        cars.append(car.copy())
        runners.append(car[:2] + [c * state[0] - s * state[1], s * state[0] + c * state[1]])
    return np.array(cars), np.array(runners)


def scattered(game, count, rng, nearest=0.1, farthest=4.0):
    """Random starting positions, as many close to the car as far from it."""
    r, angle = rng.uniform(game.capture + nearest, farthest, count), rng.uniform(-np.pi, np.pi, count)
    return np.column_stack([r * np.cos(angle), r * np.sin(angle)])
