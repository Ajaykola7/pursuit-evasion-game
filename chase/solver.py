"""Solve the game on a grid by dynamic programming.

The capture time T obeys the Hamilton-Jacobi-Isaacs equation. On a grid, with a
short time step, it reads

    T(here) = dt + min over steering, max over directions of T(where that leads).

The runner may go anywhere on a small circle, so its best reply is the largest
value on that circle.

T jumps at the so-called barrier: on one side the runner is caught at once, on the
other it slips past and the car has to come round again. Between grid points T is
interpolated directly, with "never" standing for a large number. Interpolating
exp(-T) instead looks tidier but lets a little "caught" leak across the barrier at
every step, and then even a runner who can dodge for ever seems to be caught.

The same recursion with one player's strategy held fixed gives the best reply
to that strategy, and with it an answer to: how much can a clever opponent
take advantage of this?
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates, maximum_filter, minimum_filter

from .game import Game

NEVER = 1e3                                                        # stands for "never caught" where numbers are needed
STEERING = np.array([-1.0, 0.0, 1.0])                              # best play in this game uses full lock or none almost everywhere


@dataclass
class Solution:
    game: Game
    half_width: float
    time: np.ndarray                           # T on the grid, rows are y and columns x; infinite where nobody is ever caught
    dt: float
    fixed_pursuer: Optional[Callable] = None   # set when this is the best reply to a given strategy
    fixed_evader: Optional[Callable] = None
    _margins: dict = field(default_factory=dict, repr=False)
    _filled: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def cell(self):
        return 2 * self.half_width / (self.time.shape[0] - 1)

    def _index(self, states):
        return np.stack([(states[..., 1] + self.half_width) / self.cell, (states[..., 0] + self.half_width) / self.cell])

    def _interpolate(self, grid, states):
        return map_coordinates(grid, self._index(np.asarray(states, float)), order=1, mode="nearest")

    def capture_time(self, states):
        """Seconds until capture with best play, infinite where the runner can dodge for ever."""
        known = np.isfinite(self.time)
        v = self._interpolate(np.where(known, self.time, NEVER), states)
        return np.where(v <= self.time[known].max(initial=0.0), v, np.inf)

    def _guide(self):
        """T, and where nobody is ever caught, how deep inside that region a position is.

        Without this, all positions there look equally good, and a runner who
        does not care where in it they stand soon wanders out.
        """
        if self._filled is None:
            never = ~np.isfinite(self.time)
            depth = distance_transform_edt(never) * self.cell if not never.all() else 0.0
            self._filled = np.where(never, NEVER + depth, self.time)
        return self._filled

    # The two optimal strategies: look one step ahead and take the best option.
    #
    # Best play often runs right along the barrier, where T drops by many seconds
    # from one grid cell to the next and a small error tips the player over the
    # edge. So the runner reads the map with a safety margin: the smallest T
    # within `margin` of a position. The car can do the same with the largest,
    # but it is better off without: the margin blurs the lines where turning left
    # and turning right are equally good, and a runner who stays on such a line
    # can keep the car changing its mind for ever.

    def _with_margin(self, margin, pick):
        cells = int(round(margin / self.cell))
        if cells == 0:
            return self
        key = cells, pick
        if key not in self._margins:
            dy, dx = np.mgrid[-cells:cells + 1, -cells:cells + 1]
            time = pick(self.time, footprint=dx ** 2 + dy ** 2 <= cells ** 2, mode="nearest")
            self._margins[key] = Solution(self.game, self.half_width, time, self.dt, self.fixed_pursuer, self.fixed_evader)
        return self._margins[key]

    def _ahead(self, states, steering, directions):
        after = self.game.step(states[:, None, None], steering[:, :, None], directions[:, None, :], self.dt)
        return self._interpolate(self._guide(), after)

    def _options(self, states, directions):
        steering = STEERING[None] if self.fixed_pursuer is None else np.clip(self.fixed_pursuer(states), -1, 1)[:, None]
        psi = np.linspace(-np.pi, np.pi, directions, endpoint=False)[None] if self.fixed_evader is None else self.fixed_evader(states)[:, None]
        return steering, psi

    def pursuer(self, states, margin=0.0):
        states = np.asarray(states, float)
        steering, psi = self._options(states, 16)
        value = self._with_margin(margin, maximum_filter)._ahead(states, steering, psi).max(2)
        return steering[0][value.argmin(1)]

    def evader(self, states, margin=0.07):
        states = np.asarray(states, float)
        steering, psi = self._options(states, 48)
        return psi[0][self._with_margin(margin, minimum_filter)._ahead(states, steering, psi).min(1).argmax(1)]


def save(solution, path):
    np.savez_compressed(path, time=solution.time.astype(np.float32), half_width=solution.half_width, dt=solution.dt,
                        runner_speed=solution.game.runner_speed, capture=solution.game.capture)


def load(path):
    with np.load(path) as f:
        game = Game(float(f["runner_speed"]), float(f["capture"]))
        return Solution(game, float(f["half_width"]), f["time"].astype(float), float(f["dt"]))


def solve(game, half_width=6.0, cells=361, step_cells=2.0, directions=32, tolerance=1e-3, limit=60.0, pursuer=None, evader=None):
    """Capture time under best play by both, or against a fixed strategy for one of them.

    pursuer / evader: functions from states (n, 2) to steering / direction. Giving
    one returns what the best possible opponent achieves against it.
    States that leave the grid count as "still far away": they are held at its edge.
    """
    axis = np.linspace(-half_width, half_width, cells)
    cell = axis[1] - axis[0]
    dt = step_cells * cell                                         # the car covers step_cells cells per step
    xx, yy = np.meshgrid(axis, axis)
    states = np.stack([xx, yy], -1).reshape(-1, 2)
    target = game.caught(states)
    outside = np.flatnonzero(~target)
    z = states[outside]
    psi = np.linspace(-np.pi, np.pi, directions, endpoint=False)
    steering = STEERING[None, :] if pursuer is None else np.clip(np.asarray(pursuer(z), float), -1, 1)[:, None]
    headings = psi[None, :] if evader is None else np.asarray(evader(z), float)[:, None]
    value = np.where(target, 0.0, limit)                           # starts as "never caught" and can only come down
    # Where every choice leads does not change between sweeps, so work out the interpolation once.
    plans = []
    for i in range(steering.shape[1]):
        row = []
        for j in range(headings.shape[1]):
            after = np.clip(game.step(z, steering[:, i], headings[:, j], dt), -half_width, half_width)
            at = (after + half_width) / cell
            base = np.minimum(at.astype(np.int32), cells - 2)
            part = (at - base).astype(np.float32)
            row.append((base[:, 1] * cells + base[:, 0], part[:, 0], part[:, 1]))
        plans.append(row)
    for _ in range(int(limit / dt)):
        best = None
        for row in plans:
            worst = None
            for corner, fx, fy in row:
                v = ((value[corner] * (1 - fx) + value[corner + 1] * fx) * (1 - fy)
                     + (value[corner + cells] * (1 - fx) + value[corner + cells + 1] * fx) * fy)
                worst = v if worst is None else np.maximum(worst, v)
            best = worst if best is None else np.minimum(best, worst)
        new = np.minimum(dt + best, limit)
        change = np.abs(new - value[outside]).max()
        value[outside] = new
        if change < tolerance:
            break
    time = np.where(value < 0.95 * limit, value, np.inf)
    return Solution(game, half_width, time.reshape(cells, cells), dt, pursuer, evader)
