"""Hand-made strategies. Each maps relative positions (n, 2) to steering (car) or direction (runner)."""

from __future__ import annotations

import numpy as np


def chase_directly(states, gain=3.0):
    """Car: always turn towards the runner. The obvious choice, and a bad one at close range."""
    return np.clip(gain * np.arctan2(states[:, 1], states[:, 0]), -1, 1)


def make_room_first(states, reach=2.2):
    """Car: a runner inside the turning circle cannot be reached, so drive away from it first and then come back."""
    x, y = states[:, 0], states[:, 1]
    unreachable = np.hypot(x, np.abs(y) - 1) < 1.0                  # inside the circle the car would turn on
    behind = (x < 0) & (np.hypot(x, y) < reach)
    return np.where(unreachable | behind, 0.0, chase_directly(states))


def run_away(states):
    """Runner: straight away from the car."""
    return np.arctan2(states[:, 1], states[:, 0])


def sidestep(states, close=1.6):
    """Runner: run away, but when the car is close jump to the side it finds hardest to turn to."""
    away = np.arctan2(states[:, 1], states[:, 0])
    side = np.where(states[:, 1] >= 0, np.pi / 2, -np.pi / 2)
    ahead = (states[:, 0] > 0) & (np.hypot(states[:, 0], states[:, 1]) < close)
    return np.where(ahead, side, away)


PURSUERS = {"Chase directly": chase_directly, "Make room first": make_room_first}
EVADERS = {"Run away": run_away, "Sidestep": sidestep}
