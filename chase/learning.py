"""Learn both roles from scratch by playing against each other (PPO with a pool of past opponents)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .game import Game


def features(states):
    """What the networks see. Left and right are mirror images, so the runner is always put on the left."""
    x, y = states[:, 0], states[:, 1].abs()
    r = torch.hypot(x, y).clamp_min(1e-6)
    return torch.stack([x / 3, y / 3, x / r, y / r, torch.log(r), torch.hypot(x, y - 1) - 1], 1)


class Policy(nn.Module):
    """A policy and a value estimate.

    The car chooses between full left, straight and full right, which is what best play uses almost everywhere in this game.
    The runner's output is a direction vector, plus Gaussian noise while learning.
    """

    def __init__(self, role, width=64):
        super().__init__()
        if role not in ("pursuer", "evader"):
            raise ValueError("role must be pursuer or evader")
        self.role, outputs = role, 3 if role == "pursuer" else 2
        self.actor = nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, outputs))
        self.critic = nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        if role == "evader":
            self.log_std = nn.Parameter(torch.full((outputs,), -0.5))
        with torch.no_grad():
            self.actor[-1].weight *= 0.01

    def distribution(self, states):
        out = self.actor(features(states))
        if self.role == "pursuer":
            return torch.distributions.Categorical(logits=out)
        return torch.distributions.Independent(torch.distributions.Normal(out, self.log_std.clamp(-3, 0.5).exp()), 1)

    def value(self, states):
        return self.critic(features(states))[:, 0]

    def to_game(self, raw, states):
        """Network output to steering or direction, with the mirroring undone."""
        side = torch.where(states[:, 1] >= 0, 1.0, -1.0)
        if self.role == "pursuer":
            return (raw - 1.0) * side
        return torch.atan2(raw[:, 1] * side, raw[:, 0])

    def strategy(self):
        """The policy without its exploration noise, as a function on NumPy arrays."""
        @torch.no_grad()
        def act(states):
            s = torch.as_tensor(np.asarray(states), dtype=torch.float32)
            out = self.actor(features(s))
            return self.to_game(out.argmax(1) if self.role == "pursuer" else out, s).numpy().astype(float)
        return act


@dataclass
class TrainOptions:
    iterations: int = 600
    games: int = 512                            # played at the same time
    steps: int = 128                            # decisions per game and iteration
    dt: float = 0.1                             # time between decisions
    limit: float = 25.0                         # longest game
    start_radius: float = 5.0
    discount: float = 0.997
    trace: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    batches: int = 8
    rate: float = 3e-4
    entropy: float = 0.003
    past_share: float = 0.5                     # share of games against an earlier version of the opponent


def random_starts(game, n, radius, generator):
    """Positions spread over the disc, with extra weight on close range, where the game is decided."""
    r = game.capture + (radius - game.capture) * torch.rand(n, generator=generator)
    angle = 2 * np.pi * torch.rand(n, generator=generator)
    return torch.stack([r * torch.cos(angle), r * torch.sin(angle)], 1)


def step(game, s, u, psi, dt):
    """Game.step for tensors."""
    half = 0.5 * u * dt
    chord = dt * torch.sinc(half / np.pi)
    px = s[:, 0] + game.runner_speed * dt * torch.cos(psi) - chord * torch.cos(half)
    py = s[:, 1] + game.runner_speed * dt * torch.sin(psi) - chord * torch.sin(half)
    c, d = torch.cos(u * dt), torch.sin(u * dt)
    return torch.stack([c * px + d * py, -d * px + c * py], 1)


class Trainer:
    def __init__(self, game=None, options=None, seed=0):
        self.game, self.o = game or Game(), options or TrainOptions()
        torch.manual_seed(seed)
        self.generator = torch.Generator().manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.policies = {role: Policy(role) for role in ("pursuer", "evader")}
        self.optimizers = {role: torch.optim.Adam(p.parameters(), self.o.rate, eps=1e-5) for role, p in self.policies.items()}
        self.pool = {role: [copy.deepcopy(p)] for role, p in self.policies.items()}
        self.state = random_starts(self.game, self.o.games, self.o.start_radius, self.generator)
        self.age = torch.zeros(self.o.games)
        self.history = []

    @torch.no_grad()
    def collect(self, learner):
        """Play with `learner` improving and the other side fixed: partly the newest opponent, partly older ones."""
        o, me = self.o, self.policies[learner]
        other = "evader" if learner == "pursuer" else "pursuer"
        past = self.pool[other][self.rng.integers(len(self.pool[other]))]
        old = torch.arange(o.games) < int(o.past_share * o.games)
        sign = -1.0 if learner == "pursuer" else 1.0
        keep = {k: [] for k in ("states", "raw", "logp", "reward", "value", "done", "next_value")}
        caught_after = []
        for _ in range(o.steps):
            s = self.state
            d = me.distribution(s)
            raw = d.sample()
            mine = me.to_game(raw, s)
            theirs = torch.where(old, past.to_game(past.distribution(s).sample(), s),
                                 self.policies[other].to_game(self.policies[other].distribution(s).sample(), s))
            u, psi = (mine, theirs) if learner == "pursuer" else (theirs, mine)
            after = step(self.game, s, u, psi, o.dt)
            caught = torch.hypot(after[:, 0], after[:, 1]) <= self.game.capture
            self.age += o.dt
            over = self.age >= o.limit
            keep["states"].append(s)
            keep["raw"].append(raw)
            keep["logp"].append(d.log_prob(raw))
            keep["reward"].append(torch.full((o.games,), sign * o.dt))
            keep["value"].append(me.value(s))
            keep["next_value"].append(torch.where(caught, 0.0, me.value(after)))         # running out of time is not an ending
            keep["done"].append(caught | over)
            caught_after.append(self.age[caught])
            fresh = random_starts(self.game, o.games, o.start_radius, self.generator)
            self.state = torch.where((caught | over)[:, None], fresh, after)
            self.age = torch.where(caught | over, 0.0, self.age)
        data = {k: torch.stack(v) for k, v in keep.items()}
        advantage, running = torch.zeros_like(data["reward"]), torch.zeros(o.games)
        for t in reversed(range(o.steps)):
            delta = data["reward"][t] + o.discount * data["next_value"][t] - data["value"][t]
            running = delta + o.discount * o.trace * (~data["done"][t]) * running
            advantage[t] = running
        data["advantage"], data["target"] = advantage, advantage + data["value"]
        times = torch.cat(caught_after)
        return {k: v.flatten(0, 1) for k, v in data.items()}, float(times.mean()) if len(times) else float("nan")

    def improve(self, learner, data):
        o, me, optimizer = self.o, self.policies[learner], self.optimizers[learner]
        n = len(data["states"])
        advantage = (data["advantage"] - data["advantage"].mean()) / (data["advantage"].std() + 1e-8)
        for _ in range(o.epochs):
            for pick in torch.randperm(n, generator=self.generator).chunk(o.batches):
                d = me.distribution(data["states"][pick])
                ratio = (d.log_prob(data["raw"][pick]) - data["logp"][pick]).exp()
                a = advantage[pick]
                gain = torch.minimum(ratio * a, ratio.clamp(1 - o.clip, 1 + o.clip) * a).mean()
                miss = (me.value(data["states"][pick]) - data["target"][pick]).pow(2).mean()
                loss = -gain + 0.5 * miss - o.entropy * d.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(me.parameters(), 0.5)
                optimizer.step()

    def train(self, on_iteration=None):
        for k in range(self.o.iterations):
            for group in (g for opt in self.optimizers.values() for g in opt.param_groups):
                group["lr"] = self.o.rate * (1 - 0.9 * k / self.o.iterations)
            row = {"iteration": k}
            for learner in ("pursuer", "evader"):
                data, seconds = self.collect(learner)
                self.improve(learner, data)
                row[learner] = seconds
            self.history.append(row)
            if k % 10 == 9:
                for role, policy in self.policies.items():
                    self.pool[role].append(copy.deepcopy(policy))
            if on_iteration:
                on_iteration(k, self)
        return self.policies


def save(policies, path):
    torch.save({role: p.state_dict() for role, p in policies.items()}, path)


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policies = {}
    for role, weights in saved.items():
        policies[role] = Policy(role)
        policies[role].load_state_dict(weights)
    return policies
