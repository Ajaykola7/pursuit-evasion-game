"""Let a car and a runner learn the game by playing against each other, and track how they do against the solved game.

    python3 train.py --seed 0 --iterations 600

Needs weights/solution.npz from `python3 scripts/evaluate.py solve` to score the progress.
"""

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from chase import learning, solver
from chase.game import play, scattered

ROOT = pathlib.Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--name", help="for the output files; default: the seed")
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    solved = solver.load(ROOT / "weights/solution.npz")
    starts = scattered(solved.game, 200, np.random.default_rng(12345))
    progress, begin = [], time.time()

    def report(k, trainer):
        if (k + 1) % 20:
            return
        car, runner = (trainer.policies[role].strategy() for role in ("pursuer", "evader"))
        seconds = lambda one, other: float(np.minimum(play(solved.game, starts, one, other), 40).mean())                                # noqa: E731
        row = {"iteration": k + 1, "each_other": seconds(car, runner), "car_against_solved": seconds(car, solved.evader),
               "runner_against_solved": seconds(solved.pursuer, runner)}
        progress.append(row)
        print(f"{k + 1:4d}  against each other {row['each_other']:5.2f} s, car against the solved runner {row['car_against_solved']:5.2f} s, "
              f"runner against the solved car {row['runner_against_solved']:5.2f} s  ({time.time() - begin:.0f} s)", flush=True)

    trainer = learning.Trainer(solved.game, learning.TrainOptions(iterations=arguments.iterations), arguments.seed)
    policies = trainer.train(report)
    name = arguments.name or str(arguments.seed)
    out = ROOT / f"weights/learned_{name}.pt"
    learning.save(policies, out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/training_{name}.json").write_text(json.dumps(progress, indent=1) + "\n")
    print(f"best play on both sides: {solved.capture_time(starts).mean():.2f} s; wrote {out}")


if __name__ == "__main__":
    main()
