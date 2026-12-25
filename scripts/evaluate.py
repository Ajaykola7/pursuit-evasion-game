"""Every number in the README.

    python3 scripts/evaluate.py solve            solve the game and save weights/solution.npz
    python3 scripts/evaluate.py threshold        compare the solver with Isaacs' exact condition for capture
    python3 scripts/evaluate.py tournament       every car against every runner, and each one's worst case
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import pathlib
import sys
from multiprocessing import get_context

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chase import solver  # noqa: E402
from chase.game import Game, play, scattered  # noqa: E402
from chase.strategies import EVADERS, PURSUERS  # noqa: E402

LIMIT = 40.0                                   # a chase still going after this long counts as 40 s and as an escape
SEEDS = (0, 1, 2)
HORIZON = 200.0                                # seconds of play the comparison with theory looks ahead


def everyone():
    """All strategies by name: (cars, runners)."""
    from chase import learning

    solved = solver.load(ROOT / "weights/solution.npz")
    cars, runners = {**PURSUERS, "Solved": solved.pursuer}, {**EVADERS, "Solved": solved.evader}
    for seed in SEEDS:
        path = ROOT / f"weights/learned_{seed}.pt"
        if path.exists():
            policies = learning.load(path)
            cars[f"Learned {seed}"], runners[f"Learned {seed}"] = policies["pursuer"].strategy(), policies["evader"].strategy()
    return solved, cars, runners


def starts(game, count=400):
    return scattered(game, count, np.random.default_rng(2024))     # not the positions used during training


def summary(times):
    return {"mean": float(np.minimum(times, LIMIT).mean()), "escapes": float(np.isinf(times).mean())}


def job(task):
    import torch

    torch.set_num_threads(1)
    kind, name, other = task
    solved, cars, runners = everyone()
    game, z = solved.game, starts(solved.game)
    if kind == "game":
        return kind, name, other, summary(play(game, z, cars[name], runners[other], limit=LIMIT))
    # The best reply to this one strategy, from the same solver with the strategy built in. Reading the result
    # with different margins gives slightly different opponents; all of them are tried.
    if kind == "against car":
        reply = solver.solve(game, pursuer=cars[name])
        found = [summary(play(game, z, cars[name], lambda s: reply.evader(s, margin), limit=LIMIT)) for margin in (0.0, 0.07, 0.13, 0.2)]
        return kind, name, other, max(found, key=lambda r: r["mean"])
    reply = solver.solve(game, evader=runners[name])
    found = [summary(play(game, z, lambda s: reply.pursuer(s, margin), runners[name], limit=LIMIT)) for margin in (0.0, 0.07, 0.13)]
    return kind, name, other, min(found, key=lambda r: r["mean"])


def tournament(workers):
    solved, cars, runners = everyone()
    tasks = [("against car", c, "") for c in cars] + [("against runner", r, "") for r in runners] + [("game", c, r) for c in cars for r in runners]
    with get_context("spawn").Pool(workers) as pool:
        results = pool.map(job, tasks, chunksize=1)
    table = {(k, a, b): r for k, a, b, r in results}
    percent = lambda share: "<1%" if share < 0.005 else f"{100 * share:.0f}%"                                       # noqa: E731
    show = lambda r: f"{r['mean']:.1f} s" + (f" ({percent(r['escapes'])} escape)" if r["escapes"] else "")          # noqa: E731
    worst_car = {c: max([table["against car", c, ""]] + [table["game", c, r] for r in runners], key=lambda r: r["mean"]) for c in cars}
    worst_runner = {r: min([table["against runner", r, ""]] + [table["game", c, r] for c in cars], key=lambda q: q["mean"]) for r in runners}
    print("| Car \\ Runner | " + " | ".join(runners) + " | Worst case |\n|" + "---|" * (len(runners) + 2))
    for c in cars:
        print(f"| {c} | " + " | ".join(show(table["game", c, r]) for r in runners) + f" | {show(worst_car[c])} |")
    print("| Worst case | " + " | ".join(show(worst_runner[r]) for r in runners) + " | |")
    value = float(solved.capture_time(starts(solved.game)).mean())
    print(f"\nsolver's prediction for best play on both sides: {value:.2f} s")
    (ROOT / "results/tournament.json").write_text(json.dumps({"value": value, "games": [
        {"kind": k, "name": a, "opponent": b, **r} for (k, a, b), r in table.items()], "worst_case_car": worst_car, "worst_case_runner": worst_runner}, indent=1) + "\n")


def try_capture(task):
    """Near the limit the car needs many laps to catch the runner, so this looks much further ahead than usual."""
    speed, share = task
    game = Game(speed, share * Game(speed, 1.0).capture_needed())
    times = solver.solve(game, limit=HORIZON).capture_time(starts(game))
    caught = np.isfinite(times)
    return {"runner_speed": speed, "capture_over_needed": share, "horizon": HORIZON, "free": float((~caught).mean()),
            "median_time_where_caught": float(np.median(times[caught])) if caught.any() else None}


def threshold(workers):
    tasks = [(speed, share) for speed in (0.5, 0.7) for share in (0.7, 0.85, 1.0, 1.15, 1.3, 2.0)]
    with get_context("spawn").Pool(workers) as pool:
        results = pool.map(try_capture, tasks, chunksize=1)
    print("| Reach compared with the limit | " + " | ".join(f"{share:g}" for speed, share in tasks if speed == 0.5) + " |")
    for speed in (0.5, 0.7):
        print(f"| Still free, runner at {speed:g} of the car's speed | " + " | ".join(f"{100 * r['free']:.0f}%" for r in results if r["runner_speed"] == speed) + " |")
    (ROOT / "results/threshold.json").write_text(json.dumps(results, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("solve", "threshold", "tournament"))
    parser.add_argument("--workers", type=int, default=5)
    arguments = parser.parse_args()
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    if arguments.what == "solve":
        solver.save(solver.solve(Game()), ROOT / "weights/solution.npz")
    elif arguments.what == "threshold":
        threshold(arguments.workers)
    else:
        tournament(arguments.workers)


if __name__ == "__main__":
    main()
