"""Watch a chase.

    python3 demo.py                                                writes out/chase.gif
    python3 demo.py --car "Chase directly" --runner Solved --start 0.3 0.9
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from chase import learning, solver
from chase.game import absolute_paths
from chase.strategies import EVADERS, PURSUERS

ROOT = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, INK = "#2563eb", "#d97706", "#1f2430"


def main():
    solved, learned = solver.load(ROOT / "weights/solution.npz"), learning.load(ROOT / "weights/learned_0.pt")
    cars = {**PURSUERS, "Solved": solved.pursuer, "Learned": learned["pursuer"].strategy()}
    runners = {**EVADERS, "Solved": solved.evader, "Learned": learned["evader"].strategy()}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--car", choices=cars, default="Learned")
    parser.add_argument("--runner", choices=runners, default="Learned")
    parser.add_argument("--start", type=float, nargs=2, default=(0.3, 0.9), metavar=("AHEAD", "LEFT"), help="where the runner starts, seen from the car")
    parser.add_argument("--limit", type=float, default=25.0, help="seconds")
    parser.add_argument("--out", default="out/chase.gif")
    arguments = parser.parse_args()

    path, runner = absolute_paths(solved.game, arguments.start, cars[arguments.car], runners[arguments.runner], limit=arguments.limit)
    caught = np.linalg.norm(path[-1, :2] - runner[-1]) <= solved.game.capture + 1e-9
    print(f"{'caught' if caught else 'still free'} after {0.02 * (len(path) - 1):.1f} s; with best play on both sides it takes "
          f"{solved.capture_time(np.array([arguments.start]))[0]:.1f} s")

    every = 5                                                      # ten pictures a second
    frames = list(range(0, len(path), every)) + [len(path) - 1] * 10
    low, high = np.minimum(path[:, :2].min(0), runner.min(0)) - 0.6, np.maximum(path[:, :2].max(0), runner.max(0)) + 0.6
    figure, axes = plt.subplots(figsize=(6.4, 6.4 * np.clip((high - low)[1] / (high - low)[0], 0.5, 1.4)), dpi=90)
    figure.subplots_adjust(0, 0, 1, 0.93)
    axes.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
    axes.set_axis_off()
    car_line, = axes.plot([], [], color=BLUE, lw=1.6, alpha=0.6)
    run_line, = axes.plot([], [], color=ORANGE, lw=1.6, alpha=0.6)
    body = axes.add_patch(plt.Polygon(np.zeros((3, 2)), color=BLUE, zorder=3))
    reach = axes.add_patch(plt.Circle((0, 0), solved.game.capture, fill=False, color=BLUE, lw=1, ls=":"))
    dot, = axes.plot([], [], "o", color=ORANGE, ms=9, zorder=4)
    title = axes.set_title("", loc="left", fontsize=11, color=INK)
    shape = np.array([[0.22, 0.0], [-0.14, 0.12], [-0.14, -0.12]])

    def show(k):
        x, y, heading = path[k]
        c, s = np.cos(heading), np.sin(heading)
        body.set_xy(shape @ np.array([[c, s], [-s, c]]) + [x, y])
        reach.center = x, y
        car_line.set_data(*path[: k + 1, :2].T)
        run_line.set_data(*runner[: k + 1].T)
        dot.set_data(runner[k, :1], runner[k, 1:])
        title.set_text(f"  {0.02 * k:4.1f} s" + ("   caught" if caught and k == len(path) - 1 else ""))

    out = pathlib.Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(figure, show, frames=frames).save(out, writer=PillowWriter(fps=1 / (0.02 * every)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
