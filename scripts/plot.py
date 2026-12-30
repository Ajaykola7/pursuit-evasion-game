"""Draw docs/game.png: the solved game, two chases against the solved runner, and the learning curves."""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chase import solver  # noqa: E402
from chase.game import absolute_paths, scattered  # noqa: E402
from chase.strategies import chase_directly  # noqa: E402

INK, MUTED, GRID, BLUE, ORANGE = "#1f2430", "#6b7280", "#e5e8ef", "#2563eb", "#d97706"
START = [0.3, 0.9]


def frame(axes, title):
    axes.set_title(title, loc="left", fontsize=12, color=INK)
    axes.tick_params(colors=MUTED, length=3)
    for side in axes.spines.values():
        side.set_color("#cfd5e0")


def chase(axes, game, pursuer, evader, title, limit):
    cars, runners = absolute_paths(game, START, pursuer, evader, limit=limit)
    axes.plot(*cars[:, :2].T, color=BLUE, lw=2, label="Car")
    axes.plot(*runners.T, color=ORANGE, lw=2, label="Runner")
    for path, color in ((cars[:, :2], BLUE), (runners, ORANGE)):
        axes.plot(*path[0], "o", ms=7, color=color, mec="white", mew=1.5)
    caught = np.linalg.norm(cars[-1, :2] - runners[-1]) <= game.capture + 1e-6
    if caught:
        axes.add_patch(plt.Circle(cars[-1, :2], game.capture, fill=False, color=INK, lw=1.2))
    axes.set_aspect("equal", adjustable="datalim")
    axes.margins(0.12)
    axes.set_xticks([])
    axes.set_yticks([])
    frame(axes, title)
    end = 0.02 * (len(cars) - 1)
    axes.text(0.03, 0.04, f"caught after {end:.1f} s" if caught else f"still free after {end:.0f} s", transform=axes.transAxes, color=MUTED, fontsize=10.5)


def main():
    solved = solver.load(ROOT / "weights/solution.npz")
    game, w = solved.game, solved.half_width
    figure = plt.figure(figsize=(13, 8.6), dpi=110)
    grid = figure.add_gridspec(2, 2, height_ratios=(1.35, 1), hspace=0.24, wspace=0.14, left=0.05, right=0.98, top=0.955, bottom=0.065)

    axes = figure.add_subplot(grid[0, 0])
    blues = LinearSegmentedColormap.from_list("blues", ["#eef4ff", "#9dbdf5", "#2f62c9", "#132a5e"])
    image = axes.imshow(solved.time, origin="lower", extent=(-w, w, -w, w), cmap=blues, interpolation="bilinear")
    line = game.barrier(np.linspace(0, 3.1, 200))
    for side in (1, -1):
        axes.plot(line[:, 0], side * line[:, 1], color=ORANGE, lw=2, label="Barrier, from theory" if side == 1 else None)
    axes.fill([-0.16, 0.22, -0.16], [-0.14, 0, 0.14], color=INK, zorder=5)
    axes.set_xlim(-4, 4)
    axes.set_ylim(-3.4, 3.4)
    frame(axes, "Time to capture, by where the runner is")
    axes.set_xlabel("ahead of the car (turning radii)", color=MUTED)
    axes.set_ylabel("to its left", color=MUTED)
    axes.legend(frameon=False, loc="lower left", labelcolor=INK)
    bar = figure.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    bar.set_label("seconds", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0)

    right = grid[0, 1].subgridspec(1, 2, wspace=0.08)
    first = figure.add_subplot(right[0, 0])
    chase(first, game, chase_directly, solved.evader, "Car turns straight at the runner", 14.0)
    first.legend(frameon=False, loc="upper left", labelcolor=INK)
    chase(figure.add_subplot(right[0, 1]), game, solved.pursuer, solved.evader, "Car plays the solution", 40.0)

    runs = [json.loads(path.read_text()) for path in sorted((ROOT / "results").glob("training_[0-9].json"))]
    best = solved.capture_time(scattered(game, 200, np.random.default_rng(12345))).mean()           # from the starts train.py scores on
    for column, (key, title, color) in enumerate((("car_against_solved", "Learned car: lower is better", BLUE),
                                                  ("runner_against_solved", "Learned runner: higher is better", ORANGE))):
        axes = figure.add_subplot(grid[1, column])
        for line, shade, label in (("each_other", "#9aa3b2", "against its own training partner"), (key, color, "against the solved runner" if not column else "against the solved car")):
            for k, run in enumerate(runs):
                axes.plot([r["iteration"] for r in run], [r[line] for r in run], color=shade, lw=1.8, alpha=0.9, label=None if k else label)
        axes.legend(frameon=False, loc="lower right", labelcolor=INK)
        axes.axhline(best, color=INK, lw=1.2, ls="--")
        axes.text(runs[0][-1]["iteration"], best + 0.25, "best play on both sides", ha="right", va="bottom", color=INK, fontsize=10)
        axes.grid(axis="y", color=GRID, lw=0.8)
        axes.set_axisbelow(True)
        axes.set_ylim(0, None)
        axes.set_xlabel("training round (three runs)", color=MUTED)
        axes.set_ylabel("seconds until capture", color=MUTED)
        frame(axes, title)
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
    (ROOT / "docs").mkdir(exist_ok=True)
    figure.savefig(ROOT / "docs/game.png", metadata={"Software": None})


if __name__ == "__main__":
    main()
