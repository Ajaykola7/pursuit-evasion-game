# pursuit-evasion-game

A fast car that cannot turn sharply chases a slower runner who can dodge. Who wins, and how should each of them move? This is the *homicidal chauffeur*, a classic differential game from Rufus Isaacs' work at RAND. Here it is solved numerically, played by hand-made strategies, and learned from scratch by two neural networks playing each other. The solved game then shows how good, and how exploitable, each of them really is.

![Solved game, two chases, and learning curves](docs/game.png)

## Quick start

```bash
pip install -r requirements.txt
python3 demo.py                                                     # learned car against learned runner, as out/chase.gif
python3 demo.py --car "Chase directly" --runner Solved              # the obvious strategy against a perfect dodger
python3 -m unittest discover -s tests -t .                          # 19 tests
```

In your own code:

```python
import numpy as np
from chase import solver
from chase.game import Game, play

game = Game(runner_speed=0.5, capture=0.4)          # relative to the car's speed and turning radius
solution = solver.solve(game)                       # one to two minutes

start = np.array([[0.3, 0.9]])                      # the runner is 0.3 ahead and 0.9 to the left
solution.capture_time(start)                        # with perfect play on both sides
play(game, start, my_car, solution.evader)          # your own strategy against a perfect runner
```

## Results

Seconds until the car catches the runner, averaged over 400 random starts. The car wants it short, the runner long. "Escape" is the share of starts from which the runner was still free after 40 s, which count as 40 s.

| Car \ Runner | Run away | Sidestep | Solved | Learned 0 | Learned 1 | Learned 2 | Worst case |
|---|---|---|---|---|---|---|---|
| Chase directly | 6.6 s | 8.6 s (7% escape) | 27.3 s (62% escape) | 23.8 s (51% escape) | 24.6 s (54% escape) | 23.6 s (50% escape) | 28.1 s (65% escape) |
| Make room first | 8.0 s | 7.7 s | 28.2 s (64% escape) | 10.4 s | 11.2 s (1% escape) | 10.5 s (<1% escape) | 30.8 s (53% escape) |
| Solved | 10.3 s | 9.2 s | 11.5 s | 11.5 s | 11.5 s | 11.5 s | 11.5 s |
| Learned 0 | 9.9 s | 8.9 s | 27.4 s (62% escape) | 11.3 s | 11.3 s | 11.3 s | 28.0 s (65% escape) |
| Learned 1 | 10.1 s | 9.0 s | 27.4 s (62% escape) | 11.4 s | 11.4 s | 11.4 s | 28.1 s (65% escape) |
| Learned 2 | 9.8 s | 8.8 s | 27.4 s (62% escape) | 11.3 s | 11.3 s | 11.3 s | 28.0 s (65% escape) |
| Worst case | 6.6 s | 5.7 s | 8.3 s | 7.7 s | 8.0 s | 7.8 s | |

The worst case is the strongest opponent found: either one from the table, or the best reply computed against that one strategy. With best play on both sides it should take 12 s, according to the solver.

- **The obvious strategy is a trap.** Turning straight at the runner is the fastest way to catch one who just runs. A good dodger steps inside the car's turning circle, and from 62% of the starts the car then circles for ever.
- **The solution has to drive away first.** The solved car leaves, turns round at a distance and comes back, as in the figure. It is slower against weak runners, but nobody in the table, and no reply computed against it, lasts longer than 11.5 s.
- **The learned cars look perfect and are not.** All three catch every learned runner within a few tenths of a second of the best possible time. The solved runner still escapes them from 62% of the starts. Without a solver to test them against, nothing in the training would have shown it.
- **The learned runners really are good.** Against the solved car they last as long as the solved runner does.

### Is the solution right?

- **Against theory.** Isaacs showed how far the car must be able to reach, or the runner can dodge for ever. The solver knows nothing of that formula, and finds the same limit. This is the share of starts from which the runner is still free after 190 s of best play on both sides:

| Reach compared with the limit | 0.7 | 0.85 | 1 | 1.15 | 1.3 | 2 |
|---|---|---|---|---|---|---|
| Still free, runner at 0.5 of the car's speed | 100% | 99% | 0% | 0% | 0% | 0% |
| Still free, runner at 0.7 of the car's speed | 100% | 100% | 96% | 0% | 0% | 0% |

- **The barrier.** On one side of the orange line in the figure the runner is caught at once; on the other it slips past and the car has to come round again. The line is drawn from theory. The solver's capture time jumps right across it, for example from 1.4 s to 17.5 s.
- **Against itself.** Playing the solved strategies takes about as long as the solver says, 11.5 s against 12.0 s, and no other strategy in the table does better against them.

## How it works

Only the runner's position as seen from the car matters, so the game has two dimensions.

| Module | What it does |
|---|---|
| `game.py` | The rules, exact motion over a time step, many chases at once, and the barrier from theory. |
| `solver.py` | Dynamic programming for the Hamilton-Jacobi-Isaacs equation: the car picks the steering that is best against the runner's best answer. With one side fixed, the same code gives the best reply to it. |
| `strategies.py` | Hand-made cars and runners. |
| `learning.py` | PPO for both sides, playing each other and earlier versions of each other. |

### What I learned

- **Interpolation can invent a capture.** The capture time jumps at the barrier. My first version stored exp(-T), which looks neat, but a little "caught" leaked across the jump at every step, and even a runner who can dodge for ever seemed to be caught. Interpolating T itself fixed it.
- **A perfect map is not a perfect player.** Best play runs right along the barrier, where a rounding error tips the runner over the edge. Reading the map with a small safety margin brought its play to within a second of the prediction.
- **The learner found my bug.** A network that was still learning survived twice as long as should be possible against my "perfect" car. It had found a line on which turning left and right were nearly equal, and the car kept changing its mind.
- **Self-play scores hide weaknesses.** Two of the three learned cars stayed within a second of best play for about 300 rounds. Then, one after the other, all became easy to dodge, while the score against their training partners did not move (lower left in the figure). The reason: coming back sooner saves time against opponents who never found the hard dodge. The solved car drives out to 4.4 turning radii before it comes back, the learned ones turn at 3.2, which is too close.
- **Three fixes that did not last.** I let the cars practise with a shorter reach than they have, let the practice opponents play without random noise, and restricted the car to full steering or none, which is what the solution does. Only the last one is still in the code, and it did not prevent the drift either. A dedicated opponent trained only to beat the current car would be the next thing to try.

## Limits

- The solution is exact up to the grid: cells are 1/30 of a turning radius, and times are good to a few tenths of a second. Right at the barrier they are not.
- **The solved runner is not a perfect runner.** Against the solved car it lasts as long as it should, but a car that knows its every habit catches it in 8.3 s. Its best route follows an edge where the smallest error costs ten seconds, and a grid blurs that edge. The solved car has no such weakness that I could find.
- "Worst case" means the worst opponent I could compute, so the true one may be slightly worse.
- The grid ends 6 turning radii from the car. Runners beyond that are treated as being at the edge.
- Two dimensions, one car, one runner, an endless empty field, and both see everything.

## References

- Isaacs, "Differential Games", 1965.
- Merz, "The Homicidal Chauffeur: A Differential Game", PhD thesis, Stanford, 1971.
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
