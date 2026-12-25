import pathlib
import tempfile
import unittest

import numpy as np
import torch

from chase import learning, solver
from chase.game import Game, absolute_paths, play, scattered
from chase.strategies import EVADERS, PURSUERS, chase_directly, make_room_first, run_away, sidestep

GAME = Game()
SOLVED = solver.load(pathlib.Path(__file__).resolve().parent.parent / "weights/solution.npz")
COARSE = solver.solve(GAME, cells=181)


class Rules(unittest.TestCase):
    def test_one_step_against_the_world_frame(self):
        """Move car and runner on a fixed map and look from the car, instead of using relative motion."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            z, u, psi, dt = rng.normal(0, 2, 2), rng.uniform(-1, 1), rng.uniform(-np.pi, np.pi), 0.3
            n = 20000                                             # tiny steps for the car
            heading = u * dt * (np.arange(n) + 0.5) / n
            car = np.array([np.cos(heading).sum(), np.sin(heading).sum()]) * dt / n
            runner = z + GAME.runner_speed * dt * np.array([np.cos(psi), np.sin(psi)])
            c, s = np.cos(u * dt), np.sin(u * dt)
            expected = np.array([[c, s], [-s, c]]) @ (runner - car)
            np.testing.assert_allclose(GAME.step(z, u, psi, dt), expected, atol=1e-7)

    def test_chases_that_can_be_worked_out_by_hand(self):
        ahead = np.array([[4.0, 0.0]])
        self.assertAlmostEqual(play(GAME, ahead, chase_directly, run_away)[0], (4 - 0.4) / 0.5, delta=0.03)                # catching up at 0.5
        self.assertAlmostEqual(play(GAME, ahead, chase_directly, lambda s: np.full(len(s), np.pi))[0], (4 - 0.4) / 1.5, delta=0.03)
        self.assertEqual(play(GAME, [[0.1, 0.1]], chase_directly, run_away)[0], 0.0)
        self.assertEqual(play(GAME, [[-3.0, 0.0]], lambda s: np.zeros(len(s)), run_away, limit=5)[0], np.inf)               # driving off

    def test_isaacs_condition(self):
        for speed in (0.3, 0.5, 0.8):
            limit = Game(speed, 1.0).capture_needed()
            line = lambda capture: Game(speed, capture).barrier(np.linspace(0, 1.5, 3001))[:, 1].min()                      # noqa: E731
            self.assertAlmostEqual(line(limit), 0.0, places=6)                                                             # the two barriers just touch
            self.assertLess(line(0.9 * limit), 0)
            self.assertGreater(line(1.1 * limit), 0)
        self.assertRaises(ValueError, Game, 1.2, 0.4)
        self.assertRaises(ValueError, Game, 0.5, 0.0)

    def test_paths_for_drawing_match_the_game(self):
        start = [1.0, 2.0]
        cars, runners = absolute_paths(GAME, start, chase_directly, run_away)
        self.assertAlmostEqual((len(cars) - 1) * 0.02, play(GAME, [start], chase_directly, run_away)[0], places=6)
        self.assertLessEqual(np.linalg.norm(cars[-1, :2] - runners[-1]), GAME.capture + 1e-9)
        np.testing.assert_allclose(np.linalg.norm(np.diff(runners, axis=0), axis=1), 0.02 * GAME.runner_speed, atol=1e-9)
        self.assertLess(np.abs(np.diff(cars[:, 2])).max(), 0.02 + 1e-9)


    def test_hand_made_strategies(self):
        np.testing.assert_allclose(chase_directly(np.array([[1.0, 0.1], [1, -5], [3, 0]])), [3 * np.arctan(0.1), -1, 0])
        beside, behind, far_behind, ahead = [0.0, 1.0], [-1.5, 0.1], [-4.0, 1.0], [3.0, 1.0]
        np.testing.assert_allclose(make_room_first(np.array([beside, behind, far_behind, ahead])), [0, 0, 1, 3 * np.arctan(1 / 3)])
        close, close_right, far, at_the_back = [1.0, 0.2], [1.0, -0.2], [4.0, 0.0], [-1.0, 0.0]
        np.testing.assert_allclose(sidestep(np.array([close, close_right, far, at_the_back])), [np.pi / 2, -np.pi / 2, 0, np.pi])


class Solver(unittest.TestCase):
    def test_straight_chase(self):
        for x in (1.5, 3.0, 5.0):
            self.assertAlmostEqual(SOLVED.capture_time(np.array([[x, 0.0]]))[0], (x - GAME.capture) / 0.5, delta=0.08)

    def test_jumps_exactly_at_the_barrier(self):
        before = np.linspace(0.5, 2.75, 10)
        line = GAME.barrier(before)
        along = np.gradient(line, axis=0)
        across = np.column_stack([-along[:, 1], along[:, 0]]) / np.linalg.norm(along, axis=1)[:, None]
        inside, outside = SOLVED.capture_time(line - 0.1 * across), SOLVED.capture_time(line + 0.1 * across)
        self.assertTrue((inside < before + 4.0).all())
        self.assertTrue((outside > inside + 8).all())
        mirrored = SOLVED.capture_time((line + 0.1 * across) * [1, -1])
        np.testing.assert_allclose(mirrored, outside, atol=0.1)

    def test_too_short_a_reach_never_catches(self):
        z = scattered(GAME, 300, np.random.default_rng(0))
        game = Game(0.5, 0.6 * GAME.capture_needed())
        small = solver.solve(game, cells=181)
        self.assertGreater(np.isinf(small.capture_time(z)).mean(), 0.95)
        for car in (chase_directly, make_room_first, small.pursuer):                        # and the solved runner knows how to stay free
            self.assertGreater(np.isinf(play(game, z, car, small.evader, limit=30)).mean(), 0.9)
        self.assertTrue(np.isfinite(COARSE.capture_time(z)).all())

    def test_a_finer_grid_agrees(self):
        z = scattered(GAME, 500, np.random.default_rng(1))
        self.assertLess(np.median(np.abs(COARSE.capture_time(z) - SOLVED.capture_time(z))), 0.6)

    def test_playing_the_solution_takes_as_long_as_it_says(self):
        z = scattered(GAME, 150, np.random.default_rng(2))
        predicted, played = SOLVED.capture_time(z), play(GAME, z, SOLVED.pursuer, SOLVED.evader)
        self.assertLess(np.median(np.abs(played - predicted)), 0.7)
        self.assertLess(abs(played.mean() - predicted.mean()), 0.9)

    def test_neither_side_gains_by_playing_something_else(self):
        z = scattered(GAME, 150, np.random.default_rng(3))
        value = SOLVED.capture_time(z).mean()
        towards = lambda s: np.arctan2(-s[:, 1], -s[:, 0])                                                                  # noqa: E731
        for runner in (*EVADERS.values(), towards, lambda s: np.zeros(len(s))):
            self.assertLess(play(GAME, z, SOLVED.pursuer, runner).mean(), value + 0.2)
        for car in PURSUERS.values():
            self.assertGreater(np.minimum(play(GAME, z, car, SOLVED.evader), 40).mean(), value - 0.2)

    def test_best_reply_to_a_known_strategy(self):
        """A runner who always runs away from the car's position: the best reply beats the general-purpose car."""
        z = scattered(GAME, 150, np.random.default_rng(4))
        reply = solver.solve(GAME, cells=181, evader=run_away)
        against_reply = play(GAME, z, reply.pursuer, run_away).mean()
        self.assertLess(against_reply, play(GAME, z, SOLVED.pursuer, run_away).mean() - 1)
        self.assertAlmostEqual(against_reply, reply.capture_time(z).mean(), delta=0.5)

    def test_chasing_directly_can_be_dodged_for_ever(self):
        z = scattered(GAME, 150, np.random.default_rng(5))
        for car in (chase_directly, make_room_first):
            reply = solver.solve(GAME, cells=181, pursuer=car)
            for margin in (0.0, 0.13):                            # where nobody is caught, it must also know how to stay there
                self.assertGreater(np.isinf(play(GAME, z, car, lambda s: reply.evader(s, margin))).mean(), 0.4)

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            solver.save(COARSE, pathlib.Path(folder) / "s.npz")
            back = solver.load(pathlib.Path(folder) / "s.npz")
        np.testing.assert_allclose(back.time, COARSE.time, rtol=1e-6)
        self.assertEqual((back.game, back.half_width), (COARSE.game, COARSE.half_width))


class Learning(unittest.TestCase):
    def test_torch_and_numpy_rules_agree(self):
        rng = np.random.default_rng(0)
        z, u, psi = rng.normal(0, 2, (100, 2)), rng.uniform(-1, 1, 100), rng.uniform(-np.pi, np.pi, 100)
        got = learning.step(GAME, torch.tensor(z), torch.tensor(u), torch.tensor(psi), 0.1).numpy()
        np.testing.assert_allclose(got, GAME.step(z, u, psi, 0.1), atol=1e-9)

    def test_left_and_right_are_mirror_images(self):
        torch.manual_seed(0)
        z = np.random.default_rng(0).normal(0, 2, (50, 2))
        for role in ("pursuer", "evader"):
            policy = learning.Policy(role)
            with torch.no_grad():
                policy.actor[-1].weight *= 100                    # undo the timid start so that there is something to mirror
                policy.actor[-1].bias *= 0
            act = policy.strategy()
            np.testing.assert_allclose(act(z * [1, -1]), -act(z), atol=1e-5)
            self.assertGreater(np.abs(act(z)).max(), 0.05)
        self.assertRaises(ValueError, learning.Policy, "referee")

    def test_returns_add_up_to_the_time_left(self):
        """Without discounting, what is learned from must be the time until capture, or until the estimate takes over."""
        options = learning.TrainOptions(games=200, steps=40, limit=1.5, start_radius=1.2, discount=1.0, trace=1.0)
        trainer = learning.Trainer(GAME, options, seed=0)
        with torch.no_grad():
            for policy in trainer.policies.values():
                policy.critic[-1].weight.zero_()
                policy.critic[-1].bias.fill_(7.0)                 # the estimate says 7 everywhere, so it is easy to spot
        for role, sign in (("pursuer", -1.0), ("evader", 1.0)):
            data, seconds = trainer.collect(role)
            target, done = (data[k].view(options.steps, options.games) for k in ("target", "done"))
            end = target[done]
            caught, out_of_time = torch.isclose(end, torch.tensor(sign * options.dt)), torch.isclose(end, torch.tensor(7 + sign * options.dt))
            self.assertTrue((caught | out_of_time).all())
            self.assertTrue(caught.sum() > 50 and out_of_time.sum() > 50)
            np.testing.assert_allclose(target[:-1][~done[:-1]], target[1:][~done[:-1]] + sign * options.dt, atol=1e-4)
            self.assertTrue(0 < seconds < options.limit)

    def test_a_car_learns_to_turn_round(self):
        """A few rounds against an untrained runner are enough to learn what chasing means. Scored on one who runs straight away."""
        options = learning.TrainOptions(iterations=1, games=256, steps=64, limit=15.0, past_share=0.0, rate=1e-3)
        trainer = learning.Trainer(GAME, options, seed=0)
        z = scattered(GAME, 200, np.random.default_rng(0))
        before = np.minimum(play(GAME, z, trainer.policies["pursuer"].strategy(), run_away), 40).mean()
        for _ in range(40):
            data, _ = trainer.collect("pursuer")
            trainer.improve("pursuer", data)
        after = np.minimum(play(GAME, z, trainer.policies["pursuer"].strategy(), run_away), 40).mean()
        self.assertLess(after, 0.75 * before)

    def test_files(self):
        policies = {role: learning.Policy(role) for role in ("pursuer", "evader")}
        with tempfile.TemporaryDirectory() as folder:
            learning.save(policies, pathlib.Path(folder) / "p.pt")
            back = learning.load(pathlib.Path(folder) / "p.pt")
        z = np.random.default_rng(0).normal(size=(20, 2))
        for role, policy in policies.items():
            np.testing.assert_array_equal(policy.strategy()(z), back[role].strategy()(z))


if __name__ == "__main__":
    unittest.main()
