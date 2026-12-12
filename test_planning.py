"""Regression checks. Run with python -m unittest -v."""
import math
import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flight_environment import FlightEnvironment
from path_planner import TangentPlanner, NoPathError
from trajectory_generator import generate_trajectory
from metrics import length, closest, path_clearance, curve_stats
from grid_baseline import grid_path, shortcut
from main import run, START, GOAL


def scene(rows):
    env = FlightEnvironment(0)
    env.cylinders = np.array(rows, float).reshape(-1, 4)
    return env


class PlanningTests(unittest.TestCase):
    def assert_safe(self, env, path):
        self.assertGreater(path_clearance(path, env), .2)
        self.assertTrue(all(not env.is_outside(p) for p in path))
        tr = generate_trajectory(path, env)
        np.testing.assert_allclose(tr.evaluate(tr.knots), path, atol=1.e-12)
        self.assertTrue(np.all(np.diff(tr.knots) > 0))
        for k in (1, 2):
            d = tr.derivative_controls(k)
            np.testing.assert_allclose(d[1:, 0], d[:-1, -1], atol=1.e-8)
            np.testing.assert_allclose(d[[0, -1], [0, -1]], 0., atol=1.e-8)
        self.assertGreater(tr.clearance_bound(env), .2)
        self.assertGreaterEqual(closest(tr, env)[0]+1.e-8, tr.clearance_bound(env))
        return tr

    def test_empty_and_vertical(self):
        env = scene([])
        for end in (GOAL, (1, 2, 4), START):
            path = TangentPlanner(env, START, end).plan()
            np.testing.assert_array_equal(path, [START, end])
            self.assert_safe(env, path)

    def test_one_circle_matches_analytic_lower_bound(self):
        env = scene([[10, 10, 5, .3]])
        for d in (.61, 1., 6.):
            p = TangentPlanner(env, (10-d, 10, 1), (10+d, 10, 1))
            path = p.plan()
            exact = 2*math.sqrt(d*d-.25)+math.asin(.5/d)
            self.assertAlmostEqual(p.lower_bound(), exact, places=10)
            self.assertGreater(length(path), exact)
            self.assertLess(length(path)-exact, .025)
            self.assert_safe(env, path)

    def test_tangent_contact_counts_as_collision(self):
        env = scene([[10, 10, 5, .3]])
        self.assertTrue(env.is_collide((10, 10.5, 0)))
        path = TangentPlanner(env, (1, 10.5, 0), (19, 10.5, 5)).plan()
        self.assertGreater(len(path), 2)
        self.assert_safe(env, path)

    def test_overlapping_exclusion_zones_and_wall(self):
        env = scene([[2, .3, 5, .26], [2.65, .35, 5, .27]])
        self.assert_safe(env, TangentPlanner(env, (1, .2, 0), (5, .2, 3)).plan())

    def test_invalid_endpoints_and_height(self):
        env = scene([[1, 2, 5, .2]])
        for point in (START, (-1, 2, 1), (0, 2, 6)):
            with self.assertRaises(ValueError):
                TangentPlanner(env, point, GOAL)
        env.cylinders[0, 2] = 4.9
        with self.assertRaises(ValueError):
            TangentPlanner(env, (1, 4, 4), GOAL)

    def test_blocked_map(self):
        env = scene([[10, y, 5, .3] for y in np.linspace(.3, 19.7, 25)])
        with self.assertRaises(NoPathError):
            TangentPlanner(env, START, GOAL).plan()

    def test_narrow_start(self):
        env = scene([[1.5007, 2, 5, .3]])
        p = TangentPlanner(env, START, GOAL)
        path = p.plan()
        self.assertLess(p.used_pad, .0007)
        self.assert_safe(env, path)

    def test_reference_and_ablation(self):
        env = FlightEnvironment(100, seed=42)
        p = TangentPlanner(env, START, GOAL)
        path = p.plan()
        self.assertEqual(path.shape, (8, 3))
        np.testing.assert_array_equal(path[[0, -1]], [START, GOAL])
        self.assertAlmostEqual(length(path), 23.589225, places=5)
        self.assertLessEqual(length(path)/p.lower_bound(), 1.0005)
        tr = self.assert_safe(env, path)
        self.assertAlmostEqual(curve_stats(tr, env)["clearance"], .204946, places=5)
        unsafe = generate_trajectory(path, env, protect=False)
        self.assertLess(closest(unsafe, env)[0], .2)
        raw = grid_path(env, START, GOAL)
        shorter = shortcut(env, raw)
        self.assertGreater(path_clearance(shorter, env), .2)
        self.assertLessEqual(length(path), length(shorter))
        self.assertLessEqual(length(shorter), length(raw))

    def test_random_maps(self):
        for seed in (0, 2, 3, 8, 15, 17, 2025, 2026):
            env = FlightEnvironment(100, seed)
            p = TangentPlanner(env, START, GOAL)
            path = p.plan()
            self.assertGreaterEqual(length(path)+1e-8, p.lower_bound())
            self.assert_safe(env, path)

    def test_two_figures_single_show(self):
        plt.close("all")
        try:
            with patch.object(plt, "show") as display:
                run()
                display.assert_called_once()
            figs = [plt.figure(n) for n in plt.get_fignums()]
            self.assertEqual(len(figs), 2)
            self.assertEqual(figs[0].axes[0].name, "3d")
            self.assertEqual(len(figs[1].axes), 3)
            for ax in figs[1].axes:
                self.assertEqual(len(ax.collections[0].get_offsets()), 8)
        finally:
            plt.close("all")


if __name__ == "__main__":
    unittest.main()
