"""Gate 1a unit tests: primal/dual newsvendor LP strong duality and helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.newsvendor import (
    NewsvendorInstance,
    PrimalNewsvendorWorkspace,
    check_budget_feasible,
    compute_delta,
    compute_scenario_costs,
    find_z_alt,
    solve_dual_newsvendor,
    solve_primal_newsvendor,
)


class TestNewsvendorDuality(unittest.TestCase):
    """Verify PrimalNewsvendor(w) and DualNewsvendor(w) equivalence across random instances."""

    def test_strong_duality_binding_and_slack_budgets(self) -> None:
        rng = np.random.default_rng(42)
        for trial in range(10):
            n, n_products = 20, 6
            h = rng.uniform(0.5, 3.0, size=n_products)
            b = h * rng.uniform(3.0, 12.0, size=n_products)
            a = rng.uniform(0.5, 2.5, size=n_products)
            Y = rng.uniform(0.0, 15.0, size=(n, n_products))

            # Alternate tight and loose budgets to exercise gamma > 0 and gamma == 0.
            K = float(np.sum(a) * 3.0) if trial % 2 == 0 else float(np.sum(a) * 30.0)
            inst = NewsvendorInstance(h=h, b=b, a=a, K=K)

            w = rng.dirichlet(np.ones(n))
            # Zero out a few weights on odd trials to check degenerate support.
            if trial % 2 == 1:
                w[:4] = 0.0
                w /= w.sum()

            primal = solve_primal_newsvendor(inst, Y, w)
            dual = solve_dual_newsvendor(inst, Y, w)

            self.assertIsNotNone(primal.z_opt)
            self.assertAlmostEqual(primal.obj, dual.obj, places=7)
            self.assertTrue(check_budget_feasible(inst, primal.z_opt))

            # Direct cost evaluation must match LP objective.
            direct_obj = float(np.dot(w, compute_scenario_costs(inst, Y, primal.z_opt)))
            self.assertAlmostEqual(primal.obj, direct_obj, places=7)

            if trial % 2 == 0:
                self.assertGreater(dual.gamma, 1e-6)
            else:
                self.assertAlmostEqual(dual.gamma, 0.0, places=7)

    def test_workspace_reuse_matches_fresh_solve(self) -> None:
        rng = np.random.default_rng(7)
        n, n_products = 25, 4
        inst = NewsvendorInstance(
            h=np.array([1.0, 2.0, 3.0, 4.0]),
            b=np.array([10.0, 20.0, 30.0, 40.0]),
            a=np.ones(n_products),
            K=12.0,
        )
        Y = rng.uniform(0.0, 10.0, size=(n, n_products))
        ws = PrimalNewsvendorWorkspace(inst, Y)

        for _ in range(5):
            w = rng.dirichlet(np.ones(n))
            res_ws = ws.solve(w, extract_duals=False)
            res_fresh = solve_primal_newsvendor(inst, Y, w)
            self.assertAlmostEqual(res_ws.obj, res_fresh.obj, places=8)
            np.testing.assert_allclose(res_ws.z_opt, res_fresh.z_opt, atol=1e-6)

    def test_delta_and_budget_guard(self) -> None:
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[5.0, 5.0], a=[1.0, 2.0], K=10.0)
        Y = np.array([[2.0, 4.0], [6.0, 1.0]])
        z_star = np.array([2.0, 3.0])
        z_alt = np.array([4.0, 3.0])
        self.assertTrue(check_budget_feasible(inst, z_alt))
        self.assertFalse(check_budget_feasible(inst, np.array([5.0, 3.0])))

        delta = compute_delta(inst, Y, z_alt, z_star)
        c_alt = compute_scenario_costs(inst, Y, z_alt)
        c_star = compute_scenario_costs(inst, Y, z_star)
        np.testing.assert_allclose(delta, c_alt - c_star, atol=1e-12)

    def test_find_z_alt_policies(self) -> None:
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[5.0, 5.0], a=[1.0, 1.0], K=10.0)
        Y = np.array([[2.0, 4.0], [6.0, 8.0], [10.0, 12.0], [4.0, 4.0]])
        weekdays = np.array([0, 1, 0, 0])
        w_alt = np.array([0.0, 0.2, 0.8, 0.0])

        za_ctx = find_z_alt(inst, Y, method="context_pair", w_alt=w_alt)
        self.assertTrue(check_budget_feasible(inst, za_ctx))

        za_wd = find_z_alt(inst, Y, method="same_weekday_3w", dates_train=weekdays, target_weekday=0, n_weeks=3)
        self.assertEqual(za_wd.shape, (2,))
        self.assertTrue(check_budget_feasible(inst, za_wd))

        with self.assertRaises(ValueError):
            find_z_alt(inst, Y, method="context_pair")
        with self.assertRaises(ValueError):
            find_z_alt(inst, Y, method="same_weekday_3w")
        with self.assertRaises(ValueError):
            find_z_alt(inst, Y, method="unknown_rule")


if __name__ == "__main__":
    unittest.main()
