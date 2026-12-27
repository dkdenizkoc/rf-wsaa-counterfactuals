"""Gate 2 unit tests: Algorithm 1 vs extensive-form Dual Coupling oracle parity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.counterfactuals import CounterfactualSolver
from src.newsvendor import (
    NewsvendorInstance,
    compute_delta,
    compute_scenario_costs,
    solve_primal_newsvendor,
)
from src.rf_constraints import (
    FeatureSchema,
    ForestEnsemble,
    compute_ensemble_weights,
    compute_rf_weights,
    extract_forest,
)


class TestAlgorithm1VsDualCoupling(unittest.TestCase):
    """Cross-check Algorithm 1 lazy callbacks against the exact Dual Coupling MILP."""

    def test_small_instance_oracle_parity(self) -> None:
        rng = np.random.default_rng(2026)
        checked_feasible = 0

        for seed in range(10):
            n = 18 if seed % 2 == 0 else 22
            n_features, n_products = 2, 3
            X = rng.normal(size=(n, n_features))
            Y = np.column_stack(
                [
                    np.maximum(0.5, 4.0 + 2.5 * X[:, 0] + rng.normal(scale=0.6, size=n)),
                    np.maximum(0.5, 5.0 - 2.0 * X[:, 1] + rng.normal(scale=0.6, size=n)),
                    np.maximum(0.5, 3.0 + 1.5 * X[:, 0] + 1.5 * X[:, 1] + rng.normal(scale=0.6, size=n)),
                ]
            )
            inst = NewsvendorInstance(
                h=np.array([1.0, 2.0, 3.0]),
                b=np.array([8.0, 12.0, 18.0]),
                a=np.array([1.0, 1.0, 1.0]),
                K=10.5,
            )

            rf = RandomForestRegressor(n_estimators=10, max_depth=3, random_state=seed).fit(X, Y)
            schema = FeatureSchema.from_all_numerical(X)
            forest = extract_forest(rf, X, schema)

            x_cur = rng.normal(scale=0.8, size=n_features)
            x_alt = rng.normal(scale=0.8, size=n_features)
            w_cur = compute_rf_weights(forest, x_cur)[0]
            w_alt = compute_rf_weights(forest, x_alt)[0]

            z_star = solve_primal_newsvendor(inst, Y, w_cur).z_opt
            z_alt = solve_primal_newsvendor(inst, Y, w_alt).z_opt
            if abs(float(np.dot(w_cur, compute_delta(inst, Y, z_alt, z_star)))) < 1e-4:
                continue

            ensemble = ForestEnsemble.from_single_forest(forest, n_products)
            solver = CounterfactualSolver(ensemble, inst, Y, tau_tol=1e-5, eps_split=1e-5)
            res_rel = solver.solve_relative(x_cur, z_star, z_alt)
            res_alg1 = solver.solve_absolute(x_cur, z_star, z_alt)
            res_dual = solver.solve_absolute_dual_coupling(x_cur, z_star, z_alt)

            self.assertEqual(res_alg1.is_feasible, res_dual.is_feasible)
            if res_alg1.is_feasible:
                checked_feasible += 1
                self.assertAlmostEqual(res_alg1.distance, res_dual.distance, places=5)
                self.assertTrue(res_rel.is_feasible)
                self.assertLessEqual(res_rel.distance, res_alg1.distance + 1e-6)

                # Independently verify optimality of z_alt under RF weights at x^a.
                w_true = compute_rf_weights(forest, res_alg1.x_cf)[0]
                np.testing.assert_allclose(
                    res_alg1.w_cf, compute_ensemble_weights(ensemble, res_alg1.x_cf), atol=1e-7
                )
                np.testing.assert_allclose(res_alg1.w_cf[:, 0], w_true, atol=1e-7)
                sub_opt = solve_primal_newsvendor(inst, Y, w_true)
                cost_alt = float(np.dot(w_true, compute_scenario_costs(inst, Y, z_alt)))
                self.assertLessEqual(cost_alt - sub_opt.obj, 1e-4)

        self.assertGreaterEqual(checked_feasible, 5)

    def test_relative_strictly_suboptimal_triggers_alg1_cuts(self) -> None:
        # 4 observations forcing 3 distinct leaf regions on a 1-tree regressor.
        X = np.array([[0.0], [3.5], [8.0], [9.0]], dtype=np.float64)
        Y = np.array([[2.0], [12.0], [5.0], [7.0]], dtype=np.float64)
        inst = NewsvendorInstance(h=[1.0], b=[4.0], a=[1.0], K=15.0)

        rf = RandomForestRegressor(n_estimators=1, max_depth=3, bootstrap=False, random_state=0).fit(X, Y.ravel())
        schema = FeatureSchema.from_all_numerical(X, bounds={0: (-1.0, 12.0)})
        forest = extract_forest(rf, X, schema)

        x_cur = np.array([0.0], dtype=np.float64)
        z_star = np.array([2.0], dtype=np.float64)
        z_alt = np.array([7.0], dtype=np.float64)

        ensemble = ForestEnsemble.from_single_forest(forest, inst.n_products)
        solver = CounterfactualSolver(ensemble, inst, Y, tau_tol=1e-5, eps_split=1e-5)
        res_rel = solver.solve_relative(x_cur, z_star, z_alt)
        res_alg1 = solver.solve_absolute(x_cur, z_star, z_alt)
        res_dual = solver.solve_absolute_dual_coupling(x_cur, z_star, z_alt)

        self.assertTrue(res_rel.is_feasible)
        self.assertTrue(res_alg1.is_feasible)
        self.assertTrue(res_dual.is_feasible)

        # Leaf 2 (around x ~ 3.5) is closer than Leaf 3 (x > 5.75), so Relative stops there,
        # whereas Algorithm 1 must reject Leaf 2 via callback cuts and match Dual Coupling.
        self.assertLess(res_rel.distance, res_alg1.distance - 1.0)
        self.assertGreaterEqual(res_alg1.n_leaf_cuts, 1)
        self.assertGreaterEqual(res_alg1.n_valid_cuts, 1)
        self.assertAlmostEqual(res_alg1.distance, res_dual.distance, places=5)

    def test_infeasible_budget_target_raises(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
        Y = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
        inst = NewsvendorInstance(h=[1.0], b=[4.0], a=[2.0], K=5.0)
        rf = RandomForestRegressor(n_estimators=2, max_depth=2, random_state=0).fit(X, Y.ravel())
        forest = extract_forest(rf, X, FeatureSchema.from_all_numerical(X))
        ensemble = ForestEnsemble.from_single_forest(forest, inst.n_products)
        solver = CounterfactualSolver(ensemble, inst, Y)

        with self.assertRaises(ValueError):
            solver.solve_relative(np.array([0.0]), np.array([1.0]), np.array([3.0]))


if __name__ == "__main__":
    unittest.main()
