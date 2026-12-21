"""Unit tests for RQ1 predictor-level (M6) and RQ3 bounded-regret (M7-M8) solvers."""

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
from src.newsvendor import NewsvendorInstance, compute_delta, solve_primal_newsvendor
from src.rf_constraints import FeatureSchema, compute_rf_weights, extract_forest


class TestRQExtensions(unittest.TestCase):
    """Verify M6 predictor-level CF and M7 rho_min bounded-regret solver."""

    def test_predictor_level_satisfies_target_forecast(self) -> None:
        rng = np.random.default_rng(11)
        n = 30
        X = rng.uniform(0.0, 10.0, size=(n, 2))
        Y = np.column_stack(
            [
                np.maximum(1.0, 2.0 + 1.5 * X[:, 0] + rng.normal(scale=0.3, size=n)),
                np.maximum(1.0, 12.0 - 0.8 * X[:, 1] + rng.normal(scale=0.3, size=n)),
            ]
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[5.0, 5.0], a=[1.0, 1.0], K=15.0)
        rf = RandomForestRegressor(n_estimators=8, max_depth=3, random_state=5).fit(X, Y)
        schema = FeatureSchema.from_all_numerical(X, names=["promo_0", "promo_1"])
        forest = extract_forest(rf, X, schema)

        x_cur = np.array([1.5, 2.0], dtype=np.float64)
        w_cur = compute_rf_weights(forest, x_cur)[0]
        y_hat_cur = w_cur @ Y
        y_target = y_hat_cur + np.array([4.0, 0.0])

        z_star = solve_primal_newsvendor(inst, Y, w_cur).z_opt
        x_alt = np.array([8.5, 2.0], dtype=np.float64)
        z_alt = solve_primal_newsvendor(inst, Y, compute_rf_weights(forest, x_alt)[0]).z_opt

        solver = CounterfactualSolver(forest, inst, Y)
        res = solver.solve_predictor_level(
            x_cur, y_target, j_inc=[0], z_star=z_star, z_alt=z_alt
        )
        self.assertTrue(res.is_feasible)
        w_true = compute_rf_weights(forest, res.x_cf)[0]
        np.testing.assert_allclose(res.w_cf, w_true, atol=1e-7)
        self.assertGreaterEqual(float((w_true @ Y)[0]), float(y_target[0]) - 1e-6)

    def test_min_regret_rho_exact_threshold(self) -> None:
        # Feature 0 is actionable (weak effect); Feature 1 is immutable (dominant driver).
        rng = np.random.default_rng(19)
        n = 24
        X = np.column_stack(
            [
                rng.uniform(0.0, 2.0, size=n),
                np.repeat([0.0, 10.0], n // 2),
            ]
        )
        Y = np.column_stack(
            [
                2.0 + 0.4 * X[:, 0] + 1.2 * X[:, 1],
                3.0 + 0.2 * X[:, 0] + 0.1 * X[:, 1],
            ]
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[6.0, 6.0], a=[1.0, 1.0], K=14.0)
        rf = RandomForestRegressor(n_estimators=6, max_depth=3, random_state=2).fit(X, Y)
        schema = FeatureSchema.from_all_numerical(
            X, names=["promo", "season_ext"], immutable_features={"season_ext"}
        )
        forest = extract_forest(rf, X, schema)

        x_cur = np.array([0.2, 0.0], dtype=np.float64)
        x_alt = np.array([1.8, 10.0], dtype=np.float64)
        w_cur = compute_rf_weights(forest, x_cur)[0]
        w_alt = compute_rf_weights(forest, x_alt)[0]
        z_star = solve_primal_newsvendor(inst, Y, w_cur).z_opt
        z_alt = solve_primal_newsvendor(inst, Y, w_alt).z_opt

        delta_0 = float(np.dot(w_cur, compute_delta(inst, Y, z_alt, z_star)))
        self.assertGreater(delta_0, 0.1)

        solver = CounterfactualSolver(forest, inst, Y)
        res_locked = solver.solve_relative(x_cur, z_star, z_alt, lock_immutable=True)
        self.assertFalse(res_locked.is_feasible)

        rho_min, res_rho = solver.solve_min_regret_rho(x_cur, z_star, z_alt)
        self.assertTrue(res_rho.is_feasible)
        self.assertGreater(rho_min, 0.0)
        self.assertLess(rho_min, 1.0)
        self.assertAlmostEqual(float(res_rho.x_cf[1]), float(x_cur[1]), places=8)

        res_below = solver.solve_relative(
            x_cur, z_star, z_alt, lock_immutable=True, regret_rhs=(rho_min - 1e-3) * delta_0
        )
        self.assertFalse(res_below.is_feasible)

        res_above = solver.solve_relative(
            x_cur, z_star, z_alt, lock_immutable=True, regret_rhs=(rho_min + 1e-3) * delta_0
        )
        self.assertTrue(res_above.is_feasible)
        self.assertAlmostEqual(float(res_above.x_cf[1]), float(x_cur[1]), places=8)


if __name__ == "__main__":
    unittest.main()
