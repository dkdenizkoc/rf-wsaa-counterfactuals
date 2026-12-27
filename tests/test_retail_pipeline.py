"""Unit tests for evaluation metrics, resampling helpers, and actionability checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from gurobipy import GRB
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.counterfactuals import CounterfactualSolver
from src.metrics import (
    compute_oos_kernel_weights,
    sample_contiguous_blocks,
    verify_counterfactual_validity,
)
from src.newsvendor import NewsvendorInstance, solve_primal_newsvendor
from src.rf_constraints import FeatureSchema, ForestEnsemble, compute_rf_weights, extract_forest


class TestMetricsAndActionability(unittest.TestCase):
    """Verify block resampling, OOS kernel weights, validity check, and hard-lock infeasibility."""

    def test_block_sampler_and_oos_kernel_weights(self) -> None:
        rng = np.random.default_rng(7)
        idx = sample_contiguous_blocks(100, block_len=14, rng=rng)
        self.assertEqual(len(idx), 100)
        self.assertTrue(np.all((idx >= 0) & (idx < 100)))

        X_val = rng.normal(size=(25, 2))
        schema = FeatureSchema.from_all_numerical(X_val)
        w_oos = compute_oos_kernel_weights(schema, X_val, np.zeros(2), k_neighbors=10)
        self.assertAlmostEqual(float(w_oos.sum()), 1.0, places=9)
        self.assertEqual(int(np.sum(w_oos > 0)), 10)

    def test_relative_validity_and_hard_lock_infeasibility(self) -> None:
        rng = np.random.default_rng(31)
        n = 24
        X = np.column_stack(
            [
                rng.uniform(0.0, 2.0, size=n),
                np.repeat([0.0, 10.0], n // 2),
            ]
        )
        Y = np.column_stack(
            [
                2.0 + 0.3 * X[:, 0] + 1.2 * X[:, 1],
                4.0 + 0.2 * X[:, 0] + 0.1 * X[:, 1],
            ]
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[6.0, 6.0], a=[1.0, 1.0], K=14.0)
        rf = RandomForestRegressor(n_estimators=6, max_depth=3, random_state=4).fit(X, Y)
        schema = FeatureSchema.from_all_numerical(
            X,
            names=["promo", "season_ext"],
            immutable_features={"season_ext"},
            penalty_weights={"promo": 1.0, "season_ext": 10.0},
        )
        forest = extract_forest(rf, X, schema)

        x_cur = np.array([0.2, 0.0], dtype=np.float64)
        x_alt = np.array([1.8, 10.0], dtype=np.float64)
        z_star = solve_primal_newsvendor(inst, Y, compute_rf_weights(forest, x_cur)[0]).z_opt
        z_alt = solve_primal_newsvendor(inst, Y, compute_rf_weights(forest, x_alt)[0]).z_opt

        ensemble = ForestEnsemble.from_single_forest(forest, inst.n_products)
        solver = CounterfactualSolver(ensemble, inst, Y)
        res_open = solver.solve_relative(x_cur, z_star, z_alt, lock_immutable=False)
        self.assertTrue(res_open.is_feasible)
        val = verify_counterfactual_validity(ensemble, inst, Y, res_open.x_cf, z_star, z_alt)
        self.assertTrue(bool(val["is_rel_valid"]))

        res_lock = solver.solve_relative(x_cur, z_star, z_alt, lock_immutable=True)
        self.assertFalse(res_lock.is_feasible)
        self.assertEqual(res_lock.status, GRB.INFEASIBLE)


if __name__ == "__main__":
    unittest.main()
