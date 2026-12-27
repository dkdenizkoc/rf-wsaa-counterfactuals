"""Gate 1b unit tests: RF extraction, mixed-type MILP routing, and leaf parity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rf_constraints import (
    FeatureSchema,
    ForestEnsemble,
    RFMILPBuilder,
    compute_rf_weights,
    extract_forest,
)


class TestRFMILPRouting(unittest.TestCase):
    """Verify Parmentier & Vidal (2021) RF-MILP matches sklearn leaves and weights."""

    def test_numerical_routing_and_y_integrality(self) -> None:
        rng = np.random.default_rng(123)
        X = rng.normal(size=(40, 3))
        y = 3.0 * np.maximum(X[:, 0], 0.0) - 2.0 * X[:, 1] + 0.5 * X[:, 2]
        rf = RandomForestRegressor(n_estimators=12, max_depth=4, random_state=7).fit(X, y)

        schema = FeatureSchema.from_all_numerical(X, names=["f0", "f1", "f2"])
        forest = extract_forest(rf, X, schema)

        x_cur = np.array([-1.0, 0.8, 0.2], dtype=np.float64)
        w_cur = compute_rf_weights(forest, x_cur)[0]
        self.assertAlmostEqual(float(w_cur.sum()), 1.0, places=9)

        # Force target predicted value strictly above current prediction to force splits.
        pred_cur = float(np.dot(w_cur, y))
        target_pred = pred_cur + 1.5

        ensemble = ForestEnsemble.from_single_forest(forest, n_products=1)

        m = gp.Model("test_num_rf")
        m.Params.OutputFlag = 0
        builder = RFMILPBuilder(ensemble, m, eps_split=1e-5)
        builder.build_base_rf(x_cur)
        builder.add_distance_objective(x_cur)
        m.addConstr(
            gp.quicksum(builder.w[0, i] * float(y[i]) for i in range(forest.n_train)) >= target_pred,
            name="force_shift",
        )
        m.optimize()
        self.assertEqual(m.Status, GRB.OPTIMAL)

        # Verify continuous phi_{k,t,v} variables are pushed to exact {0, 1} by depth bounds.
        for var in builder.phi.values():
            val = float(var.X)
            self.assertLess(min(abs(val), abs(1.0 - val)), 1e-7)

        x_cf, w_cf, leaves = builder.extract_solution()
        self.assertEqual(w_cf.shape, (forest.n_train, 1))
        applied = rf.apply(x_cf[None, :])[0]
        for (_, t), v in leaves.items():
            self.assertEqual(int(applied[t]), v)

        w_direct = compute_rf_weights(forest, x_cf)[0]
        np.testing.assert_allclose(w_cf[:, 0], w_direct, atol=1e-8)

    def test_mixed_type_numerical_binary_categorical_and_lock(self) -> None:
        rng = np.random.default_rng(99)
        n = 60
        num0 = rng.uniform(0.0, 10.0, size=n)
        bin1 = rng.integers(0, 2, size=n).astype(np.float64)
        cat_idx = rng.integers(0, 3, size=n)
        onehot = np.eye(3, dtype=np.float64)[cat_idx]
        X = np.column_stack([num0, bin1, onehot])
        y = 1.5 * num0 + 4.0 * bin1 + np.array([0.0, 5.0, 10.0])[cat_idx]

        rf = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=3).fit(X, y)
        schema = FeatureSchema(
            n_model_features=5,
            numerical_cols=(0,),
            binary_cols=(1,),
            categorical_groups={"season": (2, 3, 4)},
            bounds={0: (-1.0, 11.0)},
            col_names={0: "promo", 1: "holiday", 2: "season__0", 3: "season__1", 4: "season__2"},
            sigma={"promo": 2.0, "holiday": 1.0},
            immutable_features=frozenset({"holiday", "season"}),
        )
        forest = extract_forest(rf, X, schema)
        ensemble = ForestEnsemble.from_single_forest(forest, n_products=1)

        x_cur = np.array([2.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        w_cur = compute_rf_weights(forest, x_cur)[0]
        pred_cur = float(np.dot(w_cur, y))

        # Test 1: Unlocked mixed-type solve.
        m1 = gp.Model("test_mixed_open")
        m1.Params.OutputFlag = 0
        b1 = RFMILPBuilder(ensemble, m1)
        b1.build_base_rf(x_cur)
        b1.add_distance_objective(x_cur)
        m1.addConstr(
            gp.quicksum(b1.w[0, i] * float(y[i]) for i in range(n)) >= pred_cur + 4.0,
            name="shift",
        )
        m1.optimize()
        self.assertEqual(m1.Status, GRB.OPTIMAL)

        x_cf1, w_cf1, leaves1 = b1.extract_solution()
        self.assertIn(round(x_cf1[1]), (0, 1))
        self.assertAlmostEqual(float(np.sum(x_cf1[2:5])), 1.0, places=9)
        applied1 = rf.apply(x_cf1[None, :])[0]
        for (_, t), v in leaves1.items():
            self.assertEqual(int(applied1[t]), v)
        np.testing.assert_allclose(w_cf1[:, 0], compute_rf_weights(forest, x_cf1)[0], atol=1e-8)

        # Verify hand-computed mixed l1 distance with sigma["promo"] = 2.0.
        expected_dist = abs(x_cf1[0] - x_cur[0]) / 2.0 + abs(x_cf1[1] - x_cur[1]) / 1.0 + 0.5 * float(
            np.sum(np.abs(x_cf1[2:5] - x_cur[2:5]))
        )
        self.assertAlmostEqual(float(m1.ObjVal), expected_dist, places=7)

        # Test 2: Hard-lock holiday + season, allowing only promo (num0) to move.
        m2 = gp.Model("test_mixed_lock")
        m2.Params.OutputFlag = 0
        b2 = RFMILPBuilder(ensemble, m2)
        b2.build_base_rf(x_cur)
        b2.add_distance_objective(x_cur)
        b2.fix_immutable_features(x_cur)
        m2.addConstr(
            gp.quicksum(b2.w[0, i] * float(y[i]) for i in range(n)) >= pred_cur + 2.0,
            name="shift_locked",
        )
        m2.optimize()
        self.assertEqual(m2.Status, GRB.OPTIMAL)
        x_cf2, w_cf2, leaves2 = b2.extract_solution()
        np.testing.assert_allclose(x_cf2[1:], x_cur[1:], atol=1e-9)
        applied2 = rf.apply(x_cf2[None, :])[0]
        for (_, t), v in leaves2.items():
            self.assertEqual(int(applied2[t]), v)
        np.testing.assert_allclose(w_cf2[:, 0], compute_rf_weights(forest, x_cf2)[0], atol=1e-8)

    def test_locked_immutable_feature_at_exact_split_threshold(self) -> None:
        X = np.array([[2.0, 0.0], [4.0, 1.0]], dtype=np.float64)
        y = np.array([1.0, 5.0], dtype=np.float64)
        rf = RandomForestRegressor(n_estimators=1, max_depth=1, bootstrap=False, random_state=0).fit(X, y)
        schema = FeatureSchema.from_all_numerical(
            X, names=["imm_feat", "act_feat"], immutable_features={"imm_feat"}
        )
        forest = extract_forest(rf, X, schema)
        ensemble = ForestEnsemble.from_single_forest(forest, n_products=1)

        m = gp.Model("test_lock_exact_thr")
        m.Params.OutputFlag = 0
        b = RFMILPBuilder(ensemble, m, eps_split=1e-5)
        x_cur = np.array([3.0, 0.0], dtype=np.float64)
        b.build_base_rf(x_cur)
        b.add_distance_objective(x_cur)
        b.fix_immutable_features(x_cur)
        m.optimize()
        self.assertEqual(m.Status, GRB.OPTIMAL)
        x_cf, _, leaves = b.extract_solution()
        self.assertAlmostEqual(x_cf[0], 3.0, places=9)
        self.assertEqual(leaves[(0, 0)], int(rf.apply(x_cf[None, :])[0, 0]))


if __name__ == "__main__":
    unittest.main()
