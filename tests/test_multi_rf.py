"""Unit tests for multi-cluster RF-wSAA (K >= 1), 2D weights, DerivedFeatures, and M12a/M12b."""

from __future__ import annotations

import itertools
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

from src.counterfactuals import CounterfactualSolver
from src.metrics import scaled_l1_distance, verify_counterfactual_validity
from src.newsvendor import (
    NewsvendorInstance,
    PrimalNewsvendorWorkspace,
    compute_delta,
    compute_product_costs,
    compute_product_delta,
    compute_scenario_costs,
    solve_dual_newsvendor,
    solve_primal_newsvendor,
    validate_demands_and_weights,
)
from src.rf_constraints import (
    ClusterForest,
    DerivedFeature,
    FeatureSchema,
    ForestEnsemble,
    RFMILPBuilder,
    aggregate_leaf_weights,
    build_cluster_X,
    compute_ensemble_weights,
    extract_forest,
)


def _solve_hand_built_2d_lp(
    inst: NewsvendorInstance, Y: np.ndarray, W: np.ndarray
) -> tuple[float, np.ndarray]:
    """Independent Gurobi primal LP for heterogeneous 2D sample weights W."""
    n_obs, n_products = Y.shape
    m = gp.Model("hand_2d_nv")
    m.Params.OutputFlag = 0
    z = [m.addVar(lb=0.0, name=f"z_{j}") for j in range(n_products)]
    u = [
        [m.addVar(lb=0.0, name=f"u_{i}_{j}") for j in range(n_products)]
        for i in range(n_obs)
    ]
    for i in range(n_obs):
        for j in range(n_products):
            m.addConstr(u[i][j] >= float(inst.h[j]) * (z[j] - float(Y[i, j])))
            m.addConstr(u[i][j] >= float(inst.b[j]) * (float(Y[i, j]) - z[j]))
    m.addConstr(gp.quicksum(float(inst.a[j]) * z[j] for j in range(n_products)) <= inst.K)
    m.setObjective(
        gp.quicksum(
            float(W[i, j]) * u[i][j] for i in range(n_obs) for j in range(n_products)
        ),
        GRB.MINIMIZE,
    )
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Hand-built LP failed with status {m.Status}.")
    return float(m.ObjVal), np.array([float(v.X) for v in z], dtype=np.float64)


def _leaf_box_bounds(
    ts, leaf_node: int, n_features: int
) -> tuple[np.ndarray, np.ndarray]:
    """Trace root-to-leaf path in TreeStructure to extract (lb, ub) per feature."""
    parent = {}
    side = {}
    for v in ts.internal_nodes:
        l_v = int(ts.children_left[v])
        r_v = int(ts.children_right[v])
        parent[l_v] = v
        side[l_v] = "left"
        parent[r_v] = v
        side[r_v] = "right"

    lb = np.full(n_features, -np.inf, dtype=np.float64)
    ub = np.full(n_features, np.inf, dtype=np.float64)
    cur = int(leaf_node)
    while cur != 0:
        p_node = parent[cur]
        f_col = int(ts.features[p_node])
        thr = float(ts.thresholds[p_node])
        if side[cur] == "left":
            ub[f_col] = min(ub[f_col], thr)
        else:
            lb[f_col] = max(lb[f_col], thr)
        cur = p_node
    return lb, ub


class TestMultiRF(unittest.TestCase):
    """Verify 2D newsvendor weights, DerivedFeature, multi-forest MILP, and M12a/M12b."""

    def test_newsvendor_2d_weights_and_validation(self) -> None:
        rng = np.random.default_rng(101)
        n_obs, n_products = 16, 3
        inst = NewsvendorInstance(
            h=np.array([1.0, 1.5, 2.0]),
            b=np.array([6.0, 9.0, 10.0]),
            a=np.array([1.0, 1.2, 0.8]),
            K=12.0,
        )
        Y = rng.uniform(1.0, 10.0, size=(n_obs, n_products))

        w_1d = rng.dirichlet(np.ones(n_obs))
        W_rep = np.repeat(w_1d[:, None], n_products, axis=1)

        Y_out1, W_out1 = validate_demands_and_weights(inst, Y, w_1d)
        Y_out2, W_out2 = validate_demands_and_weights(inst, Y, W_rep)
        np.testing.assert_allclose(Y_out1, Y)
        np.testing.assert_allclose(Y_out2, Y)
        self.assertEqual(W_out1.shape, (n_obs, n_products))
        np.testing.assert_allclose(W_out1, W_rep, atol=1e-12)
        np.testing.assert_allclose(W_out2, W_rep, atol=1e-12)

        # Product-level cost & delta helpers match scenario totals.
        z_a = np.array([3.0, 4.0, 2.0])
        z_b = np.array([5.0, 2.0, 4.0])
        pc_a = compute_product_costs(inst, Y, z_a)
        pdelta = compute_product_delta(inst, Y, z_b, z_a)
        self.assertEqual(pc_a.shape, (n_obs, n_products))
        self.assertEqual(pdelta.shape, (n_obs, n_products))
        np.testing.assert_allclose(pc_a.sum(axis=1), compute_scenario_costs(inst, Y, z_a), atol=1e-12)
        np.testing.assert_allclose(pdelta.sum(axis=1), compute_delta(inst, Y, z_b, z_a), atol=1e-12)

        # Broadcast parity: 1D w vs repeated 2D W in workspace and fresh solve.
        ws = PrimalNewsvendorWorkspace(inst, Y)
        res_1d = ws.solve(w_1d, extract_duals=True)
        res_2d_rep = ws.solve(W_rep, extract_duals=True)
        res_fresh_rep = solve_primal_newsvendor(inst, Y, W_rep)
        res_dual_rep = solve_dual_newsvendor(inst, Y, W_rep)

        self.assertAlmostEqual(res_1d.obj, res_2d_rep.obj, places=8)
        self.assertAlmostEqual(res_1d.obj, res_fresh_rep.obj, places=8)
        self.assertAlmostEqual(res_1d.obj, res_dual_rep.obj, places=8)
        np.testing.assert_allclose(res_1d.z_opt, res_2d_rep.z_opt, atol=1e-7)
        np.testing.assert_allclose(res_1d.z_opt, res_fresh_rep.z_opt, atol=1e-7)
        np.testing.assert_allclose(res_1d.alpha, res_2d_rep.alpha, atol=1e-7)
        np.testing.assert_allclose(res_1d.beta, res_2d_rep.beta, atol=1e-7)
        self.assertAlmostEqual(res_1d.gamma, res_2d_rep.gamma, places=7)

        # Heterogeneous 2D weights vs independent hand-built Gurobi LP.
        W_hetero = np.column_stack([rng.dirichlet(np.ones(n_obs)) for _ in range(n_products)])
        res_het_ws = ws.solve(W_hetero, extract_duals=True)
        res_het_fresh = solve_primal_newsvendor(inst, Y, W_hetero)
        hand_obj, hand_z = _solve_hand_built_2d_lp(inst, Y, W_hetero)

        self.assertAlmostEqual(res_het_ws.obj, hand_obj, places=8)
        self.assertAlmostEqual(res_het_fresh.obj, hand_obj, places=8)
        np.testing.assert_allclose(res_het_ws.z_opt, hand_z, atol=1e-7)
        direct_het_obj = float(np.sum(W_hetero * compute_product_costs(inst, Y, res_het_ws.z_opt)))
        self.assertAlmostEqual(res_het_ws.obj, direct_het_obj, places=8)

        # Validation failures and dual rejection on heterogeneous 2D weights.
        W_bad_sum = W_hetero.copy()
        W_bad_sum[:, 1] *= 0.9
        with self.assertRaises(ValueError):
            validate_demands_and_weights(inst, Y, W_bad_sum)

        W_neg = W_hetero.copy()
        W_neg[0, 0] = -0.05
        W_neg[1, 0] += 0.05 + (W_hetero[0, 0])
        with self.assertRaises(ValueError):
            validate_demands_and_weights(inst, Y, W_neg)

        with self.assertRaises(ValueError):
            solve_dual_newsvendor(inst, Y, W_hetero)

    def test_derived_feature_minmax_and_distance_exclusion(self) -> None:
        rng = np.random.default_rng(202)
        n = 28
        # promo_0, promo_1, promo_2 in [0.1, 0.9] -> raw mean > 0 so min_raw > 0 (nonzero offset).
        X_base = np.column_stack(
            [
                rng.uniform(0.1, 0.9, size=n),
                rng.uniform(0.2, 0.8, size=n),
                rng.uniform(0.2, 0.8, size=n),
                rng.uniform(0.0, 4.0, size=n),
            ]
        )
        raw_other_0 = 0.5 * (X_base[:, 1] + X_base[:, 2])
        min_0 = float(np.min(raw_other_0))
        max_0 = float(np.max(raw_other_0))
        self.assertGreater(min_0, 0.05)
        span_0 = max_0 - min_0

        raw_other_1 = 0.5 * (X_base[:, 0] + X_base[:, 2])
        min_1 = float(np.min(raw_other_1))
        max_1 = float(np.max(raw_other_1))
        self.assertGreater(min_1, 0.05)
        span_1 = max_1 - min_1

        derived_0 = DerivedFeature(
            name="onpromotionOther_0",
            coeffs={1: 0.5 / span_0, 2: 0.5 / span_0},
            offset=-min_0 / span_0,
        )
        derived_1 = DerivedFeature(
            name="onpromotionOther_1",
            coeffs={0: 0.5 / span_1, 2: 0.5 / span_1},
            offset=-min_1 / span_1,
        )

        specs_0 = (0, derived_0, 3)
        specs_1 = (1, derived_1, 3)
        X_k0 = build_cluster_X(specs_0, X_base)
        X_k1 = build_cluster_X(specs_1, X_base)
        self.assertEqual(X_k0.shape, (n, 3))
        self.assertEqual(X_k1.shape, (n, 3))
        np.testing.assert_allclose(X_k0[:, 1], (raw_other_0 - min_0) / span_0, atol=1e-12)
        np.testing.assert_allclose(X_k1[:, 1], (raw_other_1 - min_1) / span_1, atol=1e-12)

        y0 = 4.0 + 3.0 * X_k0[:, 0] + 6.0 * X_k0[:, 1] + 0.5 * X_k0[:, 2]
        y1 = 3.0 + 2.5 * X_k1[:, 0] + 5.0 * X_k1[:, 1] + 0.4 * X_k1[:, 2]

        base_schema = FeatureSchema.from_all_numerical(
            X_base,
            names=["promo_0", "promo_1", "promo_2", "context"],
            bounds={0: (0.0, 1.0), 1: (0.0, 1.0), 2: (0.0, 1.0), 3: (-0.5, 4.5)},
            sigma={"promo_0": 1.0, "promo_1": 1.0, "promo_2": 1.0, "context": 2.0},
        )
        schema_0 = FeatureSchema.from_all_numerical(
            X_k0, names=["promo_0", "onpromotionOther_0", "context"], bounds={0: (0.0, 1.0), 1: (-0.5, 1.5), 2: (-0.5, 4.5)}
        )
        schema_1 = FeatureSchema.from_all_numerical(
            X_k1, names=["promo_1", "onpromotionOther_1", "context"], bounds={0: (0.0, 1.0), 1: (-0.5, 1.5), 2: (-0.5, 4.5)}
        )

        rf0 = RandomForestRegressor(n_estimators=4, max_depth=3, random_state=1).fit(X_k0, y0)
        rf1 = RandomForestRegressor(n_estimators=4, max_depth=3, random_state=2).fit(X_k1, y1)
        f0 = extract_forest(rf0, X_k0, schema_0)
        f1 = extract_forest(rf1, X_k1, schema_1)
        self.assertGreater(len(f0.num_thresholds[1]), 0)

        ensemble = ForestEnsemble(
            base_schema=base_schema,
            clusters=(
                ClusterForest("c0", (0,), f0, specs_0),
                ClusterForest("c1", (1,), f1, specs_1),
            ),
        )

        x_cur = np.array([0.2, 0.25, 0.25, 1.0], dtype=np.float64)
        W_cur = compute_ensemble_weights(ensemble, x_cur)
        pred_0_cur = float(np.dot(W_cur[:, 0], y0))
        pred_1_cur = float(np.dot(W_cur[:, 1], y1))

        m = gp.Model("test_derived")
        m.Params.OutputFlag = 0
        builder = RFMILPBuilder(ensemble, m, eps_split=1e-5)
        builder.build_base_rf(x_cur)
        builder.add_distance_objective(x_cur)
        m.addConstr(
            gp.quicksum(builder.w[0, i] * float(y0[i]) for i in range(n)) >= pred_0_cur + 2.0,
            name="shift_0",
        )
        m.addConstr(
            gp.quicksum(builder.w[1, i] * float(y1[i]) for i in range(n)) >= pred_1_cur + 1.5,
            name="shift_1",
        )
        m.optimize()
        self.assertEqual(m.Status, GRB.OPTIMAL)

        x_cf, W_cf, _ = builder.extract_solution()
        X_cf_k0 = build_cluster_X(specs_0, x_cf)
        X_cf_k1 = build_cluster_X(specs_1, x_cf)
        self.assertAlmostEqual(float(X_cf_k0[0, 1]), float(builder.x_derived[(0, 1)].X), places=6)
        self.assertAlmostEqual(float(X_cf_k1[0, 1]), float(builder.x_derived[(1, 1)].X), places=6)

        # Derived features must be excluded from the l1 distance objective.
        expected_l1 = scaled_l1_distance(base_schema, x_cur, x_cf)
        self.assertAlmostEqual(float(m.ObjVal), expected_l1, places=7)
        np.testing.assert_allclose(W_cf, compute_ensemble_weights(ensemble, x_cf), atol=1e-7)

    def test_shared_xc_threshold_union_across_two_forests(self) -> None:
        # Both forests split base feature 0 at strictly different thresholds.
        X0 = np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 1.0], [9.0, 1.0]], dtype=np.float64)
        y0 = np.array([1.0, 4.0, 8.0, 12.0], dtype=np.float64)
        X1 = np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 1.0], [9.0, 1.0]], dtype=np.float64)
        y1 = np.array([2.0, 3.0, 9.0, 11.0], dtype=np.float64)

        rf0 = RandomForestRegressor(n_estimators=2, max_depth=2, bootstrap=False, random_state=0).fit(X0, y0)
        rf1 = RandomForestRegressor(n_estimators=2, max_depth=2, bootstrap=False, random_state=1).fit(X1, y1)

        base_schema = FeatureSchema.from_all_numerical(
            X0, names=["shared_x", "aux_x"], bounds={0: (-1.0, 11.0), 1: (-0.5, 1.5)}
        )
        f0 = extract_forest(rf0, X0, base_schema)
        f1 = extract_forest(rf1, X1, base_schema)
        thrs_0 = set(float(v) for v in f0.num_thresholds[0])
        thrs_1 = set(float(v) for v in f1.num_thresholds[0])
        self.assertGreater(len(thrs_0), 0)
        self.assertGreater(len(thrs_1), 0)
        self.assertNotEqual(thrs_0, thrs_1)

        ensemble = ForestEnsemble(
            base_schema=base_schema,
            clusters=(
                ClusterForest("c0", (0,), f0, (0, 1)),
                ClusterForest("c1", (1,), f1, (0, 1)),
            ),
        )

        x_cur = np.array([0.5, 0.0], dtype=np.float64)
        m = gp.Model("shared_thr_union")
        m.Params.OutputFlag = 0
        builder = RFMILPBuilder(ensemble, m, eps_split=1e-5)
        builder.build_base_rf(x_cur)
        builder.add_distance_objective(x_cur)

        expected_union = np.unique(np.concatenate([f0.num_thresholds[0], f1.num_thresholds[0]]))
        np.testing.assert_allclose(builder.s_grid[0][1:-1], expected_union, atol=1e-12)

        m.addConstr(
            gp.quicksum(builder.w[0, i] * float(y0[i]) for i in range(4)) >= 7.0,
            name="p0_up",
        )
        m.addConstr(
            gp.quicksum(builder.w[1, i] * float(y1[i]) for i in range(4)) >= 8.0,
            name="p1_up",
        )
        m.optimize()
        self.assertEqual(m.Status, GRB.OPTIMAL)

        x_cf, W_cf, _ = builder.extract_solution()
        np.testing.assert_allclose(W_cf, compute_ensemble_weights(ensemble, x_cf), atol=1e-7)

        # Also check 2D batch compute_ensemble_weights shape and values.
        W_batch = compute_ensemble_weights(ensemble, np.vstack([x_cur, x_cf]))
        self.assertEqual(W_batch.shape, (2, 4, 2))
        np.testing.assert_allclose(W_batch[1], W_cf, atol=1e-7)

    def test_k2_total_trees_minus_1_leaf_cut_exactness(self) -> None:
        # 8 observations, 2 clusters x 2 trees (total_trees = 4).
        # Leaf at x ~ 3.5 satisfies Relative criterion vs z_star, but fails Absolute optimality,
        # forcing Algorithm 1 (with total_trees - 1 leaf cut) to move farther to x > 6.
        X = np.array(
            [
                [0.0, 0.0],
                [0.5, 0.2],
                [3.5, 0.0],
                [3.8, 0.1],
                [7.0, 0.0],
                [7.5, 0.2],
                [8.5, 0.1],
                [9.0, 0.0],
            ],
            dtype=np.float64,
        )
        Y = np.array(
            [
                [2.0, 2.0],
                [2.0, 2.0],
                [12.0, 2.0],
                [12.0, 2.0],
                [6.0, 6.0],
                [6.0, 6.0],
                [6.0, 6.0],
                [6.0, 6.0],
            ],
            dtype=np.float64,
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[4.0, 4.0], a=[1.0, 1.0], K=15.0)

        rf0 = RandomForestRegressor(n_estimators=2, max_depth=2, bootstrap=False, random_state=0).fit(X, Y[:, 0])
        rf1 = RandomForestRegressor(n_estimators=2, max_depth=2, bootstrap=False, random_state=1).fit(X, Y[:, 1])
        schema = FeatureSchema.from_all_numerical(X, bounds={0: (-1.0, 11.0), 1: (-0.5, 1.5)})
        f0 = extract_forest(rf0, X, schema)
        f1 = extract_forest(rf1, X, schema)
        ensemble = ForestEnsemble(
            base_schema=schema,
            clusters=(
                ClusterForest("c0", (0,), f0, (0, 1)),
                ClusterForest("c1", (1,), f1, (0, 1)),
            ),
        )
        self.assertEqual(ensemble.n_total_trees, 4)

        x_cur = np.array([0.2, 0.1], dtype=np.float64)
        z_star = np.array([2.0, 2.0], dtype=np.float64)
        z_alt = np.array([6.0, 6.0], dtype=np.float64)

        solver = CounterfactualSolver(ensemble, inst, Y, tau_tol=1e-5, eps_split=1e-5)
        res_rel = solver.solve_relative(x_cur, z_star, z_alt)
        res_abs = solver.solve_absolute(x_cur, z_star, z_alt, add_leaf_cut=True)

        self.assertTrue(res_rel.is_feasible)
        self.assertTrue(res_abs.is_feasible)
        self.assertGreaterEqual(res_abs.n_leaf_cuts, 1)
        self.assertLess(res_rel.distance, res_abs.distance - 0.5)

        val = verify_counterfactual_validity(ensemble, inst, Y, res_abs.x_cf, z_star, z_alt)
        self.assertLessEqual(float(val["abs_opt_gap"]), 1e-4)

        # Brute-force enumerate all non-empty leaf tuples across the 4 trees.
        c_alt_2d = compute_product_costs(inst, Y, z_alt)
        ws = PrimalNewsvendorWorkspace(inst, Y)
        leaf_choices = [
            [(v, _leaf_box_bounds(ts, v, 2)) for v in ts.leaf_nodes if len(ts.leaf_samples[v][0]) > 0]
            for cluster in ensemble.clusters
            for ts in cluster.forest.trees
        ]
        best_bf_dist = float("inf")
        lo_domain = np.array([schema.bounds[0][0], schema.bounds[1][0]], dtype=np.float64)
        hi_domain = np.array([schema.bounds[0][1], schema.bounds[1][1]], dtype=np.float64)

        for combo in itertools.product(*leaf_choices):
            lb = lo_domain.copy()
            ub = hi_domain.copy()
            for _, (l_box, u_box) in combo:
                lb = np.maximum(lb, l_box)
                ub = np.minimum(ub, u_box)
            if np.any(lb + 1e-4 >= ub):
                continue

            # Nearest point in the box to x_cur (strictly interior via tiny margin).
            x_cand = np.clip(x_cur, lb + 1e-5, ub - 1e-5)
            W_cand = np.zeros((len(Y), 2), dtype=np.float64)
            W_cand[:, 0] = aggregate_leaf_weights(f0, {0: combo[0][0], 1: combo[1][0]})
            W_cand[:, 1] = aggregate_leaf_weights(f1, {0: combo[2][0], 1: combo[3][0]})
            sub_res = ws.solve(W_cand, extract_duals=False)
            gap = float(np.sum(W_cand * c_alt_2d) - sub_res.obj)
            if gap <= 1e-4:
                best_bf_dist = min(best_bf_dist, scaled_l1_distance(schema, x_cur, x_cand))

        self.assertTrue(np.isfinite(best_bf_dist))
        self.assertAlmostEqual(res_abs.distance, best_bf_dist, places=3)

    def test_k2_m12a_m12b_min_abs_regret(self) -> None:
        rng = np.random.default_rng(303)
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
                3.0 + 0.2 * X[:, 0] + 0.8 * X[:, 1],
            ]
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[6.0, 6.0], a=[1.0, 1.0], K=14.0)
        schema = FeatureSchema.from_all_numerical(
            X, names=["promo", "season_ext"], immutable_features={"season_ext"}
        )
        rf0 = RandomForestRegressor(n_estimators=4, max_depth=3, random_state=10).fit(X, Y[:, 0])
        rf1 = RandomForestRegressor(n_estimators=4, max_depth=3, random_state=11).fit(X, Y[:, 1])
        ensemble = ForestEnsemble(
            base_schema=schema,
            clusters=(
                ClusterForest("c0", (0,), extract_forest(rf0, X, schema), (0, 1)),
                ClusterForest("c1", (1,), extract_forest(rf1, X, schema), (0, 1)),
            ),
        )

        x_cur = np.array([0.2, 0.0], dtype=np.float64)
        x_alt = np.array([1.8, 10.0], dtype=np.float64)
        W_cur = compute_ensemble_weights(ensemble, x_cur)
        W_alt = compute_ensemble_weights(ensemble, x_alt)
        z_star = solve_primal_newsvendor(inst, Y, W_cur).z_opt
        z_alt = solve_primal_newsvendor(inst, Y, W_alt).z_opt
        d0 = float(np.sum(W_cur * compute_product_delta(inst, Y, z_alt, z_star)))
        self.assertGreater(d0, 0.1)

        solver = CounterfactualSolver(ensemble, inst, Y)
        self.assertFalse(solver.solve_relative(x_cur, z_star, z_alt, lock_immutable=True).is_feasible)

        rho_abs, res_min = solver.solve_min_regret(
            x_cur, z_star, z_alt, mode="absolute", lock_immutable=True
        )
        self.assertTrue(res_min.is_feasible)
        self.assertGreater(rho_abs, 1e-3)
        self.assertGreaterEqual(res_min.n_callbacks, 1)
        self.assertAlmostEqual(float(res_min.x_cf[1]), float(x_cur[1]), places=8)

        # Strictly below rho_abs must be infeasible.
        res_below = solver.solve_absolute(
            x_cur,
            z_star,
            z_alt,
            lock_immutable=True,
            regret_rhs=(rho_abs - 1e-3) * d0,
            add_leaf_cut=False,
        )
        self.assertFalse(res_below.is_feasible)

        # At rho_abs * d0 (with tiny slack guard if needed, here exact rho_abs * d0), must be feasible.
        res_at = solver.solve_absolute(
            x_cur,
            z_star,
            z_alt,
            lock_immutable=True,
            regret_rhs=rho_abs * d0,
            add_leaf_cut=False,
        )
        self.assertTrue(res_at.is_feasible)
        self.assertAlmostEqual(float(res_at.x_cf[1]), float(x_cur[1]), places=8)

        # Independent regret verification at solved x_cf.
        W_true = compute_ensemble_weights(ensemble, res_at.x_cf)
        opt_cost = solve_primal_newsvendor(inst, Y, W_true).obj
        alt_cost = float(np.sum(W_true * compute_product_costs(inst, Y, z_alt)))
        self.assertLessEqual(alt_cost - opt_cost, rho_abs * d0 + 1e-4)

    def test_k2_fix_immutable_features_exact_threshold(self) -> None:
        # Base col 0 ("imm_base") is immutable; x_cur[0] == 3.0 hits exact split in forest 0,
        # NOT in forest 1; forest 1 also has a fully-immutable DerivedFeature hitting exact split 7.0.
        X_base = np.array(
            [
                [2.0, 0.0, 0.0],
                [4.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
                [4.0, 3.0, 3.0],
            ],
            dtype=np.float64,
        )
        base_schema = FeatureSchema.from_all_numerical(
            X_base,
            names=["imm_base", "act_0", "act_1"],
            immutable_features={"imm_base"},
        )

        # Forest 0 splits imm_base at 3.0 (from 2.0 vs 4.0).
        X_k0 = X_base[:, [0, 1]]
        y0 = np.array([1.0, 5.0, 1.0, 5.0], dtype=np.float64)
        rf0 = RandomForestRegressor(n_estimators=1, max_depth=1, bootstrap=False, random_state=0).fit(X_k0, y0)
        s0 = FeatureSchema.from_all_numerical(X_k0, names=["imm_base", "act_0"])
        f0 = extract_forest(rf0, X_k0, s0)
        self.assertAlmostEqual(float(f0.num_thresholds[0][0]), 3.0, places=6)

        # Forest 1 uses derived feature d_imm = 2 * imm_base + 1 (values 5.0 and 9.0 -> threshold 7.0)
        # and does not split imm_base at 3.0.
        d_imm = DerivedFeature(name="d_imm", coeffs={0: 2.0}, offset=1.0)
        specs_1 = (d_imm, 2)
        X_k1 = build_cluster_X(specs_1, X_base)
        y1 = np.array([2.0, 8.0, 2.0, 8.0], dtype=np.float64)
        rf1 = RandomForestRegressor(n_estimators=1, max_depth=1, bootstrap=False, random_state=0).fit(X_k1, y1)
        s1 = FeatureSchema.from_all_numerical(X_k1, names=["d_imm", "act_1"])
        f1 = extract_forest(rf1, X_k1, s1)
        self.assertAlmostEqual(float(f1.num_thresholds[0][0]), 7.0, places=6)

        ensemble = ForestEnsemble(
            base_schema=base_schema,
            clusters=(
                ClusterForest("c0", (0,), f0, (0, 1)),
                ClusterForest("c1", (1,), f1, specs_1),
            ),
        )

        x_cur = np.array([3.0, 0.5, 0.5], dtype=np.float64)
        m = gp.Model("k2_lock_exact")
        m.Params.OutputFlag = 0
        builder = RFMILPBuilder(ensemble, m, eps_split=1e-5)
        builder.build_base_rf(x_cur)
        builder.add_distance_objective(x_cur)
        builder.fix_immutable_features(x_cur)
        m.optimize()

        self.assertEqual(m.Status, GRB.OPTIMAL)
        x_cf, W_cf, _ = builder.extract_solution()
        self.assertAlmostEqual(float(x_cf[0]), 3.0, places=9)
        self.assertAlmostEqual(float(builder.x_derived[(1, 0)].X), 7.0, places=9)
        np.testing.assert_allclose(W_cf, compute_ensemble_weights(ensemble, x_cf), atol=1e-7)

    def test_k2_predictor_level_and_dual_coupling_error(self) -> None:
        rng = np.random.default_rng(404)
        n = 24
        X = rng.uniform(0.0, 10.0, size=(n, 2))
        Y = np.column_stack(
            [
                np.maximum(1.0, 2.0 + 1.5 * X[:, 0] + rng.normal(scale=0.3, size=n)),
                np.maximum(1.0, 12.0 - 0.8 * X[:, 1] + rng.normal(scale=0.3, size=n)),
            ]
        )
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[5.0, 5.0], a=[1.0, 1.0], K=15.0)
        schema = FeatureSchema.from_all_numerical(X, names=["promo_0", "promo_1"])
        rf0 = RandomForestRegressor(n_estimators=5, max_depth=3, random_state=1).fit(X, Y[:, 0])
        rf1 = RandomForestRegressor(n_estimators=5, max_depth=3, random_state=2).fit(X, Y[:, 1])
        ensemble = ForestEnsemble(
            base_schema=schema,
            clusters=(
                ClusterForest("c0", (0,), extract_forest(rf0, X, schema), (0, 1)),
                ClusterForest("c1", (1,), extract_forest(rf1, X, schema), (0, 1)),
            ),
        )

        x_cur = np.array([1.5, 2.0], dtype=np.float64)
        W_cur = compute_ensemble_weights(ensemble, x_cur)
        y_hat_cur = np.array([float(W_cur[:, 0] @ Y[:, 0]), float(W_cur[:, 1] @ Y[:, 1])])
        y_target = y_hat_cur + np.array([3.5, -1.5])

        z_star = solve_primal_newsvendor(inst, Y, W_cur).z_opt
        x_alt = np.array([8.5, 8.0], dtype=np.float64)
        z_alt = solve_primal_newsvendor(inst, Y, compute_ensemble_weights(ensemble, x_alt)).z_opt

        solver = CounterfactualSolver(ensemble, inst, Y)
        res = solver.solve_predictor_level(
            x_cur, y_target, j_inc=[0], j_dec=[1], z_star=z_star, z_alt=z_alt
        )
        self.assertTrue(res.is_feasible)
        W_true = compute_ensemble_weights(ensemble, res.x_cf)
        np.testing.assert_allclose(res.w_cf, W_true, atol=1e-7)
        self.assertGreaterEqual(float(W_true[:, 0] @ Y[:, 0]), float(y_target[0]) - 1e-6)
        self.assertLessEqual(float(W_true[:, 1] @ Y[:, 1]), float(y_target[1]) + 1e-6)

        with self.assertRaises(ValueError):
            solver.solve_absolute_dual_coupling(x_cur, z_star, z_alt)

    def test_k2_absolute_regret_rhs_with_leaf_cut_raises(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
        Y = np.array([[1.0, 2.0], [3.0, 2.0], [1.0, 4.0], [3.0, 4.0]], dtype=np.float64)
        inst = NewsvendorInstance(h=[1.0, 1.0], b=[4.0, 4.0], a=[1.0, 1.0], K=10.0)
        schema = FeatureSchema.from_all_numerical(X)
        rf0 = RandomForestRegressor(n_estimators=2, max_depth=2, random_state=0).fit(X, Y[:, 0])
        rf1 = RandomForestRegressor(n_estimators=2, max_depth=2, random_state=1).fit(X, Y[:, 1])
        ensemble = ForestEnsemble(
            base_schema=schema,
            clusters=(
                ClusterForest("c0", (0,), extract_forest(rf0, X, schema), (0, 1)),
                ClusterForest("c1", (1,), extract_forest(rf1, X, schema), (0, 1)),
            ),
        )
        solver = CounterfactualSolver(ensemble, inst, Y)
        with self.assertRaises(ValueError):
            solver.solve_absolute(
                np.array([0.0, 0.0]),
                np.array([1.0, 2.0]),
                np.array([3.0, 4.0]),
                regret_rhs=1.0,
                add_leaf_cut=True,
            )


if __name__ == "__main__":
    unittest.main()
