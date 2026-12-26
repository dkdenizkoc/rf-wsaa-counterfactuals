"""Counterfactual MILP solvers for contextual multi-item newsvendor (M3-M5, M12a-M12b)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .newsvendor import (
    NewsvendorInstance,
    PrimalNewsvendorWorkspace,
    add_dual_newsvendor_block,
    check_budget_feasible,
    compute_delta,
    compute_scenario_costs,
)
from .rf_constraints import ExtractedForest, RFMILPBuilder, aggregate_leaf_weights, compute_rf_weights


GRB_STATUS_NAMES: dict[int, str] = {
    GRB.LOADED: "GRB.LOADED",
    GRB.OPTIMAL: "GRB.OPTIMAL",
    GRB.INFEASIBLE: "GRB.INFEASIBLE",
    GRB.INF_OR_UNBD: "GRB.INF_OR_UNBD",
    GRB.UNBOUNDED: "GRB.UNBOUNDED",
    GRB.CUTOFF: "GRB.CUTOFF",
    GRB.ITERATION_LIMIT: "GRB.ITERATION_LIMIT",
    GRB.NODE_LIMIT: "GRB.NODE_LIMIT",
    GRB.TIME_LIMIT: "GRB.TIME_LIMIT",
    GRB.SOLUTION_LIMIT: "GRB.SOLUTION_LIMIT",
    GRB.INTERRUPTED: "GRB.INTERRUPTED",
    GRB.NUMERIC: "GRB.NUMERIC",
    GRB.SUBOPTIMAL: "GRB.SUBOPTIMAL",
}


@dataclass(frozen=True)
class CounterfactualResult:
    """Standardized solver output across Relative, Algorithm 1, and Dual Coupling."""

    method: str
    status: int
    is_feasible: bool
    x_cf: np.ndarray | None
    w_cf: np.ndarray | None
    distance: float
    delta_cf: float
    solve_time: float
    n_callbacks: int = 0
    n_leaf_cuts: int = 0
    n_valid_cuts: int = 0
    mip_gap: float = float("nan")

    @property
    def status_name(self) -> str:
        """Human-readable Gurobi status label."""
        return GRB_STATUS_NAMES.get(self.status, f"GRB.STATUS_{self.status}")


class CounterfactualSolver:
    """Builds and solves decision counterfactuals over an ExtractedForest."""

    def __init__(
        self,
        forest: ExtractedForest,
        nv_inst: NewsvendorInstance,
        Y_train: np.ndarray,
        tau_tol: float = 1e-5,
        eps_split: float = 1e-5,
        time_limit: float = 300.0,
        output_flag: int = 0,
    ) -> None:
        Y_arr = np.asarray(Y_train, dtype=np.float64)
        if Y_arr.shape != (forest.n_train, nv_inst.n_products):
            raise ValueError(
                f"Expected Y_train shape ({forest.n_train}, {nv_inst.n_products}), got {Y_arr.shape}."
            )
        self.forest = forest
        self.schema = forest.schema
        self.nv_inst = nv_inst
        self.Y_train = Y_arr
        self.tau_tol = float(tau_tol)
        self.eps_split = float(eps_split)
        self.time_limit = float(time_limit)
        self.output_flag = int(output_flag)
        self._nv_ws: PrimalNewsvendorWorkspace | None = None

    def _validate_target(self, z_alt: np.ndarray) -> None:
        if not check_budget_feasible(self.nv_inst, z_alt):
            z_arr = np.asarray(z_alt, dtype=np.float64)
            if np.any(z_arr < -1e-7):
                raise ValueError(
                    f"Target decision z_alt has negative entry (min={float(np.min(z_arr)):.4f})."
                )
            spend = float(np.dot(self.nv_inst.a, z_arr))
            raise ValueError(
                f"Target decision z_alt exceeds budget K ({spend:.4f} > {self.nv_inst.K:.4f})."
            )

    def _create_rf_milp(
        self,
        name: str,
        x_cur: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
        lazy_constraints: bool = False,
        with_distance_objective: bool = True,
    ) -> tuple[gp.Model, RFMILPBuilder]:
        model = gp.Model(name)
        model.Params.OutputFlag = self.output_flag
        model.Params.TimeLimit = self.time_limit
        model.Params.MIPGap = 0.0
        model.Params.FeasibilityTol = 1e-7
        model.Params.IntFeasTol = 1e-7
        if lazy_constraints:
            model.Params.LazyConstraints = 1

        builder = RFMILPBuilder(self.forest, model, eps_split=self.eps_split)
        builder.build_base_rf(x_cur)
        if with_distance_objective:
            builder.add_distance_objective(x_cur, penalties=penalties)
        if lock_immutable:
            builder.fix_immutable_features(x_cur)
        return model, builder

    @staticmethod
    def _has_incumbent(model: gp.Model) -> bool:
        return model.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.SUBOPTIMAL) and model.SolCount > 0

    def solve_relative(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
        regret_rhs: float = 0.0,
    ) -> CounterfactualResult:
        """Solve Relative counterfactual MILP (M3), Eq. (27)-(30)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        delta_star = compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)

        model, builder = self._create_rf_milp(
            "relative_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=False,
        )
        n_obs = self.forest.n_train
        # Eq. (30): sum_i w_i * delta_i(z^alt, z*) <= regret_rhs
        model.addConstr(
            gp.quicksum(builder.w[i] * float(delta_star[i]) for i in range(n_obs)) <= float(regret_rhs),
            name="rel_crit",
        )
        model.optimize()
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method="relative",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
            )

        x_cf, w_cf, _ = builder.extract_solution()
        return CounterfactualResult(
            method="relative",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(model.ObjVal),
            delta_cf=float(np.dot(w_cf, delta_star)),
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )

    def solve_absolute_alg1(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
    ) -> CounterfactualResult:
        """Solve Absolute counterfactual MILP via Algorithm 1 MIPSOL callbacks (M4)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        n_obs = self.forest.n_train
        T = self.forest.n_trees
        delta_star = compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
        c_alt = compute_scenario_costs(self.nv_inst, self.Y_train, z_alt)

        model, builder = self._create_rf_milp(
            "absolute_alg1_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=True,
        )
        # Initialize with Relative cut Eq. (30) to prune non-improving leaves immediately.
        model.addConstr(
            gp.quicksum(builder.w[i] * float(delta_star[i]) for i in range(n_obs)) <= 0.0,
            name="rel_init",
        )

        # Persistent reusable PrimalNewsvendor workspace eliminates per-callback variable rebuilds.
        if self._nv_ws is None:
            self._nv_ws = PrimalNewsvendorWorkspace(self.nv_inst, self.Y_train, output_flag=0)
        nv_ws = self._nv_ws
        w_vars = [builder.w[i] for i in range(n_obs)]
        leaf_vars_by_tree = [
            [(v, builder.phi[ts.tree_idx, v]) for v in ts.leaf_nodes] for ts in self.forest.trees
        ]

        stats = {"n_callbacks": 0, "n_leaf_cuts": 0, "n_valid_cuts": 0}

        def callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL:
                return
            stats["n_callbacks"] += 1

            # Identify active leaves first and compute exact leaf-induced w_vals without LP noise.
            active_leaf_vars: list[gp.Var] = []
            leaf_ids: dict[int, int] = {}
            for t_idx, t_leaves in enumerate(leaf_vars_by_tree):
                leaf_sol = cb_model.cbGetSolution([var for _, var in t_leaves])
                best_idx = int(np.argmax(leaf_sol))
                best_v, best_var = t_leaves[best_idx]
                active_leaf_vars.append(best_var)
                leaf_ids[t_idx] = int(best_v)

            w_vals = aggregate_leaf_weights(self.forest, leaf_ids)
            sub_res = nv_ws.solve(w_vals, extract_duals=False)
            if sub_res.z_opt is None:
                raise RuntimeError(f"Callback PrimalNewsvendor subproblem failed with status {sub_res.status}.")

            cost_alt = float(np.dot(w_vals, c_alt))
            gap = cost_alt - sub_res.obj
            if gap <= self.tau_tol:
                return

            # Eq. (31): Leaf region cut excluding the exact T-tree leaf combination.
            cb_model.cbLazy(gp.quicksum(active_leaf_vars) <= T - 1)
            stats["n_leaf_cuts"] += 1

            # Eq. (32): Valid inequality cutting off any leaf region where z_k* beats z^alt.
            delta_k = compute_delta(self.nv_inst, self.Y_train, z_alt, sub_res.z_opt)
            cb_model.cbLazy(
                gp.quicksum(w_vars[i] * float(delta_k[i]) for i in range(n_obs)) <= 0.0
            )
            stats["n_valid_cuts"] += 1

        model.optimize(callback)
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method="absolute_alg1",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
                n_callbacks=stats["n_callbacks"],
                n_leaf_cuts=stats["n_leaf_cuts"],
                n_valid_cuts=stats["n_valid_cuts"],
            )

        x_cf, w_cf, _ = builder.extract_solution()
        return CounterfactualResult(
            method="absolute_alg1",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(model.ObjVal),
            delta_cf=float(np.dot(w_cf, delta_star)),
            solve_time=elapsed,
            n_callbacks=stats["n_callbacks"],
            n_leaf_cuts=stats["n_leaf_cuts"],
            n_valid_cuts=stats["n_valid_cuts"],
            mip_gap=float(model.MIPGap),
        )

    def solve_absolute_dual_coupling(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray | None,
        z_alt: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
    ) -> CounterfactualResult:
        """Solve Absolute CF via extensive-form LP dual coupling (M5 oracle)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        n_obs = self.forest.n_train
        c_alt = compute_scenario_costs(self.nv_inst, self.Y_train, z_alt)
        delta_star = (
            compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
            if z_star is not None
            else None
        )

        model, builder = self._create_rf_milp(
            "absolute_dual_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=False,
        )

        # Dual variables and constraints of PrimalNewsvendor(w): Eq. (8)-(10).
        _, _, _, dual_rhs = add_dual_newsvendor_block(model, self.nv_inst, self.Y_train, builder.w)

        # Sec. 4.2 dual optimality certificate:
        # sum_i w_i c(z^alt, y_i) <= sum_{i,j} (-h_j y_{i,j} alpha_{i,j} + b_j y_{i,j} beta_{i,j}) - K gamma.
        model.addConstr(
            gp.quicksum(float(c_alt[i]) * builder.w[i] for i in range(n_obs)) <= dual_rhs,
            name="dc_opt",
        )

        model.optimize()
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method="absolute_dual",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
            )

        x_cf, w_cf, _ = builder.extract_solution()
        delta_val = float(np.dot(w_cf, delta_star)) if delta_star is not None else float("nan")
        return CounterfactualResult(
            method="absolute_dual",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(model.ObjVal),
            delta_cf=delta_val,
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )

    def solve_predictor_level(
        self,
        x_cur: np.ndarray,
        y_target: np.ndarray,
        j_inc: tuple[int, ...] | list[int] = (),
        j_dec: tuple[int, ...] | list[int] = (),
        z_star: np.ndarray | None = None,
        z_alt: np.ndarray | None = None,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
    ) -> CounterfactualResult:
        """Solve predictor-level RF counterfactual MILP (M6, RQ1)."""
        t0 = time.perf_counter()
        y_tgt = np.asarray(y_target, dtype=np.float64)
        if y_tgt.shape != (self.nv_inst.n_products,):
            raise ValueError(
                f"Expected y_target shape ({self.nv_inst.n_products},), got {y_tgt.shape}."
            )
        if not j_inc and not j_dec:
            raise ValueError("At least one of j_inc or j_dec must be non-empty.")

        delta_star = (
            compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
            if (z_star is not None and z_alt is not None)
            else None
        )

        model, builder = self._create_rf_milp(
            "predictor_level_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=False,
        )
        n_obs = self.forest.n_train
        for j in j_inc:
            model.addConstr(
                gp.quicksum(builder.w[i] * float(self.Y_train[i, int(j)]) for i in range(n_obs))
                >= float(y_tgt[int(j)]),
                name=f"pred_inc_{j}",
            )
        for j in j_dec:
            model.addConstr(
                gp.quicksum(builder.w[i] * float(self.Y_train[i, int(j)]) for i in range(n_obs))
                <= float(y_tgt[int(j)]),
                name=f"pred_dec_{j}",
            )
        model.optimize()
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method="predictor_level",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
            )

        x_cf, w_cf, _ = builder.extract_solution()
        delta_val = float(np.dot(w_cf, delta_star)) if delta_star is not None else float("nan")
        return CounterfactualResult(
            method="predictor_level",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(model.ObjVal),
            delta_cf=delta_val,
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )

    def solve_min_regret_rho(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
    ) -> tuple[float, CounterfactualResult]:
        """Compute minimum achievable regret fraction rho_min under hard-locked P_imm (M7, RQ3)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        w_cur = compute_rf_weights(self.forest, x_cur_arr)[0]
        delta_star = compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
        delta_0 = float(np.dot(w_cur, delta_star))
        if delta_0 <= 1e-12:
            raise ValueError(f"Baseline gap Delta_0 must be > 0 (got {delta_0:.6e}).")

        model, builder = self._create_rf_milp(
            "min_regret_rho",
            x_cur_arr,
            lock_immutable=True,
            lazy_constraints=False,
            with_distance_objective=False,
        )
        n_obs = self.forest.n_train
        model.setObjective(
            gp.quicksum(builder.w[i] * float(delta_star[i] / delta_0) for i in range(n_obs)),
            GRB.MINIMIZE,
        )
        model.optimize()
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            res = CounterfactualResult(
                method="min_regret_rho",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
            )
            return float("nan"), res

        x_cf, w_cf, _ = builder.extract_solution()
        delta_val = float(np.dot(w_cf, delta_star))
        rho_min = float(delta_val / delta_0)

        # Compute scaled l1 distance for reporting consistency.
        dist = 0.0
        for p in self.schema.numerical_cols + self.schema.binary_cols:
            name = self.schema.logical_name_for_col(p)
            dist += abs(float(x_cf[p] - x_cur_arr[p])) / self.schema.scale_for(name)
        for g_name, cols in self.schema.categorical_groups.items():
            l1_grp = sum(abs(float(x_cf[c] - x_cur_arr[c])) for c in cols)
            dist += (0.5 * l1_grp) / self.schema.scale_for(g_name)

        res = CounterfactualResult(
            method="min_regret_rho",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(dist),
            delta_cf=delta_val,
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )
        return rho_min, res

    def solve_min_abs_regret_rho(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
    ) -> tuple[float, CounterfactualResult]:
        """Compute the minimum absolute-regret fraction under hard-locked P_imm (M12a, FI1)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        w_cur = compute_rf_weights(self.forest, x_cur_arr)[0]
        delta_star = compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
        delta_0 = float(np.dot(w_cur, delta_star))
        if delta_0 <= 1e-12:
            raise ValueError(f"Baseline gap Delta_0 must be > 0 (got {delta_0:.6e}).")

        model, builder = self._create_rf_milp(
            "min_regret_abs_rho",
            x_cur_arr,
            lock_immutable=True,
            lazy_constraints=True,
            with_distance_objective=False,
        )

        n_obs = self.forest.n_train

        rho = model.addVar(name="rho", lb=0.0, vtype=GRB.CONTINUOUS)
        model.setObjective(
            rho,
            GRB.MINIMIZE,
        )

        model.addConstr(
            gp.quicksum(builder.w[i] * float(delta_star[i]) for i in range(n_obs))
            <= rho * delta_0,
            name="abs_regret_bound",
        )

        c_alt = compute_scenario_costs(self.nv_inst, self.Y_train, z_alt)
        w_vars = [builder.w[i] for i in range(n_obs)]
        leaf_vars_by_tree = [
            [(v, builder.phi[ts.tree_idx, v]) for v in ts.leaf_nodes]
            for ts in self.forest.trees
        ]

        if self._nv_ws is None:
            self._nv_ws = PrimalNewsvendorWorkspace(
                self.nv_inst, self.Y_train, output_flag=0
            )
        nv_ws = self._nv_ws
        stats = {"n_callbacks": 0, "n_valid_cuts": 0}

        def callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL:
                return
            stats["n_callbacks"] += 1

            leaf_ids = {}
            for t_idx, t_leaves in enumerate(leaf_vars_by_tree):
                leaf_sol = cb_model.cbGetSolution([var for _, var in t_leaves])
                best_idx = int(np.argmax(leaf_sol))
                best_v, _ = t_leaves[best_idx]
                leaf_ids[t_idx] = int(best_v)

            w_vals = aggregate_leaf_weights(self.forest, leaf_ids)
            sub_res = nv_ws.solve(w_vals, extract_duals=False)
            if sub_res.z_opt is None:
                raise RuntimeError(
                    f"Callback PrimalNewsvendor subproblem failed with status {sub_res.status}."
                )

            gap = float(np.dot(w_vals, c_alt) - sub_res.obj)
            rho_k = float(cb_model.cbGetSolution(rho))
            if gap <= rho_k * delta_0 + self.tau_tol:
                return

            # Epigraph cut only: do NOT add a T-1 leaf cut, because a leaf tuple rejected
            # at rho_k remains valid (and potentially optimal) at larger rho.
            delta_k = compute_delta(
                self.nv_inst, self.Y_train, z_alt, sub_res.z_opt
            )
            cb_model.cbLazy(
                gp.quicksum(w_vars[i] * float(delta_k[i]) for i in range(n_obs))
                <= rho * delta_0
            )
            stats["n_valid_cuts"] += 1

        model.optimize(callback=callback)
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            res = CounterfactualResult(
                method="min_regret_abs_rho",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
                n_callbacks=stats["n_callbacks"],
                n_valid_cuts=stats["n_valid_cuts"],
            )
            return float("nan"), res

        x_cf, w_cf, _ = builder.extract_solution()
        delta_val = float(np.dot(w_cf, delta_star))
        rho_abs = float(rho.X)

        # Compute scaled l1 distance for reporting consistency.
        dist = 0.0
        for p in self.schema.numerical_cols + self.schema.binary_cols:
            name = self.schema.logical_name_for_col(p)
            dist += abs(float(x_cf[p] - x_cur_arr[p])) / self.schema.scale_for(name)
        for g_name, cols in self.schema.categorical_groups.items():
            l1_grp = sum(abs(float(x_cf[c] - x_cur_arr[c])) for c in cols)
            dist += (0.5 * l1_grp) / self.schema.scale_for(g_name)

        res = CounterfactualResult(
            method="min_regret_abs_rho",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(dist),
            delta_cf=delta_val,
            solve_time=elapsed,
            n_callbacks=stats["n_callbacks"],
            n_valid_cuts=stats["n_valid_cuts"],
            mip_gap=float(model.MIPGap),
        )
        return rho_abs, res

    def solve_absolute_bounded_regret(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
        rho_target: float,
    ) -> CounterfactualResult:
        """Minimize feature distance subject to an absolute-regret bound (M12b, FI1)."""
        t0 = time.perf_counter()
        self._validate_target(z_alt)
        if not np.isfinite(rho_target) or rho_target < 0.0:
            raise ValueError(f"rho_target must be finite and nonnegative (got {rho_target}).")

        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        w_cur = compute_rf_weights(self.forest, x_cur_arr)[0]
        delta_star = compute_delta(self.nv_inst, self.Y_train, z_alt, z_star)
        delta_0 = float(np.dot(w_cur, delta_star))
        if delta_0 <= 1e-12:
            raise ValueError(f"Baseline gap Delta_0 must be > 0 (got {delta_0:.6e}).")

        model, builder = self._create_rf_milp(
            "absolute_bounded_regret_cf",
            x_cur_arr,
            lock_immutable=True,
            lazy_constraints=True,
            with_distance_objective=True,
        )
        n_obs = self.forest.n_train
        regret_rhs = float(rho_target) * delta_0
        init_rhs = regret_rhs + (self.tau_tol if rho_target > 0.0 else 0.0)
        model.addConstr(
            gp.quicksum(builder.w[i] * float(delta_star[i]) for i in range(n_obs))
            <= init_rhs,
            name="abs_regret_bound",
        )

        c_alt = compute_scenario_costs(self.nv_inst, self.Y_train, z_alt)
        w_vars = [builder.w[i] for i in range(n_obs)]
        leaf_vars_by_tree = [
            [(v, builder.phi[ts.tree_idx, v]) for v in ts.leaf_nodes]
            for ts in self.forest.trees
        ]

        if self._nv_ws is None:
            self._nv_ws = PrimalNewsvendorWorkspace(
                self.nv_inst, self.Y_train, output_flag=0
            )
        nv_ws = self._nv_ws
        stats = {"n_callbacks": 0, "n_valid_cuts": 0}

        def callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL:
                return
            stats["n_callbacks"] += 1

            leaf_ids: dict[int, int] = {}
            for t_idx, t_leaves in enumerate(leaf_vars_by_tree):
                leaf_sol = cb_model.cbGetSolution([var for _, var in t_leaves])
                best_idx = int(np.argmax(leaf_sol))
                best_v, _ = t_leaves[best_idx]
                leaf_ids[t_idx] = int(best_v)

            w_vals = aggregate_leaf_weights(self.forest, leaf_ids)
            sub_res = nv_ws.solve(w_vals, extract_duals=False)
            if sub_res.z_opt is None:
                raise RuntimeError(
                    f"Callback PrimalNewsvendor subproblem failed with status {sub_res.status}."
                )

            gap = float(np.dot(w_vals, c_alt) - sub_res.obj)
            if gap <= regret_rhs + self.tau_tol:
                return

            delta_k = compute_delta(
                self.nv_inst, self.Y_train, z_alt, sub_res.z_opt
            )
            cb_model.cbLazy(
                gp.quicksum(w_vars[i] * float(delta_k[i]) for i in range(n_obs))
                <= regret_rhs
            )
            stats["n_valid_cuts"] += 1

        model.optimize(callback=callback)
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method="absolute_bounded_regret",
                status=int(model.Status),
                is_feasible=False,
                x_cf=None,
                w_cf=None,
                distance=float("nan"),
                delta_cf=float("nan"),
                solve_time=elapsed,
                n_callbacks=stats["n_callbacks"],
                n_valid_cuts=stats["n_valid_cuts"],
            )

        x_cf, w_cf, _ = builder.extract_solution()
        return CounterfactualResult(
            method="absolute_bounded_regret",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=w_cf,
            distance=float(model.ObjVal),
            delta_cf=float(np.dot(w_cf, delta_star)),
            solve_time=elapsed,
            n_callbacks=stats["n_callbacks"],
            n_valid_cuts=stats["n_valid_cuts"],
            mip_gap=float(model.MIPGap),
        )
