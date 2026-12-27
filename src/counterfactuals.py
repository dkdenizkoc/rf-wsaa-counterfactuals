"""Counterfactual MILP solvers for contextual multi-item newsvendor (M3-M6, M12a-M12b)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .metrics import scaled_l1_distance
from .newsvendor import (
    NewsvendorInstance,
    PrimalNewsvendorWorkspace,
    add_dual_newsvendor_block,
    check_budget_feasible,
    compute_product_costs,
    compute_product_delta,
    compute_scenario_costs,
)
from .rf_constraints import (
    ForestEnsemble,
    RFMILPBuilder,
    aggregate_leaf_weights,
    compute_ensemble_weights,
)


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
    """Standardized solver output across Relative, Absolute, Min-Regret, and Dual Coupling."""

    method: str
    status: int
    is_feasible: bool
    x_cf: np.ndarray | None
    w_cf: np.ndarray | None  # 2D shape (n_train, n_products) when feasible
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
    """Builds and solves decision counterfactuals over a ForestEnsemble."""

    def __init__(
        self,
        ensemble: ForestEnsemble,
        nv_inst: NewsvendorInstance,
        Y_train: np.ndarray,
        tau_tol: float = 1e-5,
        eps_split: float = 1e-5,
        time_limit: float = 300.0,
        output_flag: int = 0,
    ) -> None:
        if ensemble.n_products != nv_inst.n_products:
            raise ValueError(
                f"ensemble.n_products ({ensemble.n_products}) != nv_inst.n_products ({nv_inst.n_products})."
            )
        Y_arr = np.asarray(Y_train, dtype=np.float64)
        if Y_arr.shape != (ensemble.n_train, nv_inst.n_products):
            raise ValueError(
                f"Expected Y_train shape ({ensemble.n_train}, {nv_inst.n_products}), got {Y_arr.shape}."
            )
        self.ensemble = ensemble
        self.schema = ensemble.base_schema
        self.nv_inst = nv_inst
        self.Y_train = Y_arr
        self.tau_tol = float(tau_tol)
        self.eps_split = float(eps_split)
        self.time_limit = float(time_limit)
        self.output_flag = int(output_flag)
        self._nv_ws: PrimalNewsvendorWorkspace | None = None

    def _get_nv_workspace(self) -> PrimalNewsvendorWorkspace:
        if self._nv_ws is None:
            self._nv_ws = PrimalNewsvendorWorkspace(self.nv_inst, self.Y_train, output_flag=0)
        return self._nv_ws

    def _validate_target(self, z_alt: np.ndarray) -> np.ndarray:
        z_arr = np.asarray(z_alt, dtype=np.float64)
        if not check_budget_feasible(self.nv_inst, z_arr):
            if np.any(z_arr < -1e-7):
                raise ValueError(
                    f"Target decision z_alt has negative entry (min={float(np.min(z_arr)):.4f})."
                )
            spend = float(np.dot(self.nv_inst.a, z_arr))
            raise ValueError(
                f"Target decision z_alt exceeds budget K ({spend:.4f} > {self.nv_inst.K:.4f})."
            )
        return z_arr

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

        builder = RFMILPBuilder(self.ensemble, model, eps_split=self.eps_split)
        builder.build_base_rf(x_cur)
        if with_distance_objective:
            builder.add_distance_objective(x_cur, penalties=penalties)
        if lock_immutable:
            builder.fix_immutable_features(x_cur)
        return model, builder

    def _cluster_delta_expr(self, builder: RFMILPBuilder, delta_2d: np.ndarray) -> gp.LinExpr:
        """Build sum_k sum_i w_{k,i} * sum_{j in P_k} delta_{i,j}."""
        cluster_deltas = [
            delta_2d[:, list(c.products)].sum(axis=1) for c in self.ensemble.clusters
        ]
        n_obs = self.ensemble.n_train
        return gp.quicksum(
            builder.w[k, i] * float(cluster_deltas[k][i])
            for k in range(self.ensemble.n_clusters)
            for i in range(n_obs)
        )

    def _build_lazy_callback(
        self,
        builder: RFMILPBuilder,
        z_alt: np.ndarray,
        c_alt_2d: np.ndarray,
        regret_rhs: float = 0.0,
        add_leaf_cut: bool = False,
        rho_var: gp.Var | None = None,
        delta_0: float | None = None,
        stats: dict[str, int] | None = None,
    ):
        """Build unified MIPSOL lazy-cut callback for fixed-RHS and epigraph absolute modes."""
        if rho_var is not None and delta_0 is None:
            raise ValueError("delta_0 is required when rho_var is provided.")

        leaf_vars_by_cluster_tree: dict[tuple[int, int], list[tuple[int, gp.Var]]] = {
            (k, ts.tree_idx): [(v, builder.phi[k, ts.tree_idx, v]) for v in ts.leaf_nodes]
            for k, cluster in enumerate(self.ensemble.clusters)
            for ts in cluster.forest.trees
        }
        total_trees = self.ensemble.n_total_trees
        n_obs = self.ensemble.n_train
        n_products = self.ensemble.n_products
        nv_ws = self._get_nv_workspace()
        epigraph_mode = rho_var is not None

        def callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL:
                return
            if stats is not None:
                stats["n_callbacks"] += 1

            active_leaf_vars: list[gp.Var] = []
            leaf_ids: dict[tuple[int, int], int] = {}
            for (k, t_idx), t_leaves in leaf_vars_by_cluster_tree.items():
                leaf_sol = cb_model.cbGetSolution([var for _, var in t_leaves])
                best_idx = int(np.argmax(leaf_sol))
                best_v, best_var = t_leaves[best_idx]
                active_leaf_vars.append(best_var)
                leaf_ids[(k, t_idx)] = int(best_v)

            W_vals = np.zeros((n_obs, n_products), dtype=np.float64)
            for k, cluster in enumerate(self.ensemble.clusters):
                leaf_ids_k = {
                    ts.tree_idx: leaf_ids[(k, ts.tree_idx)] for ts in cluster.forest.trees
                }
                w_k = aggregate_leaf_weights(cluster.forest, leaf_ids_k)
                W_vals[:, list(cluster.products)] = w_k[:, None]

            sub_res = nv_ws.solve(W_vals, extract_duals=False)
            if sub_res.z_opt is None:
                raise RuntimeError(
                    f"Callback PrimalNewsvendor subproblem failed with status {sub_res.status}."
                )

            gap = float(np.sum(W_vals * c_alt_2d) - sub_res.obj)
            if epigraph_mode:
                rho_k = float(cb_model.cbGetSolution(rho_var))
                threshold = rho_k * delta_0 + self.tau_tol
                if gap <= threshold:
                    return
                delta_k_2d = compute_product_delta(self.nv_inst, self.Y_train, z_alt, sub_res.z_opt)
                cb_model.cbLazy(self._cluster_delta_expr(builder, delta_k_2d) <= rho_var * delta_0)
                if stats is not None:
                    stats["n_valid_cuts"] += 1
            else:
                threshold = regret_rhs + self.tau_tol
                if gap <= threshold:
                    return
                if add_leaf_cut:
                    cb_model.cbLazy(gp.quicksum(active_leaf_vars) <= total_trees - 1)
                    if stats is not None:
                        stats["n_leaf_cuts"] += 1
                delta_k_2d = compute_product_delta(self.nv_inst, self.Y_train, z_alt, sub_res.z_opt)
                cb_model.cbLazy(self._cluster_delta_expr(builder, delta_k_2d) <= regret_rhs)
                if stats is not None:
                    stats["n_valid_cuts"] += 1

        return callback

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
        """Solve Relative counterfactual MILP (M3, M8-M11 Relative), Eq. (27)-(30)."""
        t0 = time.perf_counter()
        z_alt_arr = self._validate_target(z_alt)
        delta_2d = compute_product_delta(self.nv_inst, self.Y_train, z_alt_arr, z_star)

        model, builder = self._create_rf_milp(
            "relative_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=False,
        )
        model.addConstr(
            self._cluster_delta_expr(builder, delta_2d) <= float(regret_rhs),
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

        x_cf, W_cf, _ = builder.extract_solution()
        return CounterfactualResult(
            method="relative",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=W_cf,
            distance=float(model.ObjVal),
            delta_cf=float(np.sum(W_cf * delta_2d)),
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )

    def solve_absolute(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
        regret_rhs: float = 0.0,
        add_leaf_cut: bool = True,
    ) -> CounterfactualResult:
        """Solve Absolute counterfactual MILP via MIPSOL lazy cuts (M4, M11 Absolute, M12b)."""
        t0 = time.perf_counter()
        z_alt_arr = self._validate_target(z_alt)
        rhs = float(regret_rhs)
        if not np.isfinite(rhs) or rhs < 0.0:
            raise ValueError(f"regret_rhs must be finite and nonnegative (got {regret_rhs}).")
        if rhs > 0.0 and add_leaf_cut:
            raise ValueError("add_leaf_cut must be False when regret_rhs > 0.0.")

        method_name = "absolute" if rhs == 0.0 else "absolute_bounded_regret"
        delta_2d = compute_product_delta(self.nv_inst, self.Y_train, z_alt_arr, z_star)
        c_alt_2d = compute_product_costs(self.nv_inst, self.Y_train, z_alt_arr)

        model, builder = self._create_rf_milp(
            f"{method_name}_cf",
            x_cur,
            lock_immutable=lock_immutable,
            penalties=penalties,
            lazy_constraints=True,
        )
        init_rhs = rhs + self.tau_tol if rhs > 0.0 else 0.0
        model.addConstr(
            self._cluster_delta_expr(builder, delta_2d) <= init_rhs,
            name="rel_init",
        )

        stats = {"n_callbacks": 0, "n_leaf_cuts": 0, "n_valid_cuts": 0}
        callback = self._build_lazy_callback(
            builder,
            z_alt=z_alt_arr,
            c_alt_2d=c_alt_2d,
            regret_rhs=rhs,
            add_leaf_cut=add_leaf_cut,
            stats=stats,
        )
        model.optimize(callback)
        elapsed = time.perf_counter() - t0

        if not self._has_incumbent(model):
            return CounterfactualResult(
                method=method_name,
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

        x_cf, W_cf, _ = builder.extract_solution()
        return CounterfactualResult(
            method=method_name,
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=W_cf,
            distance=float(model.ObjVal),
            delta_cf=float(np.sum(W_cf * delta_2d)),
            solve_time=elapsed,
            n_callbacks=stats["n_callbacks"],
            n_leaf_cuts=stats["n_leaf_cuts"],
            n_valid_cuts=stats["n_valid_cuts"],
            mip_gap=float(model.MIPGap),
        )

    def solve_min_regret(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray,
        z_alt: np.ndarray,
        mode: str = "relative",
        lock_immutable: bool = True,
    ) -> tuple[float, CounterfactualResult]:
        """Compute minimum achievable regret fraction under relative (M7) or absolute (M12a) mode."""
        t0 = time.perf_counter()
        z_alt_arr = self._validate_target(z_alt)
        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        W_cur = compute_ensemble_weights(self.ensemble, x_cur_arr)
        delta_2d = compute_product_delta(self.nv_inst, self.Y_train, z_alt_arr, z_star)
        delta_0 = float(np.sum(W_cur * delta_2d))
        if delta_0 <= 1e-12:
            raise ValueError(f"Baseline gap Delta_0 must be > 0 (got {delta_0:.6e}).")

        if mode not in ("relative", "absolute"):
            raise ValueError(f"Unknown mode {mode!r}. Choose from: 'relative', 'absolute'.")

        method_name = f"min_regret_{mode}"
        stats = {"n_callbacks": 0, "n_leaf_cuts": 0, "n_valid_cuts": 0}
        rho_var: gp.Var | None = None

        if mode == "relative":
            model, builder = self._create_rf_milp(
                method_name,
                x_cur_arr,
                lock_immutable=lock_immutable,
                lazy_constraints=False,
                with_distance_objective=False,
            )
            model.setObjective(
                self._cluster_delta_expr(builder, delta_2d / delta_0),
                GRB.MINIMIZE,
            )
            model.optimize()
        else:
            model, builder = self._create_rf_milp(
                method_name,
                x_cur_arr,
                lock_immutable=lock_immutable,
                lazy_constraints=True,
                with_distance_objective=False,
            )
            rho_var = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="rho")
            model.setObjective(rho_var, GRB.MINIMIZE)
            model.addConstr(
                self._cluster_delta_expr(builder, delta_2d) <= rho_var * delta_0,
                name="abs_regret_bound",
            )
            c_alt_2d = compute_product_costs(self.nv_inst, self.Y_train, z_alt_arr)
            callback = self._build_lazy_callback(
                builder,
                z_alt=z_alt_arr,
                c_alt_2d=c_alt_2d,
                add_leaf_cut=False,
                rho_var=rho_var,
                delta_0=delta_0,
                stats=stats,
            )
            model.optimize(callback)

        elapsed = time.perf_counter() - t0
        if not self._has_incumbent(model):
            res = CounterfactualResult(
                method=method_name,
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
            return float("nan"), res

        x_cf, W_cf, _ = builder.extract_solution()
        delta_val = float(np.sum(W_cf * delta_2d))
        rho_val = float(delta_val / delta_0) if mode == "relative" else float(rho_var.X)
        dist = scaled_l1_distance(self.ensemble.base_schema, x_cur_arr, x_cf)
        res = CounterfactualResult(
            method=method_name,
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=W_cf,
            distance=dist,
            delta_cf=delta_val,
            solve_time=elapsed,
            n_callbacks=stats["n_callbacks"],
            n_leaf_cuts=stats["n_leaf_cuts"],
            n_valid_cuts=stats["n_valid_cuts"],
            mip_gap=float(model.MIPGap),
        )
        return rho_val, res

    def solve_absolute_dual_coupling(
        self,
        x_cur: np.ndarray,
        z_star: np.ndarray | None,
        z_alt: np.ndarray,
        lock_immutable: bool = False,
        penalties: dict[str, float] | None = None,
    ) -> CounterfactualResult:
        """Solve Absolute CF via extensive-form LP dual coupling (M5 oracle, K=1 only)."""
        if self.ensemble.n_clusters != 1:
            raise ValueError(
                f"solve_absolute_dual_coupling supports only K=1 ensembles "
                f"(got {self.ensemble.n_clusters} clusters)."
            )
        t0 = time.perf_counter()
        z_alt_arr = self._validate_target(z_alt)
        n_obs = self.ensemble.n_train
        c_alt = compute_scenario_costs(self.nv_inst, self.Y_train, z_alt_arr)
        delta_2d = (
            compute_product_delta(self.nv_inst, self.Y_train, z_alt_arr, z_star)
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

        w_list = [builder.w[0, i] for i in range(n_obs)]
        _, _, _, dual_rhs = add_dual_newsvendor_block(model, self.nv_inst, self.Y_train, w_list)
        model.addConstr(
            gp.quicksum(float(c_alt[i]) * w_list[i] for i in range(n_obs)) <= dual_rhs,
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

        x_cf, W_cf, _ = builder.extract_solution()
        delta_val = float(np.sum(W_cf * delta_2d)) if delta_2d is not None else float("nan")
        return CounterfactualResult(
            method="absolute_dual",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=W_cf,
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

        delta_2d = (
            compute_product_delta(self.nv_inst, self.Y_train, z_alt, z_star)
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
        n_obs = self.ensemble.n_train
        prod_to_cluster = self.ensemble.product_to_cluster
        for j in j_inc:
            jj = int(j)
            kj = prod_to_cluster[jj]
            model.addConstr(
                gp.quicksum(builder.w[kj, i] * float(self.Y_train[i, jj]) for i in range(n_obs))
                >= float(y_tgt[jj]),
                name=f"pred_inc_{jj}",
            )
        for j in j_dec:
            jj = int(j)
            kj = prod_to_cluster[jj]
            model.addConstr(
                gp.quicksum(builder.w[kj, i] * float(self.Y_train[i, jj]) for i in range(n_obs))
                <= float(y_tgt[jj]),
                name=f"pred_dec_{jj}",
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

        x_cf, W_cf, _ = builder.extract_solution()
        delta_val = float(np.sum(W_cf * delta_2d)) if delta_2d is not None else float("nan")
        return CounterfactualResult(
            method="predictor_level",
            status=int(model.Status),
            is_feasible=True,
            x_cf=x_cf,
            w_cf=W_cf,
            distance=float(model.ObjVal),
            delta_cf=delta_val,
            solve_time=elapsed,
            mip_gap=float(model.MIPGap),
        )
