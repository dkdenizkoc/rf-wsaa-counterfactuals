"""Multi-item budget-constrained newsvendor primal/dual solvers and helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB


@dataclass(frozen=True)
class NewsvendorInstance:
    """Cost and budget parameters for a multi-item newsvendor problem.

    Attributes:
        h: Holding (overage) unit costs, shape (n_products,), strictly positive.
        b: Shortage (underage) unit costs, shape (n_products,), strictly positive.
        a: Capital or capacity consumption weights, shape (n_products,), strictly positive.
        K: Shared budget limit, strictly positive scalar.
    """

    h: np.ndarray
    b: np.ndarray
    a: np.ndarray
    K: float

    def __post_init__(self) -> None:
        h_arr = np.asarray(self.h, dtype=np.float64)
        b_arr = np.asarray(self.b, dtype=np.float64)
        a_arr = np.asarray(self.a, dtype=np.float64)
        if h_arr.ndim != 1 or b_arr.shape != h_arr.shape or a_arr.shape != h_arr.shape:
            raise ValueError("h, b, and a must be 1D arrays with identical shapes.")
        if np.any(h_arr <= 0) or np.any(b_arr <= 0) or np.any(a_arr <= 0):
            raise ValueError("All cost and budget coefficients (h, b, a) must be > 0.")
        if self.K <= 0:
            raise ValueError("Budget K must be > 0.")
        object.__setattr__(self, "h", h_arr)
        object.__setattr__(self, "b", b_arr)
        object.__setattr__(self, "a", a_arr)
        object.__setattr__(self, "K", float(self.K))

    @property
    def n_products(self) -> int:
        """Number of products (items)."""
        return int(self.h.shape[0])


@dataclass(frozen=True)
class NewsvendorResult:
    """Solution container returned by primal or dual newsvendor solvers."""

    status: int
    obj: float
    z_opt: np.ndarray | None
    alpha: np.ndarray | None
    beta: np.ndarray | None
    gamma: float | None
    solve_time: float


def validate_demands_and_weights(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    w: np.ndarray,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes and nonnegativity of demand matrix Y and weights w.

    Accepts either shared 1D weights of shape (n_obs,) or product-specific 2D
    weights of shape (n_obs, n_products). Returns (Y_arr, W_clean) where W_clean
    is always 2D of shape (n_obs, n_products).
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] != inst.n_products:
        raise ValueError(f"Expected Y of shape (n_obs, {inst.n_products}), got {Y_arr.shape}.")
    n_obs = Y_arr.shape[0]
    if np.any(Y_arr < -tol):
        raise ValueError("Realized demands Y must be nonnegative.")
    if np.any(w_arr < -tol):
        raise ValueError("Sample weights w must be nonnegative.")

    if w_arr.ndim == 1:
        if w_arr.shape != (n_obs,):
            raise ValueError(f"Expected 1D w of shape ({n_obs},), got {w_arr.shape}.")
        w_clean = np.maximum(w_arr, 0.0)
        if abs(float(w_clean.sum()) - 1.0) > 1e-4:
            raise ValueError(f"Sample weights must sum to 1 (got {w_clean.sum():.8f}).")
        W_clean = np.repeat(w_clean[:, None], inst.n_products, axis=1)
    elif w_arr.ndim == 2:
        if w_arr.shape != (n_obs, inst.n_products):
            raise ValueError(
                f"Expected 2D w of shape ({n_obs}, {inst.n_products}), got {w_arr.shape}."
            )
        W_clean = np.maximum(w_arr, 0.0)
        col_sums = W_clean.sum(axis=0)
        if np.any(np.abs(col_sums - 1.0) > 1e-4):
            raise ValueError(
                f"Each column of sample weights must sum to 1 (got {col_sums})."
            )
    else:
        raise ValueError(
            f"Expected w of shape ({n_obs},) or ({n_obs}, {inst.n_products}), got {w_arr.shape}."
        )
    return Y_arr, W_clean


def check_budget_feasible(
    inst: NewsvendorInstance,
    z: np.ndarray,
    tol: float = 1e-7,
) -> bool:
    """Return True if z >= 0 and a^T z <= K within numerical tolerance."""
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.shape != (inst.n_products,):
        raise ValueError(f"Expected z of shape ({inst.n_products},), got {z_arr.shape}.")
    if np.any(z_arr < -tol):
        return False
    return float(inst.a @ z_arr) <= inst.K + tol


def compute_product_costs(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Compute per-(observation, product) newsvendor cost matrix of shape (n_obs, n_products)."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] != inst.n_products:
        raise ValueError(f"Expected Y of shape (n_obs, {inst.n_products}), got {Y_arr.shape}.")
    if z_arr.shape != (inst.n_products,):
        raise ValueError(f"Expected z of shape ({inst.n_products},), got {z_arr.shape}.")

    diff = z_arr[None, :] - Y_arr
    overage = np.maximum(diff, 0.0) * inst.h[None, :]
    underage = np.maximum(-diff, 0.0) * inst.b[None, :]
    return overage + underage


def compute_product_delta(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    z_alt: np.ndarray,
    z_ref: np.ndarray,
) -> np.ndarray:
    """Compute pairwise per-(observation, product) cost difference of shape (n_obs, n_products)."""
    return compute_product_costs(inst, Y, z_alt) - compute_product_costs(inst, Y, z_ref)


def compute_scenario_costs(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Compute per-observation newsvendor cost c(z, y_i) for all rows i."""
    return compute_product_costs(inst, Y, z).sum(axis=1)


def compute_delta(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    z_alt: np.ndarray,
    z_ref: np.ndarray,
) -> np.ndarray:
    """Compute pairwise scenario cost difference delta_i = c(z_alt, y_i) - c(z_ref, y_i)."""
    return compute_product_delta(inst, Y, z_alt, z_ref).sum(axis=1)


class PrimalNewsvendorWorkspace:
    """Reusable extensive-form primal LP workspace implementing Eq. (4)-(7).

    Keeping a persistent Gurobi model avoids rebuilding n_obs * n_products auxiliary
    variables on each callback trigger inside Algorithm 1.
    """

    def __init__(self, inst: NewsvendorInstance, Y: np.ndarray, output_flag: int = 0) -> None:
        self.inst = inst
        self.Y = np.asarray(Y, dtype=np.float64)
        if self.Y.ndim != 2 or self.Y.shape[1] != inst.n_products:
            raise ValueError(f"Expected Y of shape (n_obs, {inst.n_products}), got {self.Y.shape}.")
        self.n_obs = int(self.Y.shape[0])
        self.n_products = inst.n_products

        self.model = gp.Model("PrimalNewsvendor")
        self.model.Params.OutputFlag = output_flag
        self.model.Params.Method = 1  # Dual simplex reuses warm basis cleanly on obj changes.

        self.z = self.model.addMVar(self.n_products, lb=0.0, vtype=GRB.CONTINUOUS, name="z")
        self.u = self.model.addMVar((self.n_obs, self.n_products), lb=0.0, vtype=GRB.CONTINUOUS, name="u")

        # Eq. (5): u_{i,j} - h_j z_j >= -h_j y_{i,j}
        self.over_constrs = [
            [
                self.model.addConstr(
                    self.u[i, j] - inst.h[j] * self.z[j] >= -inst.h[j] * self.Y[i, j],
                    name=f"over_{i}_{j}",
                )
                for j in range(self.n_products)
            ]
            for i in range(self.n_obs)
        ]
        # Eq. (6): u_{i,j} + b_j z_j >= b_j y_{i,j}
        self.under_constrs = [
            [
                self.model.addConstr(
                    self.u[i, j] + inst.b[j] * self.z[j] >= inst.b[j] * self.Y[i, j],
                    name=f"under_{i}_{j}",
                )
                for j in range(self.n_products)
            ]
            for i in range(self.n_obs)
        ]
        # Eq. (7): -sum_j a_j z_j >= -K
        self.budget_constr = self.model.addConstr(
            -gp.quicksum(inst.a[j] * self.z[j] for j in range(self.n_products)) >= -inst.K,
            name="budget",
        )
        self.model.update()

    def solve(self, w: np.ndarray, extract_duals: bool = True) -> NewsvendorResult:
        """Update sample weights in Eq. (4) objective and solve PrimalNewsvendor(w)."""
        t0 = time.perf_counter()
        _, W_clean = validate_demands_and_weights(self.inst, self.Y, w)

        self.u.Obj = W_clean
        self.model.ModelSense = GRB.MINIMIZE
        self.model.optimize()
        elapsed = time.perf_counter() - t0

        if self.model.Status != GRB.OPTIMAL:
            return NewsvendorResult(
                status=int(self.model.Status),
                obj=float("nan"),
                z_opt=None,
                alpha=None,
                beta=None,
                gamma=None,
                solve_time=elapsed,
            )

        z_opt = np.asarray(self.z.X, dtype=np.float64)
        alpha = beta = None
        gamma = None
        if extract_duals:
            alpha = np.array(
                [[self.over_constrs[i][j].Pi for j in range(self.n_products)] for i in range(self.n_obs)],
                dtype=np.float64,
            )
            beta = np.array(
                [[self.under_constrs[i][j].Pi for j in range(self.n_products)] for i in range(self.n_obs)],
                dtype=np.float64,
            )
            gamma = float(self.budget_constr.Pi)

        return NewsvendorResult(
            status=int(self.model.Status),
            obj=float(self.model.ObjVal),
            z_opt=z_opt,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            solve_time=elapsed,
        )


def solve_primal_newsvendor(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    w: np.ndarray,
    output_flag: int = 0,
) -> NewsvendorResult:
    """Solve extensive-form primal newsvendor LP PrimalNewsvendor(w), Eq. (4)-(7)."""
    ws = PrimalNewsvendorWorkspace(inst, Y, output_flag=output_flag)
    return ws.solve(w, extract_duals=True)


def add_dual_newsvendor_block(
    model: gp.Model,
    inst: NewsvendorInstance,
    Y: np.ndarray,
    w_rhs: np.ndarray | list[gp.Var] | dict[int, gp.Var],
) -> tuple[gp.MVar, gp.MVar, gp.Var, gp.LinExpr]:
    """Add DualNewsvendor(w) variables, Eq. (9)-(10) constraints, and return Eq. (8) objective expr."""
    n_obs = int(Y.shape[0])
    n_products = inst.n_products

    alpha = model.addMVar((n_obs, n_products), lb=0.0, vtype=GRB.CONTINUOUS, name="alpha")
    beta = model.addMVar((n_obs, n_products), lb=0.0, vtype=GRB.CONTINUOUS, name="beta")
    gamma = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="gamma")

    # Eq. (8): sum_{i,j} (-h_j y_{i,j} alpha_{i,j} + b_j y_{i,j} beta_{i,j}) - K * gamma
    obj_expr = (
        gp.quicksum(
            (-inst.h[j] * Y[i, j]) * alpha[i, j] + (inst.b[j] * Y[i, j]) * beta[i, j]
            for i in range(n_obs)
            for j in range(n_products)
        )
        - inst.K * gamma
    )

    # Eq. (9): alpha_{i,j} + beta_{i,j} <= w_i
    for i in range(n_obs):
        w_i = float(w_rhs[i]) if isinstance(w_rhs, np.ndarray) else w_rhs[i]
        for j in range(n_products):
            model.addConstr(alpha[i, j] + beta[i, j] <= w_i, name=f"dual_u_{i}_{j}")

    # Eq. (10): sum_i (-h_j alpha_{i,j} + b_j beta_{i,j}) - a_j gamma <= 0
    for j in range(n_products):
        model.addConstr(
            gp.quicksum(-inst.h[j] * alpha[i, j] + inst.b[j] * beta[i, j] for i in range(n_obs))
            - inst.a[j] * gamma
            <= 0.0,
            name=f"dual_z_{j}",
        )

    return alpha, beta, gamma, obj_expr


def solve_dual_newsvendor(
    inst: NewsvendorInstance,
    Y: np.ndarray,
    w: np.ndarray,
    output_flag: int = 0,
) -> NewsvendorResult:
    """Solve standalone extensive-form dual LP DualNewsvendor(w), Eq. (8)-(10)."""
    t0 = time.perf_counter()
    Y_arr, W_clean = validate_demands_and_weights(inst, Y, w)
    if not np.allclose(W_clean, W_clean[:, :1], atol=1e-12):
        raise ValueError("solve_dual_newsvendor supports only shared (K=1) weights across products.")

    model = gp.Model("DualNewsvendor")
    model.Params.OutputFlag = output_flag
    alpha, beta, gamma, obj_expr = add_dual_newsvendor_block(model, inst, Y_arr, W_clean[:, 0])
    model.setObjective(obj_expr, GRB.MAXIMIZE)

    model.optimize()
    elapsed = time.perf_counter() - t0

    if model.Status != GRB.OPTIMAL:
        return NewsvendorResult(
            status=int(model.Status),
            obj=float("nan"),
            z_opt=None,
            alpha=None,
            beta=None,
            gamma=None,
            solve_time=elapsed,
        )

    return NewsvendorResult(
        status=int(model.Status),
        obj=float(model.ObjVal),
        z_opt=None,
        alpha=np.asarray(alpha.X, dtype=np.float64),
        beta=np.asarray(beta.X, dtype=np.float64),
        gamma=float(gamma.X),
        solve_time=elapsed,
    )


def _scale_to_budget(inst: NewsvendorInstance, z: np.ndarray) -> np.ndarray:
    """Scale a non-negative order vector proportionally down if it exceeds budget K."""
    z_out = np.maximum(0.0, np.asarray(z, dtype=np.float64))
    spend = float(np.dot(inst.a, z_out))
    if spend > inst.K and spend > 0.0:
        z_out = z_out * (inst.K / spend)
    return z_out


def find_z_alt(
    inst: NewsvendorInstance,
    Y_train: np.ndarray,
    method: str = "context_pair",
    w_alt: np.ndarray | None = None,
    dates_train: np.ndarray | None = None,
    target_weekday: int | None = None,
    n_weeks: int = 3,
    output_flag: int = 0,
) -> np.ndarray:
    """Build a budget-feasible alternative order z_alt.

    Supported methods:
    - "context_pair": optimal M1 order under supplied alternative context weights w_alt
      (Forel et al., 2023; supports both Relative M3 and Absolute M4).
    - "same_weekday_3w": average sales of the last `n_weeks` matching weekdays in
      `Y_train`, scaled down proportionally if spending exceeds budget K.
    """
    Y_arr = np.asarray(Y_train, dtype=np.float64)
    if Y_arr.ndim != 2 or Y_arr.shape[1] != inst.n_products:
        raise ValueError(f"Expected Y_train shape (n_obs, {inst.n_products}), got {Y_arr.shape}.")

    if method == "context_pair":
        if w_alt is None:
            raise ValueError("method='context_pair' requires w_alt weights.")
        res = solve_primal_newsvendor(inst, Y_arr, w_alt, output_flag=output_flag)
        if res.z_opt is None:
            raise RuntimeError("context_pair solve failed to return an optimal z_alt.")
        return res.z_opt

    if method == "same_weekday_3w":
        if dates_train is None or target_weekday is None:
            raise ValueError("method='same_weekday_3w' requires dates_train and target_weekday.")
        if n_weeks <= 0:
            raise ValueError(f"n_weeks must be > 0, got {n_weeks}.")
        dow_arr = np.asarray(dates_train.dayofweek if hasattr(dates_train, "dayofweek") else dates_train, dtype=int)
        match_idx = np.flatnonzero(dow_arr == int(target_weekday))
        if len(match_idx) == 0:
            raise ValueError(f"No training observations found for weekday={target_weekday}.")
        sel = match_idx[-int(n_weeks):]
        return _scale_to_budget(inst, Y_arr[sel].mean(axis=0))

    raise ValueError(
        f"Unknown z_alt method '{method}'. Choose from: 'context_pair', 'same_weekday_3w'."
    )
