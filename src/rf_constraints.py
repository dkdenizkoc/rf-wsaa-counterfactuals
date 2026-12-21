"""Random Forest topology extraction and Parmentier & Vidal (2021) MILP builder."""

from __future__ import annotations

from dataclasses import dataclass, field

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from sklearn.ensemble import RandomForestRegressor


@dataclass(frozen=True)
class FeatureSchema:
    """Maps 2D model matrix X columns to logical feature types and metadata.

    Attributes:
        n_model_features: Total number of columns in the flattened sklearn matrix X.
        numerical_cols: Column indices treated as continuous/numerical (P_N).
        binary_cols: Column indices treated as binary {0, 1} (P_B).
        categorical_groups: Maps logical group name to list of one-hot column indices (P_C).
        bounds: Domain (L_p, U_p) per numerical column index.
        col_names: Logical feature name per model column index (optional).
        sigma: Positive scale factor per logical feature name (defaults to 1.0).
        immutable_features: Set of logical feature names locked in Regimes 2-3.
        penalty_weights: Hierarchical penalty weights lambda_p per logical feature name.
    """

    n_model_features: int
    numerical_cols: tuple[int, ...] = ()
    binary_cols: tuple[int, ...] = ()
    categorical_groups: dict[str, tuple[int, ...]] = field(default_factory=dict)
    bounds: dict[int, tuple[float, float]] = field(default_factory=dict)
    col_names: dict[int, str] = field(default_factory=dict)
    sigma: dict[str, float] = field(default_factory=dict)
    immutable_features: frozenset[str] = frozenset()
    penalty_weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        num = tuple(int(c) for c in self.numerical_cols)
        bin_ = tuple(int(c) for c in self.binary_cols)
        cats = {str(k): tuple(int(c) for c in v) for k, v in self.categorical_groups.items()}
        object.__setattr__(self, "numerical_cols", num)
        object.__setattr__(self, "binary_cols", bin_)
        object.__setattr__(self, "categorical_groups", cats)

        seen: list[int] = list(num) + list(bin_)
        for cols in cats.values():
            if len(cols) < 2:
                raise ValueError("Each categorical one-hot group must contain at least 2 columns.")
            seen.extend(cols)
        if len(set(seen)) != len(seen):
            raise ValueError("Feature columns cannot overlap across numerical/binary/categorical.")
        if set(seen) != set(range(self.n_model_features)):
            raise ValueError(
                f"Schema columns {sorted(seen)} must partition range({self.n_model_features})."
            )

        resolved_names = dict(self.col_names)
        for c in num + bin_:
            resolved_names.setdefault(c, f"x_{c}")
        for g_name, cols in cats.items():
            for idx, c in enumerate(cols):
                resolved_names.setdefault(c, f"{g_name}__{idx}")
        object.__setattr__(self, "col_names", resolved_names)

        for name, val in self.sigma.items():
            if val <= 0:
                raise ValueError(f"Scale factor sigma[{name!r}] must be > 0 (got {val}).")

    @classmethod
    def from_all_numerical(
        cls,
        X_train: np.ndarray,
        names: list[str] | None = None,
        bounds: dict[int, tuple[float, float]] | None = None,
        sigma: dict[str, float] | None = None,
        immutable_features: set[str] | None = None,
        penalty_weights: dict[str, float] | None = None,
    ) -> "FeatureSchema":
        """Convenience constructor when every column of X_train is numerical."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError("X_train must be 2D.")
        n_features = int(X_arr.shape[1])
        col_names = {c: (names[c] if names is not None else f"x_{c}") for c in range(n_features)}
        resolved_bounds = dict(bounds) if bounds is not None else {}
        for c in range(n_features):
            if c not in resolved_bounds:
                lo = float(np.min(X_arr[:, c]))
                hi = float(np.max(X_arr[:, c]))
                pad = max(1.0, 0.25 * (hi - lo))
                resolved_bounds[c] = (lo - pad, hi + pad)

        return cls(
            n_model_features=n_features,
            numerical_cols=tuple(range(n_features)),
            bounds=resolved_bounds,
            col_names=col_names,
            sigma=dict(sigma) if sigma is not None else {},
            immutable_features=frozenset(immutable_features or ()),
            penalty_weights=dict(penalty_weights) if penalty_weights is not None else {},
        )

    def logical_name_for_col(self, col: int) -> str:
        """Return logical feature name owning model column index `col`."""
        for g_name, cols in self.categorical_groups.items():
            if col in cols:
                return g_name
        return self.col_names[col]

    def scale_for(self, logical_name: str) -> float:
        """Return scaling factor sigma_p (default 1.0)."""
        return float(self.sigma.get(logical_name, 1.0))

    def penalty_for(self, logical_name: str, penalties: dict[str, float] | None) -> float:
        """Return objective penalty weight lambda_p (default 1.0)."""
        if penalties is not None and logical_name in penalties:
            return float(penalties[logical_name])
        if logical_name in self.penalty_weights:
            return float(self.penalty_weights[logical_name])
        return 1.0


@dataclass(frozen=True)
class TreeStructure:
    """Extracted single regression tree topology and sparse leaf weights."""

    tree_idx: int
    n_nodes: int
    internal_nodes: tuple[int, ...]
    leaf_nodes: tuple[int, ...]
    children_left: np.ndarray
    children_right: np.ndarray
    features: np.ndarray
    thresholds: np.ndarray
    depth_by_node: np.ndarray
    internal_by_depth: dict[int, tuple[int, ...]]
    leaf_samples: dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class ExtractedForest:
    """Extracted Random Forest ensemble ready for fast lookup and MILP construction."""

    sklearn_rf: RandomForestRegressor
    schema: FeatureSchema
    n_train: int
    n_trees: int
    trees: tuple[TreeStructure, ...]
    num_thresholds: dict[int, np.ndarray]  # sorted s_p^1..s_p^{k_p} per numerical col
    num_split_nodes: dict[tuple[int, int, int], list[int]]  # (t, p, r_1based) -> [v]
    bin_split_nodes: dict[tuple[int, int], list[int]]  # (t, p) -> [v]
    cat_split_nodes: dict[tuple[int, int], list[int]]  # (t, col_q) -> [v]
    sample_leaf_links: tuple[list[tuple[int, int, float]], ...]  # i -> [(t, v, S_{t,v,i})]


def extract_forest(
    rf: RandomForestRegressor,
    X_train: np.ndarray,
    schema: FeatureSchema,
) -> ExtractedForest:
    """Parse fitted sklearn RandomForestRegressor into an ExtractedForest."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != schema.n_model_features:
        raise ValueError(f"Expected X_train shape (n, {schema.n_model_features}), got {X_arr.shape}.")
    if not hasattr(rf, "estimators_"):
        raise ValueError("RandomForestRegressor must be fitted before extraction.")

    n_train = int(X_arr.shape[0])
    n_trees = len(rf.estimators_)
    leaf_assignments = rf.apply(X_arr)  # (n_train, n_trees)

    num_set = set(schema.numerical_cols)
    bin_set = set(schema.binary_cols)
    cat_cols_set = {c for cols in schema.categorical_groups.values() for c in cols}

    trees: list[TreeStructure] = []
    raw_num_thresholds: dict[int, list[float]] = {p: [] for p in schema.numerical_cols}
    bin_split_nodes: dict[tuple[int, int], list[int]] = {}
    cat_split_nodes: dict[tuple[int, int], list[int]] = {}
    sample_leaf_links: list[list[tuple[int, int, float]]] = [[] for _ in range(n_train)]

    for t_idx, est in enumerate(rf.estimators_):
        tree = est.tree_
        n_nodes = int(tree.node_count)
        ch_l = tree.children_left
        ch_r = tree.children_right
        feats = tree.feature
        thrs = tree.threshold

        depths = np.zeros(n_nodes, dtype=np.int64)
        internal_nodes: list[int] = []
        leaf_nodes: list[int] = []
        internal_by_depth_mut: dict[int, list[int]] = {}

        # BFS guarantees depth order and handles depth-0 trees cleanly.
        stack = [0]
        while stack:
            v = stack.pop()
            if ch_l[v] == -1:
                leaf_nodes.append(v)
            else:
                internal_nodes.append(v)
                d = int(depths[v])
                internal_by_depth_mut.setdefault(d, []).append(v)
                depths[ch_l[v]] = d + 1
                depths[ch_r[v]] = d + 1
                stack.append(int(ch_r[v]))
                stack.append(int(ch_l[v]))

                f_col = int(feats[v])
                thr_val = float(thrs[v])
                if f_col in num_set:
                    raw_num_thresholds[f_col].append(thr_val)
                elif f_col in bin_set:
                    if not (0.0 <= thr_val < 1.0):
                        raise ValueError(
                            f"Binary col {f_col} has unexpected split threshold {thr_val}."
                        )
                    bin_split_nodes.setdefault((t_idx, f_col), []).append(v)
                elif f_col in cat_cols_set:
                    if not (0.0 <= thr_val < 1.0):
                        raise ValueError(
                            f"One-hot col {f_col} has unexpected split threshold {thr_val}."
                        )
                    cat_split_nodes.setdefault((t_idx, f_col), []).append(v)
                else:
                    raise ValueError(f"Unknown split feature index {f_col}.")

        # Build sparse leaf weights S_{t,v,i} = 1 / |L_t(v)| (Eq. 17).
        leaf_samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        tree_col = leaf_assignments[:, t_idx]
        for v in leaf_nodes:
            idx = np.flatnonzero(tree_col == v)
            if len(idx) == 0:
                leaf_samples[v] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
                continue
            w_val = 1.0 / float(len(idx))
            weights = np.full(len(idx), w_val, dtype=np.float64)
            leaf_samples[v] = (idx, weights)
            for i in idx:
                sample_leaf_links[int(i)].append((t_idx, int(v), w_val))

        trees.append(
            TreeStructure(
                tree_idx=t_idx,
                n_nodes=n_nodes,
                internal_nodes=tuple(internal_nodes),
                leaf_nodes=tuple(leaf_nodes),
                children_left=ch_l.copy(),
                children_right=ch_r.copy(),
                features=feats.copy(),
                thresholds=thrs.copy(),
                depth_by_node=depths,
                internal_by_depth={d: tuple(vs) for d, vs in internal_by_depth_mut.items()},
                leaf_samples=leaf_samples,
            )
        )

    # Deduplicate sorted split thresholds s_p^1 < ... < s_p^{k_p} and map split nodes.
    num_thresholds: dict[int, np.ndarray] = {}
    thr_lookup: dict[tuple[int, float], int] = {}
    for p in schema.numerical_cols:
        arr = np.unique(np.asarray(raw_num_thresholds[p], dtype=np.float64))
        num_thresholds[p] = arr
        for idx0, val in enumerate(arr):
            thr_lookup[(p, float(val))] = idx0 + 1  # 1-based r in {1..k_p}

    num_split_nodes: dict[tuple[int, int, int], list[int]] = {}
    for ts in trees:
        for v in ts.internal_nodes:
            p = int(ts.features[v])
            if p in num_set:
                r = thr_lookup[(p, float(ts.thresholds[v]))]
                num_split_nodes.setdefault((ts.tree_idx, p, r), []).append(v)

    return ExtractedForest(
        sklearn_rf=rf,
        schema=schema,
        n_train=n_train,
        n_trees=n_trees,
        trees=tuple(trees),
        num_thresholds=num_thresholds,
        num_split_nodes=num_split_nodes,
        bin_split_nodes=bin_split_nodes,
        cat_split_nodes=cat_split_nodes,
        sample_leaf_links=tuple(sample_leaf_links),
    )


def aggregate_leaf_weights(forest: ExtractedForest, leaf_ids: np.ndarray | dict[int, int] | list[int]) -> np.ndarray:
    """Aggregate sample weights w_i = (1/T) sum_t S_{t, leaf_t, i} for one leaf per tree (Eq. 3, 17)."""
    weights = np.zeros(forest.n_train, dtype=np.float64)
    inv_T = 1.0 / float(forest.n_trees)
    for t_idx, ts in enumerate(forest.trees):
        v = int(leaf_ids[t_idx])
        samples, s_weights = ts.leaf_samples[v]
        if len(samples) > 0:
            weights[samples] += inv_T * s_weights
    return weights


def compute_rf_weights(forest: ExtractedForest, X_query: np.ndarray) -> np.ndarray:
    """Compute adaptive RF-wSAA sample weights w^{RF}(x) directly via leaf lookup (Eq. 3)."""
    X_arr = np.asarray(X_query, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[None, :]
    if X_arr.ndim != 2 or X_arr.shape[1] != forest.schema.n_model_features:
        raise ValueError(
            f"Expected X_query shape (m, {forest.schema.n_model_features}), got {X_arr.shape}."
        )

    m = int(X_arr.shape[0])
    leaf_ids = forest.sklearn_rf.apply(X_arr)  # (m, T)
    return np.vstack([aggregate_leaf_weights(forest, leaf_ids[row]) for row in range(m)])


def _split_margin_eps(s_left: float, s_right: float, base_eps: float, side: str) -> float:
    """Ensure float64 MILP point clears sklearn float32 rounding and solver feasibility tolerance"""
    width = s_right - s_left
    if width <= 0.0:
        raise ValueError(f"Threshold interval must have positive width: [{s_left}, {s_right}].")
    if side == "right":
        f32_next = float(np.nextafter(np.float32(s_left), np.float32(np.inf)))
        min_delta = max(0.0, f32_next - s_left)
    elif side == "left":
        f32_thr = np.float32(s_right)
        f32_safe = float(np.nextafter(f32_thr, np.float32(-np.inf)) if float(f32_thr) > s_right else f32_thr)
        min_delta = max(0.0, s_right - f32_safe)
    else:
        raise ValueError(f"Unknown split side: {side!r}")
    eps_f32 = (2.0 * min_delta) / width if min_delta > 0.0 else 0.0
    return min(0.25, max(base_eps, eps_f32))


class RFMILPBuilder:
    """Adds Parmentier & Vidal (2021) RF routing, feature, and distance blocks to Gurobi."""

    def __init__(self, forest: ExtractedForest, model: gp.Model, eps_split: float = 1e-5) -> None:
        self.forest = forest
        self.schema = forest.schema
        self.model = model
        self.eps_split = float(eps_split)

        self.phi: dict[tuple[int, int], gp.Var] = {}
        self.lam: dict[tuple[int, int], gp.Var] = {}
        self.w: dict[int, gp.Var] = {}
        self.mu: dict[tuple[int, int], gp.Var] = {}
        self.x_c: dict[int, gp.Var] = {}
        self.nu: dict[tuple[str, int], gp.Var] = {}
        self.s_grid: dict[int, np.ndarray] = {}
        self._split_margin_constrs: dict[tuple[int, int], list[gp.Constr]] = {}
        self._built = False

    def build_base_rf(self, x_cur: np.ndarray | None = None) -> None:
        """Build feasible set F_RF implementing Eq. (11)-(26)."""
        if self._built:
            raise RuntimeError("RFMILPBuilder.build_base_rf() has already been called.")

        x_cur_arr = None
        if x_cur is not None:
            x_cur_arr = np.asarray(x_cur, dtype=np.float64)
            if x_cur_arr.shape != (self.schema.n_model_features,):
                raise ValueError(
                    f"Expected x_cur shape ({self.schema.n_model_features},), got {x_cur_arr.shape}."
                )

        m = self.model
        T = self.forest.n_trees

        # Tree flow and depth branching constraints: Eq. (11)-(16).
        for ts in self.forest.trees:
            t = ts.tree_idx
            for v in range(ts.n_nodes):
                self.phi[t, v] = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"phi_{t}_{v}")
            # Disable unpopulated leaves (empty training support cannot form wSAA weights).
            for v in ts.leaf_nodes:
                if len(ts.leaf_samples[v][0]) == 0:
                    m.addConstr(self.phi[t, v] == 0.0, name=f"rf_empty_{t}_{v}")
            # Eq. (11): root flow = 1.
            m.addConstr(self.phi[t, 0] == 1.0, name=f"rf_root_{t}")

            # Eq. (12): flow conservation at internal nodes.
            for v in ts.internal_nodes:
                l_v = int(ts.children_left[v])
                r_v = int(ts.children_right[v])
                m.addConstr(self.phi[t, v] == self.phi[t, l_v] + self.phi[t, r_v], name=f"rf_flow_{t}_{v}")

            # Eq. (13)-(14), (16): depth-level branching binaries forcing phi integrality.
            for ell, nodes in ts.internal_by_depth.items():
                lam_tl = m.addVar(vtype=GRB.BINARY, name=f"lam_{t}_{ell}")
                self.lam[t, ell] = lam_tl
                m.addConstr(
                    gp.quicksum(self.phi[t, int(ts.children_left[v])] for v in nodes) <= lam_tl,
                    name=f"rf_left_{t}_{ell}",
                )
                m.addConstr(
                    gp.quicksum(self.phi[t, int(ts.children_right[v])] for v in nodes) <= 1.0 - lam_tl,
                    name=f"rf_right_{t}_{ell}",
                )

        # Sample weights w_i coupled linearly to leaf indicators: Eq. (17).
        inv_T = 1.0 / float(T)
        for i in range(self.forest.n_train):
            w_i = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"w_{i}")
            self.w[i] = w_i
            links = self.forest.sample_leaf_links[i]
            if links:
                m.addConstr(
                    w_i == inv_T * gp.quicksum(s_val * self.phi[t, v] for t, v, s_val in links),
                    name=f"rf_w_{i}",
                )
            else:
                m.addConstr(w_i == 0.0, name=f"rf_w_{i}")

        # Numerical feature order-simplex variables and split coupling: Eq. (19)-(23).
        for p in self.schema.numerical_cols:
            thrs = self.forest.num_thresholds[p]
            lo, hi = self.schema.bounds.get(p, (-1e3, 1e3))
            if x_cur_arr is not None:
                lo = min(lo, float(x_cur_arr[p]))
                hi = max(hi, float(x_cur_arr[p]))
            if len(thrs) > 0:
                span = max(1.0, float(thrs[-1] - thrs[0]))
                if lo >= float(thrs[0]):
                    lo = float(thrs[0]) - 0.1 * span
                if hi <= float(thrs[-1]):
                    hi = float(thrs[-1]) + 0.1 * span
            elif hi <= lo:
                hi = lo + 1.0

            grid = np.concatenate(([lo], thrs, [hi]))
            self.s_grid[p] = grid
            k_p = len(thrs)

            for r in range(k_p + 1):
                self.mu[p, r] = m.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"mu_{p}_{r}")

            # Eq. (19): monotonicity mu_p^{r-1} >= mu_p^r.
            for r in range(1, k_p + 1):
                m.addConstr(self.mu[p, r - 1] >= self.mu[p, r], name=f"num_mono_{p}_{r}")

            # Eq. (20)-(22): couple interval fill to left/right branch flows.
            # Guard left branch against float64->float32 rounding and solver feasibility tol.
            for r in range(1, k_p + 1):
                eps_left = _split_margin_eps(float(grid[r - 1]), float(grid[r]), self.eps_split, "left")
                eps_right = _split_margin_eps(float(grid[r]), float(grid[r + 1]), self.eps_split, "right")
                for ts in self.forest.trees:
                    t = ts.tree_idx
                    for v in self.forest.num_split_nodes.get((t, p, r), ()):
                        l_v = int(ts.children_left[v])
                        r_v = int(ts.children_right[v])
                        m.addConstr(self.mu[p, r] <= 1.0 - self.phi[t, l_v], name=f"num_L1_{p}_{t}_{v}")
                        c_l2 = m.addConstr(
                            self.mu[p, r - 1] <= 1.0 - eps_left * self.phi[t, l_v],
                            name=f"num_L2_{p}_{t}_{v}",
                        )
                        m.addConstr(self.mu[p, r - 1] >= self.phi[t, r_v], name=f"num_R1_{p}_{t}_{v}")
                        c_r2 = m.addConstr(
                            self.mu[p, r] >= eps_right * self.phi[t, r_v],
                            name=f"num_R2_{p}_{t}_{v}",
                        )
                        self._split_margin_constrs.setdefault((p, r), []).extend([c_l2, c_r2])

            # Eq. (23): reconstruct continuous feature x_p^c.
            xc_var = m.addVar(lb=lo, ub=hi, vtype=GRB.CONTINUOUS, name=f"xc_{p}")
            self.x_c[p] = xc_var
            m.addConstr(
                xc_var
                == lo
                + gp.quicksum(
                    float(grid[r + 1] - grid[r]) * self.mu[p, r] for r in range(k_p + 1)
                ),
                name=f"num_recon_{p}",
            )

        # Binary feature splits: Eq. (24).
        for p in self.schema.binary_cols:
            xb = m.addVar(vtype=GRB.BINARY, name=f"xc_{p}")
            self.x_c[p] = xb
            for ts in self.forest.trees:
                t = ts.tree_idx
                for v in self.forest.bin_split_nodes.get((t, p), ()):
                    l_v = int(ts.children_left[v])
                    r_v = int(ts.children_right[v])
                    m.addConstr(xb <= 1.0 - self.phi[t, l_v], name=f"bin_L_{p}_{t}_{v}")
                    m.addConstr(xb >= self.phi[t, r_v], name=f"bin_R_{p}_{t}_{v}")

        # Categorical one-hot variables and splits: Eq. (26).
        for g_name, cols in self.schema.categorical_groups.items():
            group_vars: list[gp.Var] = []
            for q_col in cols:
                vq = m.addVar(vtype=GRB.BINARY, name=f"nu_{g_name}_{q_col}")
                self.nu[g_name, q_col] = vq
                self.x_c[q_col] = vq
                group_vars.append(vq)
                for ts in self.forest.trees:
                    t = ts.tree_idx
                    for v in self.forest.cat_split_nodes.get((t, q_col), ()):
                        l_v = int(ts.children_left[v])
                        r_v = int(ts.children_right[v])
                        m.addConstr(vq <= 1.0 - self.phi[t, l_v], name=f"cat_L_{q_col}_{t}_{v}")
                        m.addConstr(vq >= self.phi[t, r_v], name=f"cat_R_{q_col}_{t}_{v}")
            m.addConstr(gp.quicksum(group_vars) == 1.0, name=f"cat_simplex_{g_name}")

        self._built = True

    def add_distance_objective(
        self,
        x_cur: np.ndarray,
        penalties: dict[str, float] | None = None,
    ) -> gp.LinExpr:
        """Build and set scaled mixed-type l1 distance objective (Eq. 27 / Regime 4)."""
        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        terms: list[gp.LinExpr | gp.Var] = []
        m = self.model

        # Numerical and binary features: split |x_p^c - x_p^{n+1}| via eta^+ - eta^-.
        for p in self.schema.numerical_cols + self.schema.binary_cols:
            name = self.schema.logical_name_for_col(p)
            weight = self.schema.penalty_for(name, penalties) / self.schema.scale_for(name)
            eta_p = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"eta_p_{p}")
            eta_m = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"eta_m_{p}")
            m.addConstr(eta_p - eta_m == self.x_c[p] - float(x_cur_arr[p]), name=f"dist_split_{p}")
            terms.append(weight * (eta_p + eta_m))

        # Categorical groups: since nu_{p,q} in {0,1} and sum_q nu_{p,q} = 1,
        # 0.5 * sum_q |nu_{p,q} - nu_{p,q}^{n+1}| simplifies exactly to 1 - nu_{p, q_cur}.
        for g_name, cols in self.schema.categorical_groups.items():
            weight = self.schema.penalty_for(g_name, penalties) / self.schema.scale_for(g_name)
            active_cols = [c for c in cols if x_cur_arr[c] > 0.5]
            if len(active_cols) != 1:
                raise ValueError(
                    f"Categorical group {g_name!r} in x_cur must be exact one-hot (got {x_cur_arr[list(cols)]})."
                )
            q_cur = active_cols[0]
            terms.append(weight * (1.0 - self.nu[g_name, q_cur]))

        obj_expr = gp.quicksum(terms)
        m.setObjective(obj_expr, GRB.MINIMIZE)
        return obj_expr

    def fix_immutable_features(self, x_cur: np.ndarray) -> None:
        """Lock all features in schema.immutable_features to x_cur (Regimes 2-3)."""
        x_cur_arr = np.asarray(x_cur, dtype=np.float64)
        removed_margins = False
        for p in self.schema.numerical_cols:
            if self.schema.logical_name_for_col(p) in self.schema.immutable_features:
                x_val = float(x_cur_arr[p])
                self.model.addConstr(self.x_c[p] == x_val, name=f"lock_{p}")
                # Align split routing directly with sklearn float32 evaluation so exact
                # threshold hits do not trigger false infeasibility from margin bands.
                grid = self.s_grid.get(p)
                if grid is not None and len(grid) > 2:
                    x_f32 = float(np.float32(x_val))
                    for r in range(1, len(grid) - 1):
                        for c in self._split_margin_constrs.pop((p, r), ()):
                            self.model.remove(c)
                            removed_margins = True
                        thr = float(grid[r])
                        goes_left = x_f32 <= thr
                        for ts in self.forest.trees:
                            t = ts.tree_idx
                            for v in self.forest.num_split_nodes.get((t, p, r), ()):
                                child = int(ts.children_right[v] if goes_left else ts.children_left[v])
                                self.model.addConstr(
                                    self.phi[t, child] == 0.0,
                                    name=f"lock_branch_{p}_{t}_{v}",
                                )
        if removed_margins:
            self.model.update()
        for p in self.schema.binary_cols:
            if self.schema.logical_name_for_col(p) in self.schema.immutable_features:
                val = 1.0 if x_cur_arr[p] > 0.5 else 0.0
                self.model.addConstr(self.x_c[p] == val, name=f"lock_{p}")
        for g_name, cols in self.schema.categorical_groups.items():
            if g_name in self.schema.immutable_features:
                for q_col in cols:
                    val = 1.0 if x_cur_arr[q_col] > 0.5 else 0.0
                    self.model.addConstr(self.nu[g_name, q_col] == val, name=f"lock_{g_name}_{q_col}")

    def extract_solution(self) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
        """Extract solved (x_cf, w_cf, leaf_by_tree) from an optimal/feasible Gurobi model."""
        x_cf = np.array([float(self.x_c[c].X) for c in range(self.schema.n_model_features)], dtype=np.float64)
        leaf_by_tree = {
            ts.tree_idx: int(max(ts.leaf_nodes, key=lambda v: float(self.phi[ts.tree_idx, v].X)))
            for ts in self.forest.trees
        }
        w_cf = aggregate_leaf_weights(self.forest, leaf_by_tree)
        return x_cf, w_cf, leaf_by_tree
