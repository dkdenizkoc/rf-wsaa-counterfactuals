"""Pure evaluation, validity, distance, and block-resampling helpers."""

from __future__ import annotations

import numpy as np

from .newsvendor import (
    NewsvendorInstance,
    PrimalNewsvendorWorkspace,
    compute_product_costs,
    compute_product_delta,
    solve_primal_newsvendor,
)
from .rf_constraints import FeatureSchema, ForestEnsemble, compute_ensemble_weights


def scaled_l1_distance(schema: FeatureSchema, x_a: np.ndarray, x_b: np.ndarray) -> float:
    """Compute feature-scaled mixed-type l1 distance."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    dist = 0.0
    for p in schema.numerical_cols + schema.binary_cols:
        name = schema.logical_name_for_col(p)
        dist += abs(float(xa[p] - xb[p])) / schema.scale_for(name)
    for g_name, cols in schema.categorical_groups.items():
        grp = sum(abs(float(xa[c] - xb[c])) for c in cols)
        dist += (0.5 * grp) / schema.scale_for(g_name)
    return float(dist)


def active_modified_features(
    schema: FeatureSchema,
    x_cur: np.ndarray,
    x_cf: np.ndarray,
    tol: float = 1e-4,
) -> frozenset[str]:
    """Return set of logical feature names modified beyond tolerance."""
    xc_cur = np.asarray(x_cur, dtype=np.float64)
    xc_cf = np.asarray(x_cf, dtype=np.float64)
    changed: set[str] = set()
    for p in schema.numerical_cols:
        name = schema.logical_name_for_col(p)
        if abs(float(xc_cf[p] - xc_cur[p])) / schema.scale_for(name) > tol:
            changed.add(name)
    for p in schema.binary_cols:
        if abs(float(xc_cf[p] - xc_cur[p])) > 0.5:
            changed.add(schema.logical_name_for_col(p))
    for g_name, cols in schema.categorical_groups.items():
        if sum(abs(float(xc_cf[c] - xc_cur[c])) for c in cols) > 0.5:
            changed.add(g_name)
    return frozenset(changed)


def verify_counterfactual_validity(
    ensemble: ForestEnsemble,
    inst: NewsvendorInstance,
    Y_train: np.ndarray,
    x_cf: np.ndarray,
    z_star: np.ndarray,
    z_alt: np.ndarray,
    tol: float = 1e-5,
    workspace: PrimalNewsvendorWorkspace | None = None,
) -> dict[str, float | bool]:
    """Re-evaluate ensemble RF weights and Newsvendor optimality independently at x_cf."""
    W_true = compute_ensemble_weights(ensemble, x_cf)
    delta_2d = compute_product_delta(inst, Y_train, z_alt, z_star)
    delta_cf = float(np.sum(W_true * delta_2d))

    if workspace is not None:
        opt_res = workspace.solve(W_true, extract_duals=False)
    else:
        opt_res = solve_primal_newsvendor(inst, Y_train, W_true)
    cost_alt = float(np.sum(W_true * compute_product_costs(inst, Y_train, z_alt)))
    abs_gap = float(cost_alt - opt_res.obj)
    return {
        "delta_cf_verified": delta_cf,
        "is_rel_valid": bool(delta_cf <= tol),
        "cost_alt": cost_alt,
        "opt_cost": float(opt_res.obj),
        "abs_opt_gap": abs_gap,
        "is_abs_valid": bool(abs_gap <= 1e-4),
    }


def compute_oos_kernel_weights(
    schema: FeatureSchema,
    X_val: np.ndarray,
    x_query: np.ndarray,
    k_neighbors: int = 20,
) -> np.ndarray:
    """Compute inverse-distance k-NN weights over held-out X_val for OOS validity check."""
    Xv = np.asarray(X_val, dtype=np.float64)
    dists = np.array(
        [scaled_l1_distance(schema, Xv[m], x_query) for m in range(len(Xv))], dtype=np.float64
    )
    k = min(k_neighbors, len(Xv))
    nn_idx = np.argpartition(dists, k - 1)[:k]
    nn_dists = dists[nn_idx]
    h_bw = max(float(np.median(nn_dists)), 1e-3)
    raw = np.exp(-nn_dists / h_bw)
    w_oos = np.zeros(len(Xv), dtype=np.float64)
    w_oos[nn_idx] = raw / float(np.sum(raw))
    return w_oos


def sample_contiguous_blocks(
    n_train: int,
    block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample circular/truncated contiguous block bootstrap indices of total length n_train."""
    if block_len <= 0:
        raise ValueError("block_len must be > 0.")
    max_start = max(1, n_train - block_len + 1)
    indices: list[int] = []
    while len(indices) < n_train:
        start = int(rng.integers(0, max_start))
        indices.extend(range(start, min(n_train, start + block_len)))
    return np.asarray(indices[:n_train], dtype=np.int64)
