# Counterfactual Explanations for RF-wSAA Multi-Item Newsvendor

Implementation and preliminary computational results for TUM Advanced Seminar `MGT001536` (Operations Research and AI, Topic 6), building on Forel, Parmentier & Vidal (ICML 2023).

## Environment Setup

Python 3.12 with an active Gurobi license (`gurobipy==13.0.3`):

```bash
pip install -r requirements.txt
```

## Run Unit Tests

```bash
python -m unittest discover -s tests -q
```

All 14 tests verify Newsvendor strong duality (`M1` vs. `M2`), exact Random Forest MILP leaf routing against `scikit-learn`, immutable feature locking, Algorithm 1 vs. dual-coupling parity (`M4` vs. `M5`), `find_z_alt` policies, `M6`/`M7` extensions, and metric helpers.

## Project Structure

- `src/` — Reusable pure building blocks:
  - `newsvendor.py` — Primal/dual multi-item budget-constrained newsvendor (`M1`/`M2`), `PrimalNewsvendorWorkspace`, cost deltas, and `find_z_alt()` (`"context_pair"` and `"same_weekday_3w"`).
  - `rf_constraints.py` — `FeatureSchema`, `extract_forest`, and `RFMILPBuilder` (order-simplex numerical, binary, and one-hot categorical routing + exact-threshold `float32` immutable locking).
  - `counterfactuals.py` — `CounterfactualSolver` for `M3`–`M10` (Relative, Algorithm 1 Absolute, Dual Coupling validator, Predictor-Level, Min-Regret `rho_min`, Bounded-Regret, Hard-Lock, and Penalized Soft-Lock).
  - `retail_data.py` — Pure ETL for Corporación Favorita Store 44 (`load_favorita_panel` with configurable `val_frac` and `shuffle`). The cached panel (`data/cache_store44_2016-01-01.csv`, 137 KB) is included so notebooks run without downloading the 117 MB `data/train.csv`.
  - `metrics.py` — Scaled L1 distance, modified-feature sparsity, independent validity verification, k-NN OOS kernel weights, and contiguous block bootstrap.
- `notebooks/` — Single-purpose, runnable experiments (ordered `1_`–`6_`):
  1. `1_syn1_validation.ipynb` — 8-sample showcase (`M3` vs. `M4` vs. `M5`), duality check, infeasible target tests, and 6-seed dual-coupling parity.
  2. `2_table2_validation.ipynb` — Synthetic scaling benchmark aligned to Forel et al. (2023) Table 2 (`RUN_BENCHMARK = True`; ~13 min).
  3. `3_wsaa_vs_saa.ipynb` — Store 44 out-of-sample `RF-wSAA` vs. `SAA` validation (`8.55%` cost reduction across 171 chronological validation days).
  4. `4_rq1_decision_vs_predictor.ipynb` — `RQ1`: decision-level (`M3`/`M4`) vs. predictor-level (`M6`, symmetric `j_inc`/`j_dec`) with optimality gaps and costs.
  5. `5_rq2_stability.ipynb` — `RQ2`: 18-scenario `M4` sensitivity analysis (RF seeds, `n_trees`, `max_depth`, `min_samples_leaf`, and block bootstrap) with `M3` fallback check and OOS validity (`RUN_EXPERIMENT = False` loads saved CSVs; set `True` to re-run in ~5 min).
  6. `6_rq3_actionability.ipynb` — `RQ3`: 20-pair hard vs. soft actionability (`R1` unrestricted, `R2` hard lock, `R3` relative `rho_min` and multiplier relaxations, `R4` penalized, and `M4` open vs. hard-lock).
- `tests/` — 14 automated unit tests (`test_newsvendor_duality.py`, `test_rf_milp_routing.py`, `test_alg1_vs_dual.py`, `test_rq_extensions.py`, `test_retail_pipeline.py`).
- `formulation/mathematical_model.{tex,pdf}` — Unified mathematical reference covering `M1`–`M10` plus planned extensions `M11` (multi-RF product clustering) and `M12` (absolute min-regret and $\epsilon$-optimal absolute CF).
- `results/` — Saved CSV outputs for every notebook.

## Data Source

Pre-built `cache_store44_2016-01-01.csv`, `holidays_events.csv`, `oil.csv`, and `stores.csv` are included, so all notebooks run out of the box. Only if you wish to regenerate `data/cache_store44_2016-01-01.csv` from scratch, download `train.csv` from the [Kaggle Store Sales competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and place it inside `data/`.
