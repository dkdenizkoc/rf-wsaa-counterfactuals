"""Corporacion Favorita retail ETL (data loading and feature matrices only)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FAMILIES: tuple[str, ...] = (
    "BREAD/BAKERY",
    "DAIRY",
    "DELI",
    "EGGS",
    "MEATS",
    "POULTRY",
)


@dataclass(frozen=True)
class RetailPanel:
    """Processed chronological retail splits and column metadata (no RF or Newsvendor objects)."""

    store_nbr: int
    families: tuple[str, ...]
    dates_train: pd.DatetimeIndex
    dates_val: pd.DatetimeIndex
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    col_names: dict[int, str]
    numerical_cols: tuple[int, ...]
    binary_cols: tuple[int, ...]
    categorical_groups: dict[str, tuple[int, ...]]
    actionable_features: tuple[str, ...]
    immutable_features: tuple[str, ...]


def _load_or_cache_store_panel(
    data_dir: Path,
    store_nbr: int,
    families: tuple[str, ...],
    start_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load filtered store panel (using lightweight cache if present)."""
    cache_path = data_dir / f"cache_store{store_nbr}_{start_date}.csv"
    if cache_path.exists():
        sub = pd.read_csv(cache_path, parse_dates=["date"])
    else:
        raw_path = data_dir / "train.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing Favorita train.csv in {data_dir}")
        chunks = []
        fam_set = set(families)
        for chunk in pd.read_csv(raw_path, parse_dates=["date"], chunksize=250_000):
            filt = chunk[
                (chunk["store_nbr"] == store_nbr)
                & (chunk["date"] >= start_date)
                & (chunk["family"].isin(fam_set))
            ]
            if not filt.empty:
                chunks.append(filt)
        sub = pd.concat(chunks, ignore_index=True)
        sub.to_csv(cache_path, index=False)

    oil = pd.read_csv(data_dir / "oil.csv", parse_dates=["date"]).sort_values("date")
    hol = pd.read_csv(data_dir / "holidays_events.csv", parse_dates=["date"])
    return sub, oil, hol


def load_favorita_panel(
    data_dir: str | Path,
    store_nbr: int = 44,
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    start_date: str = "2016-01-01",
    val_frac: float = 0.29,
    shuffle: bool = False,
    seed: int = 42,
) -> RetailPanel:
    """Build lag-free Favorita feature matrices with chronological or shuffled split."""
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}.")
    data_path = Path(data_dir)
    sub, oil, hol = _load_or_cache_store_panel(data_path, store_nbr, families, start_date)

    piv_y = sub.pivot(index="date", columns="family", values="sales")[list(families)]
    piv_p = sub.pivot(index="date", columns="family", values="onpromotion")[list(families)]

    # Remove store-closed days where all target families record zero sales.
    open_mask = (piv_y > 0).all(axis=1)
    piv_y = piv_y.loc[open_mask].sort_index()
    piv_p = piv_p.loc[open_mask].sort_index()
    dates = pd.DatetimeIndex(piv_y.index)

    # Identify active National or Quito non-transferred holidays (excluding Work Days).
    hol_valid = hol[
        (hol["transferred"] == False)  # noqa: E712
        & (hol["type"] != "Work Day")
        & ((hol["locale"] == "National") | (hol["locale_name"] == "Quito"))
    ]
    hol_dates = set(hol_valid["date"])

    cal = pd.DataFrame({"date": dates}).merge(oil, on="date", how="left")
    cal["dcoilwtico"] = cal["dcoilwtico"].ffill().bfill()

    dow = dates.dayofweek
    dow_oh = np.eye(7, dtype=np.float64)[dow]
    is_hol = np.array([1.0 if dt in hol_dates else 0.0 for dt in dates], dtype=np.float64)
    is_payday = np.array(
        [1.0 if (dt.day == 15 or dt.is_month_end) else 0.0 for dt in dates], dtype=np.float64
    )
    is_weekend = np.array([1.0 if d0 >= 5 else 0.0 for d0 in dow], dtype=np.float64)

    X = np.column_stack(
        [
            piv_p.to_numpy(dtype=np.float64),
            is_hol,
            is_payday,
            is_weekend,
            cal["dcoilwtico"].to_numpy(dtype=np.float64),
            dow_oh,
        ]
    )
    Y = piv_y.to_numpy(dtype=np.float64)

    n_total = len(dates)
    n_train = int(round((1.0 - val_frac) * n_total))
    if shuffle:
        perm = np.random.default_rng(seed).permutation(n_total)
        train_idx, val_idx = perm[:n_train], perm[n_train:]
    else:
        train_idx = np.arange(n_train)
        val_idx = np.arange(n_train, n_total)
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    dates_train, dates_val = dates[train_idx], dates[val_idx]

    n_fam = len(families)
    promo_names = [f"promo_{f.lower().replace('/', '_').replace(' ', '_')}" for f in families]
    oil_col = n_fam + 3
    dow_start = n_fam + 4

    col_names: dict[int, str] = {}
    for idx, pname in enumerate(promo_names):
        col_names[idx] = pname
    col_names[n_fam] = "is_holiday"
    col_names[n_fam + 1] = "is_payday"
    col_names[n_fam + 2] = "is_weekend"
    col_names[oil_col] = "oil_price"
    dow_labels = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
    for offset, d_lbl in enumerate(dow_labels):
        col_names[dow_start + offset] = f"dow__{d_lbl}"

    return RetailPanel(
        store_nbr=store_nbr,
        families=families,
        dates_train=dates_train,
        dates_val=dates_val,
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        col_names=col_names,
        numerical_cols=tuple(list(range(n_fam)) + [oil_col]),
        binary_cols=(n_fam, n_fam + 1, n_fam + 2),
        categorical_groups={"dow": tuple(range(dow_start, dow_start + 7))},
        actionable_features=tuple(promo_names),
        immutable_features=("is_holiday", "is_payday", "is_weekend", "oil_price", "dow"),
    )
