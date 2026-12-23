"""Grouped dish-level k-fold helpers.

Splits in `ml/data_manifest/splits.csv` already keep `a`/`b` same-batch dishes
together through `batch_group` (D-027, D-042). These helpers refuse a fold table
that would leak a batch group across folds.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT

DEFAULT_SPLITS = PROJECT_ROOT / "data_manifest" / "splits.csv"


def load_splits(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DEFAULT_SPLITS
    df = pd.read_csv(path)
    df["dish_id"] = df["dish_id"].astype(str)
    if "batch_group" not in df.columns:
        df["batch_group"] = df["dish_id"]
    df["batch_group"] = df["batch_group"].astype(str)
    if "cv_fold" not in df.columns:
        raise ValueError(f"{path} is missing cv_fold")
    df["cv_fold"] = pd.to_numeric(df["cv_fold"], errors="coerce").astype("Int64")
    if "excluded" in df.columns:
        df = df[pd.to_numeric(df["excluded"], errors="coerce").fillna(0).astype(int) == 0].copy()
    if "fixed_split" in df.columns:
        df = df[df["fixed_split"].astype(str).str.strip().str.lower() != "excluded"].copy()
    df = df[df["cv_fold"].notna()].copy()
    return df.reset_index(drop=True)


def assert_batch_groups_unsplit(df: pd.DataFrame, fold_col: str = "cv_fold") -> None:
    """Raise if any `batch_group` appears in more than one fold."""
    if df.empty:
        return
    leaked = df.groupby("batch_group")[fold_col].nunique(dropna=False)
    bad = leaked[leaked > 1]
    if len(bad):
        raise AssertionError(
            f"{len(bad)} batch groups appear in more than one {fold_col}: {bad.index[:5].tolist()}"
        )


def cv_fold_ids(df: pd.DataFrame) -> list[int]:
    folds = sorted(int(v) for v in df["cv_fold"].dropna().unique())
    if not folds:
        raise ValueError("no cv_fold values")
    return folds


def fold_dish_ids(df: pd.DataFrame, fold: int) -> tuple[list[str], list[str]]:
    """Return `(train_dish_ids, held_out_dish_ids)` for one CV fold."""
    assert_batch_groups_unsplit(df)
    held = df[df["cv_fold"] == int(fold)]
    train = df[df["cv_fold"] != int(fold)]
    held_ids = sorted(held["dish_id"].astype(str).unique())
    train_ids = sorted(train["dish_id"].astype(str).unique())
    overlap = set(held_ids) & set(train_ids)
    if overlap:
        raise AssertionError(f"dish leakage in fold {fold}: {sorted(overlap)[:5]}")
    held_groups = set(held["batch_group"].astype(str))
    train_groups = set(train["batch_group"].astype(str))
    leaked_groups = held_groups & train_groups
    if leaked_groups:
        raise AssertionError(f"batch_group leakage in fold {fold}: {sorted(leaked_groups)[:5]}")
    return train_ids, held_ids


def assign_manifest_cv_split(manifest: pd.DataFrame, splits: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Copy `manifest` and set `split` to train/test from `cv_fold` (held-out = test)."""
    train_ids, held_ids = fold_dish_ids(splits, fold)
    out = manifest.copy()
    out["dish_id"] = out["dish_id"].astype(str)
    split = []
    unknown = []
    held = set(held_ids)
    train = set(train_ids)
    for dish_id in out["dish_id"]:
        if dish_id in held:
            split.append("test")
        elif dish_id in train:
            split.append("train")
        else:
            unknown.append(dish_id)
            split.append("train")
    if unknown:
        raise ValueError(f"manifest dishes missing from splits.csv, e.g. {unknown[:5]}")
    out["split"] = split
    return out
