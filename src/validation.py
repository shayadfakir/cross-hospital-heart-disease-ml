"""Validation splitters for Within-Hospital Repeated Stratified CV and LOHO."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold


def iter_within_hospital_splits(
    df_site: pd.DataFrame,
    target_col: str = "target",
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 42,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield (repeat_idx, fold_idx, train_idx, test_idx) for RepeatedStratifiedKFold."""
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=seed
    )
    y = df_site[target_col].to_numpy(dtype=int)
    for split_i, (train_idx, test_idx) in enumerate(rskf.split(df_site, y)):
        repeat_idx = split_i // n_splits
        fold_idx = split_i % n_splits
        yield repeat_idx, fold_idx, train_idx, test_idx


def iter_loho_splits(
    df: pd.DataFrame,
    site_col: str = "hospital",
    sites: list[str] | None = None,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield (held_out_hospital, train_idx, test_idx) for Leave-One-Hospital-Out."""
    if sites is None:
        logo = LeaveOneGroupOut()
        groups = df[site_col].to_numpy()
        for train_idx, test_idx in logo.split(df, groups=groups):
            held_out = str(df.iloc[test_idx[0]][site_col])
            yield held_out, train_idx, test_idx
    else:
        site_series = df[site_col].to_numpy()
        for held_out in sites:
            test_mask = site_series == held_out
            train_mask = ~test_mask
            yield held_out, np.where(train_mask)[0], np.where(test_mask)[0]
