"""Tests for within-hospital and LOHO validation splitters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.validation import iter_loho_splits, iter_within_hospital_splits


def test_within_hospital_splits_disjoint_and_count() -> None:
    df = pd.DataFrame(
        {
            "age": np.arange(50),
            "target": [0, 1] * 25,
            "hospital": ["cleveland"] * 50,
        }
    )
    splits = list(iter_within_hospital_splits(df, n_splits=5, n_repeats=5, seed=42))
    assert len(splits) == 25
    for _, _, tr, te in splits:
        assert len(set(tr) & set(te)) == 0
        assert len(tr) + len(te) == 50


def test_loho_splits_strict_hospital_separation() -> None:
    df = pd.DataFrame(
        {
            "age": np.arange(12),
            "target": [0, 1] * 6,
            "hospital": ["cleveland"] * 3 + ["hungarian"] * 3 + ["switzerland"] * 3 + ["va"] * 3,
        }
    )
    splits = list(iter_loho_splits(df, sites=["cleveland", "hungarian", "switzerland", "va"]))
    assert len(splits) == 4
    for held_out, tr, te in splits:
        assert len(set(tr) & set(te)) == 0
        assert set(df.iloc[te]["hospital"].unique()) == {held_out}
        assert held_out not in set(df.iloc[tr]["hospital"].unique())
