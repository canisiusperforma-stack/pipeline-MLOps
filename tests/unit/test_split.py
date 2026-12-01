from __future__ import annotations

import pandas as pd
import pytest

from data.schema import CLEAN_TARGET_COLUMN
from data.split import stratified_train_validation_test_split


def make_df(n=100):
    df = pd.DataFrame(
        {
            "customerID": [f"C{i}" for i in range(n)],
            "x": list(range(n)),
            CLEAN_TARGET_COLUMN: [i % 4 == 0 for i in range(n)],
        }
    )
    df[CLEAN_TARGET_COLUMN] = df[CLEAN_TARGET_COLUMN].astype(int)
    return df


def test_split_sizes_and_no_loss():
    df = make_df(100)
    splits = stratified_train_validation_test_split(df, random_state=42)
    assert len(splits.train) + len(splits.validation) + len(splits.test) == len(df)
    assert len(splits.validation) == 15
    assert len(splits.test) == 15
    assert len(splits.train) == 70


def test_split_is_reproducible():
    df = make_df(100)
    a = stratified_train_validation_test_split(df, random_state=42)
    b = stratified_train_validation_test_split(df, random_state=42)
    assert a.train.equals(b.train)
    assert a.validation.equals(b.validation)
    assert a.test.equals(b.test)


def test_split_is_stratified():
    df = make_df(100)
    splits = stratified_train_validation_test_split(df, random_state=42)
    assert splits.train[CLEAN_TARGET_COLUMN].mean() == pytest.approx(0.25, abs=0.05)
    assert splits.validation[CLEAN_TARGET_COLUMN].mean() == pytest.approx(0.25, abs=0.05)
    assert splits.test[CLEAN_TARGET_COLUMN].mean() == pytest.approx(0.25, abs=0.05)
