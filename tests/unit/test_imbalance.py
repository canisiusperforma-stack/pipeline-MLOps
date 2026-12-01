from __future__ import annotations

import pandas as pd
import pytest

from features.imbalance import balanced_class_weights, class_distribution


def test_class_distribution():
    dist = class_distribution(pd.Series([0, 0, 0, 1]))
    assert dist.loc[dist["class"] == "0", "count"].iloc[0] == 3
    assert dist.loc[dist["class"] == "1", "count"].iloc[0] == 1


def test_balanced_class_weights_train_only():
    weights = balanced_class_weights(pd.Series([0, 0, 0, 1]))
    assert weights[0] == pytest.approx(2 / 3)
    assert weights[1] == pytest.approx(2.0)


def test_single_class_rejected():
    with pytest.raises(ValueError):
        balanced_class_weights(pd.Series([0, 0, 0]))
