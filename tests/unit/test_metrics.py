from __future__ import annotations

import numpy as np

from models.metrics import (
    choose_threshold_f1,
    compute_metrics,
    confusion_matrix_dict,
    predict_with_threshold,
)


def test_compute_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])
    y_score = np.array([0.1, 0.8, 0.9, 0.2])

    metrics = compute_metrics(y_true, y_pred, y_score, threshold=0.5)

    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert metrics["n_samples"] == 4


def test_confusion_matrix():
    cm = confusion_matrix_dict(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]))
    assert cm == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_predict_with_threshold():
    pred = predict_with_threshold(np.array([0.1, 0.5, 0.9]), 0.5)
    assert pred.tolist() == [0, 1, 1]


def test_choose_threshold_f1_returns_valid_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.6, 0.9])
    threshold = choose_threshold_f1(y_true, y_score)
    assert 0.0 <= threshold <= 1.0
