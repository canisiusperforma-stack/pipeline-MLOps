from __future__ import annotations

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier

from serving.config import ServingConfig
from serving.model_loader import ModelLoadingError, load_model


def test_local_model_loading_and_threshold(tmp_path):
    X = np.array([[0], [1], [0], [1]])
    y = np.array([0, 1, 0, 1])
    model = DummyClassifier(strategy="most_frequent").fit(X, y)

    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text('{"threshold": 0.42}', encoding="utf-8")

    config = ServingConfig(
        model_source="local",
        model_path=model_path,
        model_threshold_path=metadata_path,
        model_name="test-model",
    )

    loaded = load_model(config)
    assert loaded.pipeline is not None
    assert loaded.model_name == "test-model"
    assert loaded.model_source == "local"
    assert loaded.threshold == 0.42
    assert loaded.model_uri == str(model_path.resolve())


def test_missing_local_model_raises(tmp_path):
    config = ServingConfig(model_source="local", model_path=tmp_path / "missing.joblib")
    try:
        load_model(config)
    except ModelLoadingError:
        assert True
    else:
        raise AssertionError("ModelLoadingError attendu")
