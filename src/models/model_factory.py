from __future__ import annotations

from dataclasses import dataclass

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from models.reproducibility import RANDOM_STATE


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: object
    param_grid: dict[str, list[object]]


def logistic_regression_spec(
    class_weight: str | None = "balanced", random_state: int = RANDOM_STATE
) -> ModelSpec:
    estimator = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        class_weight=class_weight,
        solver="liblinear",
    )
    return ModelSpec(
        name="logistic_regression",
        estimator=estimator,
        param_grid={
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__solver": ["liblinear"],
        },
    )


def random_forest_spec(
    class_weight: str | None = "balanced", random_state: int = RANDOM_STATE
) -> ModelSpec:
    estimator = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        n_jobs=1,
        class_weight=class_weight,
    )
    return ModelSpec(
        name="random_forest",
        estimator=estimator,
        param_grid={
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [None, 5, 10],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
        },
    )


def gradient_boosting_spec(
    class_weight: str | None = "balanced", random_state: int = RANDOM_STATE
) -> ModelSpec:
    estimator = HistGradientBoostingClassifier(
        random_state=random_state,
        early_stopping=False,
        class_weight=class_weight,
    )
    return ModelSpec(
        name="hist_gradient_boosting",
        estimator=estimator,
        param_grid={
            "classifier__max_iter": [50, 100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_leaf_nodes": [15, 31],
            "classifier__l2_regularization": [0.0, 1.0],
        },
    )


def dummy_baseline_spec(random_state: int = RANDOM_STATE) -> ModelSpec:
    estimator = DummyClassifier(strategy="most_frequent", random_state=random_state)
    return ModelSpec(
        name="dummy_most_frequent",
        estimator=estimator,
        param_grid={},
    )


def default_model_specs(
    class_weight: str | None = "balanced",
    random_state: int = RANDOM_STATE,
    include_baseline: bool = True,
    include_gradient_boosting: bool = True,
) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    if include_baseline:
        specs.append(dummy_baseline_spec(random_state=random_state))

    specs.extend(
        [
            logistic_regression_spec(class_weight=class_weight, random_state=random_state),
            random_forest_spec(class_weight=class_weight, random_state=random_state),
        ]
    )

    if include_gradient_boosting:
        specs.append(gradient_boosting_spec(class_weight=class_weight, random_state=random_state))

    return specs
