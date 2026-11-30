from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit

from .features import build_features
from .metrics import regression_metrics


@dataclass
class TrainedModel:
    model: Any
    feature_names: list[str]
    metrics: dict[str, float]
    permutation_importance: list[dict[str, float]]


def train_models(train_frame: pd.DataFrame, test_frame: pd.DataFrame, seed: int = 42) -> TrainedModel:
    """Train baseline and final model with group-aware validation inside training data."""
    x_train_all = build_features(train_frame)
    x_test = build_features(test_frame)
    y_train_all = train_frame["rul"].to_numpy()
    y_test = test_frame["rul"].to_numpy()

    groups = train_frame["engine_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, valid_idx = next(splitter.split(x_train_all, y_train_all, groups=groups))

    x_train = x_train_all.iloc[train_idx]
    y_train = y_train_all[train_idx]
    x_valid = x_train_all.iloc[valid_idx]
    y_valid = y_train_all[valid_idx]

    baseline = LinearRegression()
    baseline.fit(x_train, y_train)
    _ = baseline.predict(x_valid)  # baseline kept as a reference during development

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.07,
        max_leaf_nodes=31,
        l2_regularization=0.5,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    _ = model.predict(x_valid)

    test_pred = model.predict(x_test)
    metrics = regression_metrics(y_test, test_pred)

    sample_size = min(len(x_test), 400)
    sample = x_test.iloc[:sample_size]
    sample_y = y_test[:sample_size]
    perm = permutation_importance(model, sample, sample_y, n_repeats=5, random_state=seed, scoring="neg_mean_absolute_error")
    importance = sorted(
        [
            {"feature": name, "importance": float(score)}
            for name, score in zip(x_test.columns, perm.importances_mean, strict=True)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:20]

    return TrainedModel(model=model, feature_names=x_test.columns.tolist(), metrics=metrics, permutation_importance=importance)


def save_model(bundle: TrainedModel, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": bundle.model,
            "feature_names": bundle.feature_names,
            "metrics": bundle.metrics,
            "permutation_importance": bundle.permutation_importance,
        },
        path,
    )


def load_model(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)
