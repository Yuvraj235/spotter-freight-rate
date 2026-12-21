"""LightGBM on log(rate) with a Huber loss, so the ~1.4% corrupted rates in the
training data have little pull on the fit."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FINAL_FEATURES, build_features

PARAMS = dict(
    objective="huber", alpha=0.15,          # Huber threshold in log space (about +/-16%)
    learning_rate=0.03, n_estimators=1500,
    num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
    random_state=42, verbose=-1,
)


class RateModel:
    def __init__(self, features: list[str] = FINAL_FEATURES, params: dict | None = None):
        self.features = list(features)
        self.params = {**PARAMS, **(params or {})}

    def fit(self, frame: pd.DataFrame) -> "RateModel":
        X = build_features(frame, self.features)
        y = np.log(frame["posted_rate"].values)
        categorical = ["equipment_code"] if "equipment_code" in self.features else "auto"
        self.model_ = lgb.LGBMRegressor(**self.params).fit(X, y, categorical_feature=categorical)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model_.predict(build_features(frame, self.features)))

    def feature_importance(self) -> pd.Series:
        booster = self.model_.booster_
        gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
        return (gain / gain.sum()).sort_values(ascending=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.booster_.save_model(str(path))
