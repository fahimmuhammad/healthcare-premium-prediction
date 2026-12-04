"""Candidate models, the two-segment model and prediction intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .features import YOUNG_MAX_AGE

SEED = 42


def make_model(name: str, params: dict[str, Any] | None = None):
    p = dict(params or {})
    if name == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p.get("alpha", 1.0)))
    if name == "random_forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **p)
    if name == "xgboost":
        return XGBRegressor(random_state=SEED, n_jobs=4, tree_method="hist", **p)
    if name == "lightgbm":
        return LGBMRegressor(random_state=SEED, n_jobs=4, verbose=-1, **p)
    if name == "gbm_median":
        # Gradient boosting with absolute-error loss predicts the conditional
        # median, which is robust to the few unusually high premiums.
        defaults = {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05}
        return GradientBoostingRegressor(loss="absolute_error", random_state=SEED, **{**defaults, **p})
    if name == "lightgbm_median":
        defaults = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 8, "min_child_samples": 5}
        return LGBMRegressor(objective="l1", random_state=SEED, verbose=-1, n_jobs=4, **{**defaults, **p})
    raise ValueError(name)


class SegmentedRegressor(BaseEstimator, RegressorMixin):
    """One model for customers aged <= `cut`, another for everyone older."""

    def __init__(self, young_model=None, rest_model=None, cut: int = YOUNG_MAX_AGE):
        self.young_model = young_model
        self.rest_model = rest_model
        self.cut = cut

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y)
        young = (X["Age"] <= self.cut).to_numpy()
        self.young_model_ = clone(self.young_model).fit(X[young], y[young])
        self.rest_model_ = clone(self.rest_model).fit(X[~young], y[~young])
        return self

    def segment(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X["Age"] <= self.cut, "young", "rest")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        young = (X["Age"] <= self.cut).to_numpy()
        out = np.empty(len(X))
        if young.any():
            out[young] = self.young_model_.predict(X[young])
        if (~young).any():
            out[~young] = self.rest_model_.predict(X[~young])
        return out


def interval_quantiles(
    y_true: np.ndarray, y_pred: np.ndarray, segments: np.ndarray, coverage: float = 0.9
) -> dict[str, float]:
    """Split-conformal style: the `coverage` quantile of absolute % error per segment,
    computed on out-of-fold predictions. Interval = prediction × (1 ± q)."""
    rel = np.abs(y_pred - y_true) / y_true
    out = {}
    for seg in np.unique(segments):
        r = np.sort(rel[segments == seg])
        n = len(r)
        k = min(n - 1, int(np.ceil((n + 1) * coverage)) - 1)
        out[str(seg)] = float(r[k])
    return out
