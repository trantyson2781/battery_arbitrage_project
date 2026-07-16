"""Price forecasters: the XGBoost model and the baselines it must beat.

The original reported XGBoost's MAE ($6.61/MWh on July 2023) with nothing to
compare it against. On a series this autocorrelated that number is close to
meaningless on its own: "is this better than assuming the price stays where it
is?" is the first question a reviewer asks, and answering it requires the
baselines below.

Both baselines are one-liners on purpose. That is the point -- if a gradient
boosted ensemble cannot clear a one-liner by a meaningful margin, that is the
finding.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, TARGET

XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 5,
    "learning_rate": 0.1,
    "tree_method": "hist",
    "objective": "reg:squarederror",
    "random_state": 0,  # the original was unseeded, so its MAE was not reproducible
}


class PersistenceBaseline:
    """Tomorrow looks like right now: ``y_hat[t] = price[t-1]``.

    The naive forecast for a random walk, and the hardest baseline to beat on
    short-horizon price data.
    """

    name = "Persistence (t-1)"

    def fit(self, train: pd.DataFrame) -> "PersistenceBaseline":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test["price_lag_1h"].to_numpy()


class SeasonalNaiveBaseline:
    """Today looks like yesterday: ``y_hat[t] = price[t-24]``.

    Captures the diurnal shape that `hour` is supposed to encode, so it
    isolates how much of the model's skill is just "knowing what time it is".
    """

    name = "Seasonal naive (t-24)"

    def fit(self, train: pd.DataFrame) -> "SeasonalNaiveBaseline":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test["price_lag_24h"].to_numpy()


class XGBoostForecaster:
    """Gradient boosted trees over causal lag + calendar + lagged-solar features."""

    name = "XGBoost"

    def __init__(self, **params) -> None:
        self.params = {**XGB_PARAMS, **params}
        self.model = None

    def fit(self, train: pd.DataFrame) -> "XGBoostForecaster":
        import xgboost as xgb

        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(train[FEATURE_COLUMNS], train[TARGET])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        return self.model.predict(test[FEATURE_COLUMNS])

    def feature_importance(self) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("call fit() before feature_importance()")
        return pd.DataFrame(
            {"feature": FEATURE_COLUMNS, "importance": self.model.feature_importances_}
        ).sort_values("importance", ascending=False, ignore_index=True)
