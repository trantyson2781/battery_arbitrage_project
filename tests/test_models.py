import numpy as np
import pandas as pd
import pytest

from battery_arbitrage.features import build_features, chronological_split
from battery_arbitrage.models import (
    PersistenceBaseline,
    SeasonalNaiveBaseline,
    XGBoostForecaster,
)


@pytest.fixture
def data():
    hours = 400
    times = pd.date_range("2023-07-01", periods=hours, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    diurnal = 40 + 25 * np.sin((np.arange(hours) % 24) / 24 * 2 * np.pi)
    return build_features(
        pd.DataFrame(
            {
                "Time": times,
                "LMP": diurnal + rng.normal(0, 3, hours),
                "Solar": np.maximum(0, diurnal * 40),
            }
        )
    )


def test_persistence_predicts_the_previous_price(data):
    pred = PersistenceBaseline().fit(data).predict(data)
    np.testing.assert_array_equal(pred, data["price_lag_1h"].to_numpy())


def test_seasonal_naive_predicts_yesterdays_price(data):
    pred = SeasonalNaiveBaseline().fit(data).predict(data)
    np.testing.assert_array_equal(pred, data["price_lag_24h"].to_numpy())


def test_xgboost_is_reproducible(data):
    """The original was unseeded, so its reported MAE could not be reproduced
    from a rerun -- a problem for a number quoted in a README."""
    train, test = chronological_split(data)
    a = XGBoostForecaster().fit(train).predict(test)
    b = XGBoostForecaster().fit(train).predict(test)
    np.testing.assert_array_equal(a, b)


def test_xgboost_learns_something_on_a_learnable_signal(data):
    train, test = chronological_split(data)
    model = XGBoostForecaster().fit(train)
    error = np.mean(np.abs(model.predict(test) - test["LMP"].to_numpy()))
    # Must at least beat predicting the training mean.
    naive = np.mean(np.abs(test["LMP"].to_numpy() - train["LMP"].mean()))
    assert error < naive


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        XGBoostForecaster().predict(pd.DataFrame())


def test_feature_importance_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        XGBoostForecaster().feature_importance()


def test_feature_importance_covers_every_feature(data):
    model = XGBoostForecaster().fit(data)
    importance = model.feature_importance()
    assert set(importance["feature"]) == set(
        ["hour", "day_of_week", "price_lag_1h", "price_lag_24h", "solar_lag_1h", "solar_lag_24h"]
    )
    assert importance["importance"].sum() == pytest.approx(1.0, rel=1e-5)
