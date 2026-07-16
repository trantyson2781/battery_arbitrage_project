import numpy as np
import pytest

from battery_arbitrage.evaluate import (
    economic_report,
    forecast_report,
    mae,
    normalized_mae,
    rmse,
    skill_score,
)


def test_mae_and_rmse():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([2.0, 2.0, 5.0])
    assert mae(actual, predicted) == pytest.approx(1.0)
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(5 / 3))


def test_skill_score_is_zero_when_matching_the_baseline():
    actual = np.array([1.0, 5.0, 3.0])
    baseline = np.array([2.0, 4.0, 4.0])
    assert skill_score(actual, baseline, baseline) == pytest.approx(0.0)


def test_skill_score_is_negative_when_worse_than_baseline():
    """This is not a hypothetical branch: XGBoost scores negative here against
    persistence on all three real windows."""
    actual = np.array([10.0, 10.0, 10.0])
    baseline = np.array([11.0, 11.0, 11.0])  # MAE 1
    worse = np.array([14.0, 14.0, 14.0])  # MAE 4
    assert skill_score(actual, worse, baseline) == pytest.approx(-3.0)


def test_skill_score_is_one_for_a_perfect_forecast():
    actual = np.array([1.0, 2.0, 3.0])
    baseline = np.array([2.0, 3.0, 4.0])
    assert skill_score(actual, actual, baseline) == pytest.approx(1.0)


def test_normalized_mae_makes_different_volatility_regimes_comparable():
    """The point of the metric: the same *relative* error in a calm month and a
    volatile one must score the same, even though raw MAE differs 10x."""
    rng = np.random.default_rng(0)
    calm = rng.normal(50, 10, 500)
    volatile = rng.normal(50, 100, 500)

    calm_norm = normalized_mae(calm, calm + 0.5 * (calm - 50))
    volatile_norm = normalized_mae(volatile, volatile + 0.5 * (volatile - 50))

    assert calm_norm == pytest.approx(volatile_norm, rel=0.05)


def test_normalized_mae_is_nan_for_a_constant_series():
    assert np.isnan(normalized_mae(np.full(10, 5.0), np.full(10, 6.0)))


def test_forecast_report_ranks_by_mae_and_names_the_baseline():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    report = forecast_report(
        actual,
        {"good": actual + 0.1, "bad": actual + 5.0, "base": actual + 1.0},
        baseline_name="base",
    )
    assert report["model"].tolist() == ["good", "base", "bad"]
    assert "Skill vs base" in report.columns


def test_forecast_report_rejects_unknown_baseline():
    with pytest.raises(KeyError):
        forecast_report(np.array([1.0]), {"a": np.array([1.0])}, baseline_name="nope")


def test_economic_report_expresses_profit_as_share_of_oracle():
    report = economic_report({"a": 50.0, "b": 25.0}, oracle_profit=100.0)
    assert report["% of oracle"].tolist() == [50.0, 25.0]
    assert report["strategy"].tolist() == ["a", "b"]  # sorted by profit desc


def test_economic_report_rejects_nonpositive_oracle():
    with pytest.raises(ValueError):
        economic_report({"a": 1.0}, oracle_profit=0.0)
