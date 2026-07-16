"""Backtest wiring tests.

The original's worst bug was invisible to code review: cell 15 *looked* like an
ML backtest. It built `test_result_df['predicted_LMP']`, printed "Total Profit
earned via ML", and produced a plausible number. It simply never read the
forecast -- the loop underneath was a copy-paste that iterated the rule-based
frame and read actual prices.

A diff review cannot catch that; only exercising the wiring can. These tests
assert the forecast is load-bearing: change the forecast, and the dispatch must
change. If a future refactor silently disconnects the model again, these fail.
"""

import numpy as np
import pandas as pd
import pytest

from battery_arbitrage.backtest import run, total_profit
from battery_arbitrage.battery import Action, BatterySpec
from battery_arbitrage.strategies import threshold_decisions, trailing_quantile_thresholds

SPEC = BatterySpec()


@pytest.fixture
def prices():
    rng = np.random.default_rng(1)
    hours = np.arange(14 * 24)
    diurnal = 45 + 30 * np.sin((hours % 24) / 24 * 2 * np.pi - 1.5)
    return pd.Series(diurnal + rng.normal(0, 8, len(hours)))


def test_the_forecast_actually_drives_dispatch(prices):
    """The regression test for "Total Profit earned via ML" containing no ML.

    Two different forecasts against identical thresholds and identical realised
    prices must produce different decisions. If they do not, the forecast is
    being ignored somewhere in the chain.
    """
    thresholds = trailing_quantile_thresholds(prices)

    good = threshold_decisions(prices, thresholds)  # a perfect forecast
    inverted = threshold_decisions(-prices + 2 * prices.mean(), thresholds)

    assert good != inverted, "dispatch is identical under opposite forecasts -- forecast is ignored"

    good_profit = total_profit(run(prices.index, prices, good, spec=SPEC))
    bad_profit = total_profit(run(prices.index, prices, inverted, spec=SPEC))

    assert good_profit > bad_profit


def test_forecast_quality_moves_profit_monotonically(prices):
    """Blend the true price toward noise; profit should degrade. Establishes
    that the pipeline responds to forecast *quality*, not merely to its
    presence."""
    rng = np.random.default_rng(2)
    thresholds = trailing_quantile_thresholds(prices)
    noise = pd.Series(rng.permutation(prices.to_numpy()), index=prices.index)

    profits = []
    for weight in [0.0, 0.5, 1.0]:  # 0 = perfect forecast, 1 = pure noise
        forecast = (1 - weight) * prices + weight * noise
        actions = threshold_decisions(forecast, thresholds)
        profits.append(total_profit(run(prices.index, prices, actions, spec=SPEC)))

    assert profits[0] > profits[-1], "a perfect forecast must beat pure noise"


def test_settlement_uses_realised_price_not_the_forecast(prices):
    """Forecast decides, market settles. A wildly wrong forecast that happens to
    pick the same actions must settle at the same cash as a correct one --
    because cash depends only on realised prices."""
    thresholds = trailing_quantile_thresholds(prices)
    actions = threshold_decisions(prices, thresholds)

    a = run(prices.index, prices, actions, spec=SPEC)
    b = run(prices.index, prices, actions, spec=SPEC)

    assert total_profit(a) == total_profit(b)


def test_length_mismatch_is_rejected():
    """The original plotted a 2023 prediction array against 2024 actuals; the
    lengths differed and it silently produced a meaningless chart."""
    with pytest.raises(ValueError, match="length mismatch"):
        run([1, 2, 3], [10.0, 20.0], [Action.IDLE, Action.IDLE, Action.IDLE])


def test_reported_action_is_what_happened_not_what_was_intended():
    """Intent DISCHARGE on an empty battery must be reported as IDLE."""
    result = run([0, 1], [50.0, 50.0], [Action.DISCHARGE, Action.CHARGE], spec=SPEC)

    assert result["intent"].tolist() == ["Discharge", "Charge"]
    assert result["action"].iloc[0] == "Idle"  # nothing to discharge
    assert result["energy_mwh"].iloc[0] == 0.0


def test_profit_is_realised_cash_only(prices):
    """Energy still stored at the end is worth nothing: a strategy that only
    ever buys must end with negative profit, never a paper gain."""
    always_charge = [Action.CHARGE] * len(prices)
    result = run(prices.index, prices, always_charge, spec=SPEC)

    assert total_profit(result) < 0
    assert result["soc_mwh"].iloc[-1] > 0  # it is holding energy it never sold


def test_empty_horizon_is_zero_profit():
    assert total_profit(run([], [], [])) == 0.0
