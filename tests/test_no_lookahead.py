"""Causality tests.

These are the highest-value tests in the suite. The original's headline profit
came from a strategy that could see the future, and nothing in the code said
so -- it looked like an ordinary groupby. A test is the only thing that makes
that class of bug unable to come back quietly.

The technique: perturb the future, assert the past does not move. A strategy
that reads future prices will change its early decisions when late prices
change; a causal one cannot.
"""

import numpy as np
import pandas as pd
import pytest

from battery_arbitrage.strategies import (
    threshold_decisions,
    trailing_quantile_thresholds,
)


@pytest.fixture
def prices():
    rng = np.random.default_rng(0)
    # 14 days of hourly prices with a diurnal shape
    hours = np.arange(14 * 24)
    diurnal = 40 + 25 * np.sin((hours % 24) / 24 * 2 * np.pi - 1.5)
    return pd.Series(diurnal + rng.normal(0, 5, len(hours)))


def test_thresholds_ignore_future_prices(prices):
    cutoff = 10 * 24

    perturbed = prices.copy()
    perturbed.iloc[cutoff:] *= 100  # a violent, unmissable change to the future

    base = trailing_quantile_thresholds(prices)
    after = trailing_quantile_thresholds(perturbed)

    pd.testing.assert_frame_equal(base.iloc[:cutoff], after.iloc[:cutoff])


def test_decisions_ignore_future_prices(prices):
    cutoff = 10 * 24

    perturbed = prices.copy()
    perturbed.iloc[cutoff:] *= 100

    base = threshold_decisions(prices, trailing_quantile_thresholds(prices))
    after = threshold_decisions(perturbed, trailing_quantile_thresholds(perturbed))

    assert base[:cutoff] == after[:cutoff]


def test_threshold_window_excludes_the_current_price(prices):
    """`closed="left"` is load-bearing: without it, the price being judged is
    inside the window that produces the threshold judging it."""
    thresholds = trailing_quantile_thresholds(prices, lookback_hours=48)

    # Reconstruct row 100's threshold by hand from strictly-prior prices only.
    expected_buy = prices.iloc[100 - 48 : 100].quantile(0.20)
    assert thresholds["buy_threshold"].iloc[100] == pytest.approx(expected_buy)


def test_original_groupby_approach_is_detectably_leaky(prices):
    """Characterization test: demonstrates the bug this module replaced.

    Reproduces the original's daily-groupby thresholds and shows they fail the
    same perturbation check the causal version passes. Kept so the difference
    is executable rather than a claim in a comment.

    The perturbation starts at *midday*, not at a day boundary. That detail is
    the whole test: the leak is confined within each calendar day, so a
    perturbation aligned to midnight leaves every prior day's threshold intact
    and the bug stays invisible. Only a mid-day change reveals that the morning
    is reading the afternoon.
    """
    times = pd.date_range("2023-07-01", periods=len(prices), freq="1h", tz="UTC")
    df = pd.DataFrame({"Time": times, "LMP": prices.to_numpy()})

    def leaky_thresholds(frame):
        groups = frame.groupby(frame["Time"].dt.date)["LMP"]
        return groups.transform(lambda x: x.quantile(0.20))

    day_start = 10 * 24
    midday = day_start + 12

    perturbed = df.copy()
    perturbed.loc[midday:, "LMP"] *= 100

    base = leaky_thresholds(df)
    after = leaky_thresholds(perturbed)

    morning = slice(day_start, midday)
    assert not base.iloc[morning].equals(after.iloc[morning]), (
        "the leaky thresholds should have changed in the morning of the perturbed "
        "day -- if they did not, the characterization no longer reproduces the bug"
    )

    # And the causal version, given the identical perturbation, does not budge.
    causal_base = trailing_quantile_thresholds(prices)
    causal_after = trailing_quantile_thresholds(perturbed["LMP"])
    pd.testing.assert_frame_equal(causal_base.iloc[morning], causal_after.iloc[morning])
