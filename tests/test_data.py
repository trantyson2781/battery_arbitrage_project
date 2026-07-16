"""Timezone and join tests.

These cover the bug that was silently corrupting the 2024 results: the original
merged solar against price after inconsistent timezone handling, and an inner
join turned the misalignment into 716 rows where 744 were expected -- 28 hours
vanishing with no error raised.
"""

import pandas as pd
import pytest

from battery_arbitrage.data import _expected_hours, build_hourly, to_utc


def _five_min(start, periods, tz="US/Pacific"):
    return pd.date_range(start, periods=periods, freq="5min", tz=tz)


def test_to_utc_converts_aware_input():
    """gridstatus returns datetime64[ns, US/Pacific] -- already localized."""
    times = pd.Series(_five_min("2023-07-01", 3))
    out = to_utc(times)
    assert str(out.dt.tz) == "UTC"
    assert out.iloc[0] == pd.Timestamp("2023-07-01 07:00", tz="UTC")  # PDT = UTC-7


def test_to_utc_localizes_naive_input_as_market_time():
    times = pd.Series(pd.date_range("2023-07-01", periods=3, freq="5min"))
    out = to_utc(times)
    assert str(out.dt.tz) == "UTC"
    assert out.iloc[0] == pd.Timestamp("2023-07-01 07:00", tz="UTC")


def test_to_utc_is_idempotent():
    """Re-normalizing must not shift the data. The original applied
    tz_localize to already-localized data, which is what broke."""
    times = pd.Series(_five_min("2023-07-01", 3))
    once = to_utc(times)
    twice = to_utc(once)
    pd.testing.assert_series_equal(once, twice)


def test_to_utc_rejects_non_datetime():
    with pytest.raises(TypeError):
        to_utc(pd.Series([1, 2, 3]))


def test_build_hourly_keeps_every_hour():
    """The regression test for the 716-vs-744 loss."""
    times = _five_min("2023-07-01", 12 * 24)  # exactly one day
    prices = pd.DataFrame({"Time": times, "LMP": 50.0})
    fuel = pd.DataFrame({"Time": times, "Solar": 1000.0})

    hourly = build_hourly(prices, fuel)

    assert len(hourly) == 24
    assert hourly[["LMP", "Solar"]].notna().all().all()


def test_build_hourly_averages_within_the_hour():
    times = _five_min("2023-07-01", 12)  # one hour of 5-min data
    prices = pd.DataFrame({"Time": times, "LMP": range(12)})
    fuel = pd.DataFrame({"Time": times, "Solar": 0.0})

    hourly = build_hourly(prices, fuel)

    assert len(hourly) == 1
    assert hourly["LMP"].iloc[0] == pytest.approx(5.5)  # mean(0..11)


def test_build_hourly_survives_a_missing_five_minute_sample():
    """Resampling before joining means one dropped 5-min sample degrades an
    hourly mean slightly, instead of deleting the hour. The original inner-
    joined at 5-min granularity, so any gap removed the interval outright."""
    times = _five_min("2023-07-01", 12 * 24)
    prices = pd.DataFrame({"Time": times, "LMP": 50.0})
    fuel = pd.DataFrame({"Time": times, "Solar": 1000.0}).drop(index=3)  # lose one sample

    hourly = build_hourly(prices, fuel)

    assert len(hourly) == 24  # still every hour
    assert hourly["Solar"].notna().all()


@pytest.mark.parametrize(
    "start, end, expected, why",
    [
        ("2023-07-01", "2023-08-01", 744, "31-day month, no DST transition"),
        ("2024-12-01", "2025-01-01", 744, "31-day month, no DST transition"),
        ("2024-03-01", "2024-04-01", 743, "spring forward: an hour does not exist"),
        ("2024-11-01", "2024-12-01", 721, "fall back: an hour happens twice"),
    ],
)
def test_expected_hours_accounts_for_dst(start, end, expected, why):
    """A month is not always 24*days hours. Asserting a hardcoded 744 would
    fail every March and November for reasons that look like data corruption."""
    assert _expected_hours(start, end) == expected, why
