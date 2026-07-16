import pandas as pd
import pytest

from battery_arbitrage.features import (
    FEATURE_COLUMNS,
    build_features,
    chronological_split,
)


def _frame(hours=72, tz="UTC"):
    times = pd.date_range("2023-07-01", periods=hours, freq="1h", tz=tz)
    return pd.DataFrame(
        {
            "Time": times,
            "LMP": range(hours),  # value == index, so lag alignment is checkable by eye
            "Solar": [h * 10 for h in range(hours)],
        }
    )


def test_lags_align_to_the_correct_row():
    """LMP[t] == t by construction, so price_lag_24h[t] must equal t-24. An
    off-by-one here would silently hand the model tomorrow's price."""
    out = build_features(_frame())

    assert (out["price_lag_1h"] == out["LMP"] - 1).all()
    assert (out["price_lag_24h"] == out["LMP"] - 24).all()
    assert (out["solar_lag_1h"] == (out["LMP"] - 1) * 10).all()


def test_rows_without_full_lag_history_are_dropped():
    out = build_features(_frame(hours=72))
    # The first 24 rows cannot have a 24h lag.
    assert len(out) == 72 - 24
    assert out[FEATURE_COLUMNS].notna().all().all()


def test_calendar_features_use_market_local_time_not_utc():
    """The original took .dt.hour off a UTC index, so `hour` meant a different
    local time in July than in December. Midnight UTC is 17:00 the previous day
    in Pacific summer -- if `hour` comes back 0 here, the bug is back."""
    out = build_features(_frame())

    first_utc_midnight = out[out["Time"].dt.hour == 0].iloc[0]
    assert first_utc_midnight["hour"] == 17  # 00:00 UTC == 17:00 PDT


def test_naive_timestamps_rejected():
    with pytest.raises(ValueError, match="tz-aware"):
        build_features(_frame(tz=None))


def test_missing_columns_rejected():
    df = _frame().drop(columns=["Solar"])
    with pytest.raises(ValueError, match="Solar"):
        build_features(df)


def test_chronological_split_preserves_order_and_has_no_overlap():
    out = build_features(_frame(hours=200))
    train, test = chronological_split(out, train_frac=0.8)

    assert len(train) + len(test) == len(out)
    assert train["Time"].max() < test["Time"].min()


@pytest.mark.parametrize("frac", [0, 1, -0.5, 1.5])
def test_invalid_split_fraction_rejected(frac):
    with pytest.raises(ValueError):
        chronological_split(build_features(_frame()), train_frac=frac)
