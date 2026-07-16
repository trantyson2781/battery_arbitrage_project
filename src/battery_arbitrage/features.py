"""Feature construction for the price forecast.

Every feature here must be knowable at decision time. That constraint is the
whole point of this module, and it is where the original notebook leaked:

- ``Solar`` at hour *t* was used to predict LMP at hour *t*. Actual solar output
  for the current hour is not known when the hour begins. It is lagged here.
  A production desk would substitute a day-ahead solar *forecast*; using the
  realized value is a look-ahead.
- Calendar features are derived in **market-local** time, not UTC. Timestamps
  are stored in UTC (see `data.py`), but the diurnal price cycle follows the
  local clock. Taking ``.dt.hour`` off a UTC index -- as the original did --
  makes ``hour`` mean 17:00 local in July and 16:00 local in December, so a
  model trained in one month misreads the feature in the other.
"""

from __future__ import annotations

import pandas as pd

from .data import MARKET_TZ

TARGET = "LMP"
FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "price_lag_1h",
    "price_lag_24h",
    "solar_lag_1h",
    "solar_lag_24h",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add causal features to an hourly frame; drop rows lacking full history.

    Expects columns ``Time`` (UTC, tz-aware), ``LMP``, ``Solar``.
    """
    missing = {"Time", "LMP", "Solar"} - set(df.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if df["Time"].dt.tz is None:
        raise ValueError("Time must be tz-aware UTC; see data.to_utc")

    out = df.sort_values("Time").reset_index(drop=True).copy()

    local = out["Time"].dt.tz_convert(MARKET_TZ)
    out["hour"] = local.dt.hour
    out["day_of_week"] = local.dt.dayofweek

    out["price_lag_1h"] = out[TARGET].shift(1)
    out["price_lag_24h"] = out[TARGET].shift(24)
    out["solar_lag_1h"] = out["Solar"].shift(1)
    out["solar_lag_24h"] = out["Solar"].shift(24)

    return out.dropna(subset=FEATURE_COLUMNS + [TARGET]).reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time, never at random -- a random split on a time series leaks
    future information into training via neighbouring rows."""
    if not 0 < train_frac < 1:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    split_at = int(len(df) * train_frac)
    return df.iloc[:split_at].copy(), df.iloc[split_at:].copy()
