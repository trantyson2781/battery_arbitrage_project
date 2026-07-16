"""CAISO data acquisition, timezone normalization, and on-disk caching.

Timezone policy (this is the single source of truth for it):

`gridstatus` returns ``Time`` as ``datetime64[ns, US/Pacific]`` -- already
tz-aware -- from both ``get_lmp`` and ``get_fuel_mix``. Two consequences:

1. ``tz_convert("UTC")`` is the correct normalization. Calling
   ``tz_localize("US/Pacific")`` on this data raises TypeError, because you
   cannot localize a series that is already localized.
2. Timestamps are stored in UTC so that arithmetic and joins are unambiguous
   across DST. Calendar features (hour-of-day, day-of-week) must still be
   derived in *market local* time -- see `features.py` -- because the diurnal
   demand and solar cycle follows local clock time, not UTC.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MARKET_TZ = "US/Pacific"
DEFAULT_NODE = "TH_NP15_GEN-APND"
DEFAULT_MARKET = "REAL_TIME_5_MIN"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = REPO_ROOT / "data"

# The three windows this study evaluates. July 2023 is the training month the
# original notebook used; the other two are out-of-sample months in different
# volatility regimes (December is a materially calmer market than July).
WINDOWS: dict[str, tuple[str, str]] = {
    "jul_2023": ("2023-07-01", "2023-08-01"),
    "jul_2024": ("2024-07-01", "2024-08-01"),
    "dec_2024": ("2024-12-01", "2025-01-01"),
}


def to_utc(times: pd.Series) -> pd.Series:
    """Normalize a timestamp series to UTC, tz-aware.

    Accepts either tz-aware input (converted) or tz-naive input (assumed to be
    market-local, then converted). Handles both so callers never have to guess
    which one gridstatus handed them -- guessing wrong is what silently
    misaligned solar against price in the original notebooks.
    """
    if not pd.api.types.is_datetime64_any_dtype(times):
        raise TypeError(f"expected datetime series, got {times.dtype}")

    if times.dt.tz is None:
        # Naive input: interpret as market-local. `ambiguous`/`nonexistent`
        # must be handled explicitly or DST transitions raise.
        localized = times.dt.tz_localize(
            MARKET_TZ, ambiguous="infer", nonexistent="shift_forward"
        )
        return localized.dt.tz_convert("UTC")

    return times.dt.tz_convert("UTC")


def _resample_hourly(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Average 5-minute samples into hourly bars, indexed on UTC."""
    out = df.set_index("Time")[value_cols].resample("1h").mean()
    return out.reset_index()


def build_hourly(prices: pd.DataFrame, fuel: pd.DataFrame) -> pd.DataFrame:
    """Merge LMP and solar into a single hourly frame.

    Each source is resampled to hourly *independently* before joining. The
    original notebooks inner-joined at 5-minute granularity and then resampled,
    which meant a single missing 5-minute sample on either side silently
    dropped the interval entirely. Resampling first lets a missing sample
    degrade one hourly mean instead, and an outer join then makes any genuine
    gap visible as NaN rather than as a quietly shorter frame.
    """
    prices = prices.copy()
    fuel = fuel.copy()
    prices["Time"] = to_utc(prices["Time"])
    fuel["Time"] = to_utc(fuel["Time"])

    price_hourly = _resample_hourly(prices, ["LMP"])
    solar_hourly = _resample_hourly(fuel, ["Solar"])

    merged = pd.merge(price_hourly, solar_hourly, on="Time", how="outer").sort_values("Time")

    missing = merged[["LMP", "Solar"]].isna().sum()
    if missing.any():
        logger.warning(
            "hourly frame has gaps after join: %s",
            {k: int(v) for k, v in missing.items() if v},
        )
    return merged.reset_index(drop=True)


def _expected_hours(start: str, end: str) -> int:
    """Wall-clock hours between two market-local dates, DST included.

    Computed in local time then converted, so a spring-forward month yields 743
    and a fall-back month 745 -- which is the whole point of asserting on it.
    """
    start_utc = pd.Timestamp(start, tz=MARKET_TZ).tz_convert("UTC")
    end_utc = pd.Timestamp(end, tz=MARKET_TZ).tz_convert("UTC")
    return int((end_utc - start_utc).total_seconds() // 3600)


def fetch_hourly(
    start: str,
    end: str,
    node: str = DEFAULT_NODE,
    market: str = DEFAULT_MARKET,
) -> pd.DataFrame:
    """Fetch LMP + fuel mix from CAISO and return a merged hourly frame."""
    import gridstatus as gs  # imported lazily: only the cache-miss path needs network

    iso = gs.CAISO()
    logger.info("fetching CAISO LMP %s..%s node=%s", start, end, node)
    try:
        prices = iso.get_lmp(start=start, end=end, market=market, locations=[node])
        fuel = iso.get_fuel_mix(start=start, end=end)
    except Exception as exc:
        raise RuntimeError(
            f"CAISO fetch failed for {start}..{end}. The OASIS API is rate-limited "
            f"and intermittently unavailable; the committed cache under {DEFAULT_CACHE_DIR} "
            f"exists so that normal use never needs this path."
        ) from exc

    if "Solar" not in fuel.columns:
        raise ValueError(f"fuel mix missing 'Solar' column; got {list(fuel.columns)}")

    hourly = build_hourly(prices, fuel)

    expected = _expected_hours(start, end)
    if len(hourly) != expected:
        logger.warning("expected %d hourly rows for %s..%s, got %d", expected, start, end, len(hourly))
    return hourly


def load_hourly(
    start: str,
    end: str,
    node: str = DEFAULT_NODE,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the hourly LMP+solar frame, reading the committed cache first.

    The cache is what makes this repo reproducible offline: the CAISO OASIS API
    is slow (~30 sequential CSV fetches per month) and intermittently down, so
    the parquet is committed and the network path is only for refreshing it.
    """
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    cache_path = cache_dir / f"hourly_{node}_{start}_{end}.parquet"

    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        df["Time"] = to_utc(df["Time"])
        return df

    hourly = fetch_hourly(start=start, end=end, node=node)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(cache_path, index=False)
    logger.info("cached %d rows -> %s", len(hourly), cache_path)
    return hourly
