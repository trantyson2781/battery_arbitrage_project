"""Fetch and cache the CAISO windows this study uses.

Run once (needs network); afterwards everything reads the committed parquet:

    python scripts/build_cache.py
"""

import logging

from battery_arbitrage.data import WINDOWS, load_hourly

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

for name, (start, end) in WINDOWS.items():
    df = load_hourly(start, end, refresh=True)
    nan_lmp = int(df["LMP"].isna().sum())
    nan_solar = int(df["Solar"].isna().sum())
    print(
        f"{name:10} {start}..{end}  rows={len(df):4d}  "
        f"NaN(LMP)={nan_lmp} NaN(Solar)={nan_solar}  "
        f"LMP[{df['LMP'].min():.1f}, {df['LMP'].max():.1f}]"
    )
