"""Produce the forecast-skill and economic-value tables for every window.

    python scripts/run_analysis.py
"""

from __future__ import annotations

import pandas as pd

from battery_arbitrage.backtest import run, total_profit
from battery_arbitrage.battery import BatterySpec
from battery_arbitrage.data import WINDOWS, load_hourly
from battery_arbitrage.evaluate import economic_report, forecast_report
from battery_arbitrage.features import TARGET, build_features, chronological_split
from battery_arbitrage.models import (
    PersistenceBaseline,
    SeasonalNaiveBaseline,
    XGBoostForecaster,
)
from battery_arbitrage.strategies import (
    threshold_decisions,
    trailing_quantile_thresholds,
)

pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
SPEC = BatterySpec()


def leaky_daily_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    """The original's look-ahead thresholds, kept only to quantify the damage."""
    groups = df.groupby(df["Time"].dt.date)[TARGET]
    return pd.DataFrame(
        {
            "buy_threshold": groups.transform(lambda x: x.quantile(0.20)),
            "sell_threshold": groups.transform(lambda x: x.quantile(0.80)),
        }
    )


def analyse(name: str, start: str, end: str) -> dict:
    df = build_features(load_hourly(start, end))
    train, test = chronological_split(df)

    models = [XGBoostForecaster(), PersistenceBaseline(), SeasonalNaiveBaseline()]
    predictions = {m.name: m.fit(train).predict(test) for m in models}
    actual = test[TARGET].to_numpy()

    print(f"\n{'=' * 78}\n{name}  ({start} .. {end})   train={len(train)}h  test={len(test)}h")
    print(f"  LMP range ${df[TARGET].min():,.2f} .. ${df[TARGET].max():,.2f}   "
          f"sigma=${df[TARGET].std():,.2f}")
    print("\n-- Forecast skill --")
    print(forecast_report(actual, predictions, baseline_name="Persistence (t-1)").to_string(index=False))

    # Thresholds are built from the full series so the test window inherits real
    # trailing history, then sliced. The window only ever looks backwards, so
    # using train-period prices as history for test-period decisions is causal.
    thresholds_all = trailing_quantile_thresholds(df[TARGET])
    thresholds = thresholds_all.iloc[len(train):].reset_index(drop=True)
    test = test.reset_index(drop=True)

    profits = {}
    for model_name, pred in predictions.items():
        actions = threshold_decisions(pd.Series(pred), thresholds)
        result = run(test["Time"], actual, actions, spec=SPEC)
        profits[f"{model_name} forecast -> threshold"] = total_profit(result)

    # Perfect foresight over the same window, under the same battery.
    oracle = __import__(
        "battery_arbitrage.strategies", fromlist=["perfect_foresight_profit"]
    ).perfect_foresight_profit(actual, SPEC)

    print("\n-- Economic value --")
    print(economic_report(profits, oracle).to_string(index=False))
    print(f"  oracle (perfect foresight)  ${oracle:,.2f}   = 100%")

    return {"window": name, "oracle": oracle, **profits}


def show_original_headline() -> None:
    """Reproduce the original's $371,505 and show what it actually was."""
    df = load_hourly(*WINDOWS["jul_2023"])
    thresholds = leaky_daily_thresholds(df)

    # The original decided on ACTUAL prices against look-ahead thresholds, and
    # used an unconstrained battery (no cycle limit, no timestep term).
    actions = threshold_decisions(df[TARGET], thresholds)
    unconstrained = BatterySpec(capacity_mwh=400, power_mw=100, efficiency=0.85,
                                max_cycles_per_day=None)
    leaky = total_profit(run(df["Time"], df[TARGET], actions, spec=unconstrained))

    honest_thresholds = trailing_quantile_thresholds(df[TARGET])
    honest_actions = threshold_decisions(df[TARGET], honest_thresholds)
    honest = total_profit(run(df["Time"], df[TARGET], honest_actions, spec=SPEC))

    print(f"\n{'=' * 78}\nWhat the original's headline number really was (July 2023, full month)")
    print(f"  look-ahead thresholds + unconstrained battery : ${leaky:,.2f}")
    print(f"  causal thresholds + cycle-limited battery     : ${honest:,.2f}")
    print(f"  overstatement                                 : {leaky / max(honest, 1e-9):,.1f}x")


if __name__ == "__main__":
    rows = [analyse(name, *window) for name, window in WINDOWS.items()]
    show_original_headline()
