"""Generate the analysis notebooks from source.

The notebooks are thin narrative over the tested package, so they are authored
here rather than by hand: it keeps them free of the copy-paste drift that put
three subtly different versions of the same pipeline in the original repo.

    python scripts/build_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def build(name: str, cells: list[tuple[str, str]]) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(body) if kind == "md" else nbf.v4.new_code_cell(body)
        for kind, body in cells
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NOTEBOOKS.mkdir(exist_ok=True)
    nbf.write(nb, NOTEBOOKS / name)
    print(f"wrote {name} ({len(nb.cells)} cells)")


build(
    "01_data_and_eda.ipynb",
    [
        ("md", """# 1 — CAISO Data and Exploration

Loads hourly real-time LMP and solar generation for the NP15 trading hub.

Data comes from the committed parquet cache under `data/`, so this notebook
runs offline in seconds. `load_hourly` falls back to the CAISO OASIS API only
on a cache miss.

**Timezone handling.** `gridstatus` returns `Time` as `datetime64[ns, US/Pacific]`
— already timezone-aware. Timestamps are normalised to UTC for unambiguous
joins, but calendar features are derived in market-local time, because the
diurnal price cycle follows the local clock rather than UTC."""),
        ("code", """import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from battery_arbitrage.data import WINDOWS, load_hourly

pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

df = load_hourly(*WINDOWS["jul_2023"])
print(f"{len(df)} hourly rows, {df['Time'].min()} .. {df['Time'].max()}")
df.head()"""),
        ("md", """## Every hour is present

A 31-day month is 744 hours. Asserting this is not ceremony: the original
pipeline merged solar against price with an inner join after inconsistent
timezone handling, and silently returned 716 rows for July 2024 — 28 hours
disappeared with no error raised."""),
        ("code", """for name, (start, end) in WINDOWS.items():
    window = load_hourly(start, end)
    gaps = window[["LMP", "Solar"]].isna().sum().sum()
    print(f"{name:9} rows={len(window)}  gaps={gaps}  "
          f"LMP ${window['LMP'].min():7.2f} .. ${window['LMP'].max():7.2f}  "
          f"sigma=${window['LMP'].std():6.2f}")"""),
        ("md", """The three windows are **not** interchangeable. July 2024 ranges from
-\\$8.97 to \\$933.96; December 2024 only reaches \\$237. December is a
fundamentally calmer market, which is why forecast errors must never be
compared across these months without normalising by volatility.

Note also that prices go **negative** — the battery model must handle being
paid to charge, and nothing may assume `price > 0`."""),
        ("code", """fig = make_subplots(specs=[[{"secondary_y": True}]])
week = df[:168]
fig.add_trace(go.Scatter(x=week["Time"], y=week["Solar"], name="Solar (MW)",
                         fill="tozeroy", line=dict(color="orange", width=0)),
              secondary_y=False)
fig.add_trace(go.Scatter(x=week["Time"], y=week["LMP"], name="LMP ($/MWh)",
                         line=dict(color="dodgerblue", width=2)),
              secondary_y=True)
fig.update_layout(title="July 2023, first week: solar generation vs price",
                  template="plotly_white", hovermode="x unified")
fig.show()"""),
        ("md", """The classic duck-curve relationship: solar floods the middle of the day and
prices sag, then prices spike on the evening ramp as solar falls away. That
spread is the arbitrage opportunity — and notebook 3 quantifies exactly how
much of it is actually capturable."""),
    ],
)

build(
    "02_price_forecasting.ipynb",
    [
        ("md", """# 2 — Can short-term prices be forecast?

The original project trained an XGBoost regressor and reported MAE = \\$6.61/MWh
with nothing to compare it against. A raw MAE on a highly autocorrelated series
answers no useful question. The one that matters is:

> **Does the model beat simply assuming the price stays where it is?**

So every model here is scored against two one-line baselines."""),
        ("code", """import pandas as pd

from battery_arbitrage.data import WINDOWS, load_hourly
from battery_arbitrage.evaluate import forecast_report
from battery_arbitrage.features import TARGET, build_features, chronological_split
from battery_arbitrage.models import (
    PersistenceBaseline,
    SeasonalNaiveBaseline,
    XGBoostForecaster,
)

pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

df = build_features(load_hourly(*WINDOWS["jul_2023"]))
train, test = chronological_split(df)
print(f"train {len(train)}h -> test {len(test)}h (chronological, never random)")"""),
        ("md", """### Features are causal by construction

Everything must be knowable when the decision is made:

| Feature | Note |
|---|---|
| `hour`, `day_of_week` | derived in **market-local** time |
| `price_lag_1h`, `price_lag_24h` | strictly past prices |
| `solar_lag_1h`, `solar_lag_24h` | **lagged** — the original used solar at time *t* to predict price at time *t*, which is not knowable in advance |"""),
        ("code", """models = [XGBoostForecaster(), PersistenceBaseline(), SeasonalNaiveBaseline()]
predictions = {m.name: m.fit(train).predict(test) for m in models}
actual = test[TARGET].to_numpy()

forecast_report(actual, predictions, baseline_name="Persistence (t-1)")"""),
        ("md", """## The result: XGBoost loses to a one-liner

Negative skill means *worse than the naive forecast*. This holds on all three
windows — it is not a quirk of one month.

It is also not an artefact of removing the solar look-ahead. Re-running with the
original's contemporaneous solar feature gives MAE 6.293 versus 6.272 for the
causal version: **de-leaking costs nothing**, and both lose to persistence at
5.146.

The feature importances explain why."""),
        ("code", """XGBoostForecaster().fit(train).feature_importance()"""),
        ("md", """The model spends ~73% of its attention on `price_lag_1h` and `price_lag_24h`.
It is largely re-deriving the persistence forecast, then adding estimation
variance on top of it — with only ~576 training hours it has little opportunity
to learn anything more.

The honest conclusion: **at this horizon, with these features, price is close to
a random walk.** Beating persistence needs the system-level drivers that are
absent here — load forecasts, outages, imports, weather — not a bigger model."""),
        ("code", """import plotly.graph_objects as go

fig = go.Figure()
fig.add_trace(go.Scatter(x=test["Time"], y=actual, name="Actual",
                         line=dict(color="dodgerblue", width=2)))
fig.add_trace(go.Scatter(x=test["Time"], y=predictions["XGBoost"], name="XGBoost",
                         line=dict(color="firebrick", width=2, dash="dot")))
fig.add_trace(go.Scatter(x=test["Time"], y=predictions["Persistence (t-1)"],
                         name="Persistence", line=dict(color="grey", width=1)))
fig.update_layout(title="July 2023 test window: actual vs predicted LMP",
                  yaxis_title="$/MWh", template="plotly_white", hovermode="x unified")
fig.show()"""),
        ("md", """Both forecasts track the diurnal shape and both miss the spikes — which is
where the arbitrage money actually is. Notebook 3 measures what that costs."""),
    ],
)

build(
    "03_battery_arbitrage.ipynb",
    [
        ("md", """# 3 — Battery arbitrage: what is actually capturable?

The original reported **\\$371,505** profit "earned via ML". That number was
wrong in three separate ways, and this notebook quantifies each.

1. **It contained no ML.** The cell built a `predicted_LMP` column and then
   never read it; the loop below was a copy-paste that re-ran the rule-based
   strategy on actual prices.
2. **It could see the future.** Buy/sell thresholds came from
   `groupby(date).transform(quantile)` — each day's quantiles computed over the
   *whole day, including hours that had not happened yet*.
3. **The battery was free of physics.** No cycle limit, and no timestep term in
   the power cap.

The rule enforced here: **the forecast decides, the market settles.**"""),
        ("code", """import pandas as pd

from battery_arbitrage.backtest import run, total_profit
from battery_arbitrage.battery import BatterySpec
from battery_arbitrage.data import WINDOWS, load_hourly
from battery_arbitrage.evaluate import economic_report
from battery_arbitrage.features import TARGET, build_features, chronological_split
from battery_arbitrage.models import (
    PersistenceBaseline,
    SeasonalNaiveBaseline,
    XGBoostForecaster,
)
from battery_arbitrage.strategies import (
    perfect_foresight_profit,
    threshold_decisions,
    trailing_quantile_thresholds,
)

pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

SPEC = BatterySpec()  # 400 MWh / 100 MW / 85% efficient / 1 cycle per day
SPEC"""),
        ("md", """## The oracle: what was there to win?

A profit figure with no upper bound is uninterpretable. The oracle is a linear
program given the entire price path in advance — no causal strategy can beat
it. It turns profit into a **percentage of what was actually available**."""),
        ("code", """df = build_features(load_hourly(*WINDOWS["jul_2023"]))
train, test = chronological_split(df)
actual = test[TARGET].to_numpy()

oracle = perfect_foresight_profit(actual, SPEC)
print(f"Perfect foresight over the {len(test)}h test window: ${oracle:,.2f}")"""),
        ("md", """## Forecast decides, market settles

Thresholds come from a **trailing** window of past prices (`closed="left"`, so
the current price is excluded from the threshold judging it). Each model's
forecast is compared against those thresholds to pick an action; the resulting
trade is then settled at the **realised** price."""),
        ("code", """models = [XGBoostForecaster(), PersistenceBaseline(), SeasonalNaiveBaseline()]
predictions = {m.name: m.fit(train).predict(test) for m in models}

thresholds = trailing_quantile_thresholds(df[TARGET]).iloc[len(train):].reset_index(drop=True)
test = test.reset_index(drop=True)

profits = {}
for name, pred in predictions.items():
    actions = threshold_decisions(pd.Series(pred), thresholds)   # forecast decides
    result = run(test["Time"], actual, actions, spec=SPEC)        # market settles
    profits[f"{name} -> threshold"] = total_profit(result)

economic_report(profits, oracle)"""),
        ("md", """## Accuracy is not value

The striking result: **the ranking here is not the ranking in notebook 2.**
Seasonal-naive has by far the *worst* MAE, yet on July 2024 it earns the *most*
profit; on other windows it goes sharply negative.

That is the real lesson. A threshold strategy does not care about average
error — it cares about correctly identifying the extremes. A forecast can be
accurate on average and still worthless for dispatch, and vice versa. Optimising
MAE is optimising the wrong objective, which is exactly why an
economic evaluation belongs next to the statistical one.

The negative results are also worth stating plainly: a bad forecast does not
merely fail to earn, it **loses money**, buying high and selling low."""),
        ("md", """## What the original's headline number really was

Reproducing the original's exact configuration — look-ahead thresholds, actual
prices as the decision input, unconstrained battery — recovers **\\$371,505.47**,
matching its reported figure to the cent. Fixing only the causality and the
battery physics, holding everything else constant, gives the honest number."""),
        ("code", """full = load_hourly(*WINDOWS["jul_2023"])

leaky_groups = full.groupby(full["Time"].dt.date)[TARGET]
leaky = pd.DataFrame({
    "buy_threshold": leaky_groups.transform(lambda x: x.quantile(0.20)),
    "sell_threshold": leaky_groups.transform(lambda x: x.quantile(0.80)),
})
unconstrained = BatterySpec(capacity_mwh=400, power_mw=100, efficiency=0.85,
                            max_cycles_per_day=None)
leaky_profit = total_profit(
    run(full["Time"], full[TARGET], threshold_decisions(full[TARGET], leaky), spec=unconstrained)
)

honest = trailing_quantile_thresholds(full[TARGET])
honest_profit = total_profit(
    run(full["Time"], full[TARGET], threshold_decisions(full[TARGET], honest), spec=SPEC)
)

print(f"look-ahead thresholds + unconstrained battery : ${leaky_profit:,.2f}")
print(f"causal thresholds + cycle-limited battery     : ${honest_profit:,.2f}")
print(f"overstatement                                 : {leaky_profit / honest_profit:.1f}x")"""),
        ("md", """**A 3.1x overstatement**, and the remaining \\$119,721 still assumes a
strategy acting on realised prices rather than a forecast — an upper bound on
the rule, not an achievable result.

This is the point of the exercise. The corrected numbers are far smaller than
the originals, and that is a success condition rather than a regression: a
defensible small number with an oracle bound beside it is worth more than a
large indefensible one."""),
    ],
)
