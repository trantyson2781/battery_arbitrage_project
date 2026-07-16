# Battery Arbitrage: Forecasting CAISO Prices and Valuing Storage

Can short-term electricity prices be forecast well enough to make money running
a battery? This project answers that for the CAISO NP15 trading hub, and the
answer is more interesting than a yes.

## Headline findings

**1. A gradient-boosted model does not beat assuming the price stays where it is.**

XGBoost scores *negative skill* against a one-line persistence baseline on all
three months tested. This is not a tuning failure or a bug — it is what the data
says. At a one-hour horizon, using only price history, calendar features and
solar, the NP15 price is close to a random walk.

| Model | MAE ($/MWh) | MAE / σ | Skill vs persistence |
|---|---|---|---|
| **Persistence** (`price[t-1]`) | **5.15** | 0.38 | 0.00 |
| XGBoost | 6.27 | 0.46 | **−0.22** |
| Seasonal naive (`price[t-24]`) | 12.84 | 0.94 | −1.50 |

<sub>July 2023, 144-hour held-out window. Negative skill = worse than the naive forecast.</sub>

The feature importances explain it: XGBoost spends ~73% of its attention on
`price_lag_1h` and `price_lag_24h`. It is largely re-deriving the persistence
forecast and adding estimation variance on top. Beating persistence needs the
system-level drivers this feature set lacks — load forecasts, outages, imports,
transmission constraints — not a larger model.

**2. Forecast accuracy and economic value are different things.**

The ranking by MAE is *not* the ranking by profit. Seasonal-naive has by far the
worst MAE, yet in July 2024 it earns the most profit of any strategy; in the
other two months it loses money badly.

| Strategy | Jul 2023 | Jul 2024 | Dec 2024 |
|---|---|---|---|
| Perfect foresight (oracle) | $40,899 · **100%** | $70,264 · **100%** | $36,219 · **100%** |
| XGBoost → threshold | $12,061 · 29.5% | $4,888 · 7.0% | $7,172 · 19.8% |
| Persistence → threshold | $6,710 · 16.4% | $7,703 · 11.0% | $5,947 · 16.4% |
| Seasonal naive → threshold | −$20,294 · −49.6% | $16,561 · 23.6% | −$3,327 · −9.2% |

<sub>400 MWh / 100 MW / 85% one-way charge efficiency / 1 cycle per day (non-bankable),
on each month's 144-hour test window.</sub>

A threshold strategy does not care about average error; it cares about correctly
identifying the extremes. A forecast can be accurate on average and useless for
dispatch. Optimising MAE optimises the wrong objective — which is why the
economic evaluation sits next to the statistical one, and why a bad forecast
does not merely fail to earn but actively **loses** money.

The spread across months also shows how little 144 hours can settle. These
differences are not stable enough to crown a winner, and saying so is part of
the result.

**3. Storage captures a minority of the theoretical value.**

Even the best configuration reaches ~30% of what perfect foresight would have
earned. The oracle is what makes that statement possible: without an upper
bound, a profit figure is a number with no scale.

## Method

- **Data** — CAISO real-time 5-minute LMP at `TH_NP15_GEN-APND` plus system fuel
  mix, via `gridstatus`, averaged to hourly. Cached to `data/*.parquet` and
  committed, so everything runs offline.
- **Features** — all causal: local-time hour and day-of-week, `price_lag_1h`,
  `price_lag_24h`, `solar_lag_1h`, `solar_lag_24h`.
- **Split** — chronological, 80/20. Never random: a random split on a time
  series leaks the future through neighbouring rows.
- **Dispatch** — buy/sell thresholds from a trailing 7-day quantile window of
  *past* prices only. The forecast decides the action; the realised price
  settles the trade.
- **Oracle** — a mixed-integer program over the full price path with the same
  battery constraints, giving the maximum any strategy could have earned.
  The integer variable is not decoration: without it, negative prices let the
  optimiser charge and discharge simultaneously and use the battery as an
  unlimited dump load, inventing money a single-inverter asset cannot earn.

### Battery model

400 MWh, 100 MW, 85% one-way charge efficiency, one equivalent full cycle per
day — **non-bankable**, so the allowance resets every 24 hours and cannot be
saved up and spent on one exceptional day. (Pooling it across the horizon
inflates the July 2023 oracle by 7.5% while doing six cycles in a day under a
limit named "per day".) State of charge does carry across days; only the
allowance resets.

Energy left in the battery at the end is worth nothing — it was bought and never
sold — which removes the end-of-horizon boundary effect and applies identically
to the oracle and every heuristic. Prices go negative at this node (−$8.97/MWh
in July 2024), so charging can earn money.

## What changed from the first version of this project

The original notebooks reported **$371,505** profit "earned via ML". That figure
was wrong in three independent ways, each reproduced and quantified in
`notebooks/03_battery_arbitrage.ipynb`:

| Defect | Effect |
|---|---|
| The "ML" backtest never used the model — it built a `predicted_LMP` column and never read it, then re-ran the rule-based loop on actual prices | The headline contained no ML at all |
| Buy/sell thresholds came from `groupby(date).transform(quantile)`, computing each day's quantiles over the whole day **including future hours** | The strategy could see the future |
| No cycle limit; power capped per-call with no timestep term | Physics-free battery, silently 12× over-discharging on 5-min data |

Reproducing the original configuration exactly recovers **$371,505.47** — its
reported number to the cent. Fixing only causality and battery physics gives
**$119,721**, a **3.1× overstatement**. And that remaining figure still assumes
a strategy acting on realised prices, so it is an upper bound on the rule rather
than an achievable result.

Also fixed: a timezone inconsistency that silently dropped 28 hours from the 2024
data (716 rows where 744 were expected); solar used contemporaneously to predict
its own hour's price; calendar features derived from UTC rather than local time;
and no-op trades recorded as trades.

The corrected numbers are much smaller than the originals. That is the point.

## Repository layout

```
src/battery_arbitrage/     # the tested package
  data.py                  # CAISO fetch, timezone normalisation, parquet cache
  features.py              # causal feature construction
  models.py                # XGBoost + persistence and seasonal-naive baselines
  battery.py               # immutable battery state and physics
  strategies.py            # causal thresholds + perfect-foresight MILP oracle
  backtest.py              # dispatch simulation (forecast decides, market settles)
  evaluate.py              # skill scores and economic reports
notebooks/                 # thin narrative over the package
  01_data_and_eda.ipynb
  02_price_forecasting.ipynb
  03_battery_arbitrage.ipynb
scripts/                   # build_cache.py, run_analysis.py, build_notebooks.py
tests/                     # 79 tests
data/                      # committed parquet cache (64 KB)
```

## Setup

Requires Python ≥ 3.11 — which is also what lets `gridstatus` import cleanly.
(The original monkey-patched `enum.StrEnum` into the standard library to run on
3.10; that hack is gone.)

```bash
uv venv --python 3.11 && uv pip install -e ".[dev]"
pytest                        # 79 tests, offline, ~12s
python scripts/run_analysis.py
jupyter lab notebooks/
```

The notebooks read the committed parquet cache and need no network. To refresh
it from CAISO: `python scripts/build_cache.py`.

## Testing

79 tests, 91% coverage, offline and deterministic. The three that matter most:

- **The forecast actually drives dispatch** — two opposite forecasts, identical
  thresholds and identical realised prices must produce different decisions.
  This is the regression test for "Total Profit earned via ML" containing no ML.
  It passes on this code and *fails* on the original, which is what makes it a
  test rather than a restatement of the implementation.
- **No-lookahead** — perturbs all prices after time *t* and asserts the decision
  at *t* is unchanged. A strategy that reads the future cannot pass this.
- **Oracle dominance** — no causal strategy may ever beat perfect foresight,
  checked against real prices and fuzzed action sequences. A violation means
  either the LP is not optimal or a strategy is cheating.

The suite also pins the oracle to hand-computable cases (buy 100 MWh at \$10,
sell at \$50 → exactly \$4,000) and keeps an executable characterization of the
original's leaky thresholds, so the difference is demonstrable rather than a
claim in a comment.

## Limitations

- **One node, three months.** 144-hour test windows are too short to separate the
  strategies with confidence. The XGBoost-vs-persistence result is consistent
  across all three, but the profit ranking is not.
- **~576 training hours per model.** Thin for a tree ensemble, and part of why it
  cannot beat the lag it is built from.
- **No system-level drivers.** No load forecast, outages, imports, transmission
  constraints or weather — precisely the variables that would explain the price
  spikes both forecasts miss, and where the arbitrage value concentrates.
- **Solar is lagged, not forecast.** A real desk would use a day-ahead solar
  forecast. Using the realised value would be a look-ahead; lagging it is the
  conservative choice.
- **The dispatch rule is myopic.** A trailing-quantile threshold acting on a
  one-hour-ahead forecast cannot plan a charge/discharge schedule. The gap to the
  oracle is partly forecast error and partly this — a rolling-horizon optimiser
  would separate the two.
- **No degradation cost, no price impact, no ancillary revenue.** A real BESS
  earns most of its money in frequency regulation, not energy arbitrage.

## Next steps

The highest-value extension is not a better model. It is **rolling-horizon MILP
dispatch** over the existing forecasts, which would decompose the ~70% gap to
the oracle into forecast error versus dispatch myopia. After that: add load and
outage data, which is where the missing signal actually lives.
