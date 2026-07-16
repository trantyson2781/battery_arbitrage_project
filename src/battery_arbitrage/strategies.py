"""Dispatch strategies, and the perfect-foresight oracle that bounds them.

The original strategy set its buy/sell thresholds with::

    daily_groups = df.groupby(df['Time'].dt.date)['LMP']
    df['buy_threshold'] = daily_groups.transform(lambda x: x.quantile(0.20))

``transform`` computes each day's quantiles over the *entire day, including
hours that have not happened yet*. At 03:00 that strategy is already using the
day's 80th percentile -- a number that does not exist until 23:00. Its reported
$371,505 is therefore not a backtest result; it is an oracle that happens to be
worse than the real oracle.

`trailing_quantile_thresholds` replaces it with a causal version: thresholds at
hour *t* are computed only from prices strictly before *t*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .battery import Action, BatterySpec

DEFAULT_BUY_QUANTILE = 0.20
DEFAULT_SELL_QUANTILE = 0.80
DEFAULT_LOOKBACK_HOURS = 7 * 24


def trailing_quantile_thresholds(
    prices: pd.Series,
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    buy_q: float = DEFAULT_BUY_QUANTILE,
    sell_q: float = DEFAULT_SELL_QUANTILE,
) -> pd.DataFrame:
    """Buy/sell thresholds from a trailing window of *past* prices only.

    ``closed="left"`` is what makes this causal: the window for row *t* ends at
    *t-1*. Without it pandas includes row *t* itself, which leaks the current
    price into the threshold that decides what to do with the current price.
    """
    if not 0 <= buy_q < sell_q <= 1:
        raise ValueError(f"need 0 <= buy_q < sell_q <= 1, got {buy_q}, {sell_q}")

    window = prices.rolling(window=lookback_hours, min_periods=24, closed="left")
    return pd.DataFrame(
        {
            "buy_threshold": window.quantile(buy_q),
            "sell_threshold": window.quantile(sell_q),
        }
    )


def threshold_decisions(
    forecast: pd.Series,
    thresholds: pd.DataFrame,
) -> list[Action]:
    """Decide actions by comparing a *forecast* against causal thresholds.

    Note the argument is a forecast, not the realized price. The realized price
    belongs to settlement (see `backtest.run`), never to the decision.
    """
    actions: list[Action] = []
    for value, buy, sell in zip(
        forecast.to_numpy(), thresholds["buy_threshold"].to_numpy(), thresholds["sell_threshold"].to_numpy()
    ):
        if np.isnan(buy) or np.isnan(sell) or np.isnan(value):
            actions.append(Action.IDLE)  # insufficient history to decide
        elif value <= buy:
            actions.append(Action.CHARGE)
        elif value >= sell:
            actions.append(Action.DISCHARGE)
        else:
            actions.append(Action.IDLE)
    return actions


def perfect_foresight_profit(
    prices: np.ndarray,
    spec: BatterySpec,
    dt_hours: float = 1.0,
) -> float:
    """Maximum achievable arbitrage profit given the whole price path up front.

    This is an upper bound, not a strategy: no causal policy can beat it. Its
    value is that it converts profit from a context-free dollar figure into an
    interpretable fraction ("this forecast captures N% of what was available").
    It also serves as a test oracle -- any strategy exceeding it indicates a
    bug in that strategy or in this LP.

    Formulated as a mixed-integer program over per-step grid-side charge (`c`),
    delivered discharge (`d`), and a binary mode flag (`z`):

        maximize    sum(price * d) - sum(price * c)
        subject to  0 <= c <= power*dt*z,  0 <= d <= power*dt*(1-z)
                    0 <= soc_t = sum(eff*c - d) <= capacity     (all prefixes)
                    sum(d over each 24h period) <= cycle budget (per period)
                    z binary

    The cycle budget is enforced **per 24-hour period, not pooled** across the
    horizon, matching `backtest.run`. Pooling would let the oracle bank days of
    allowance for one exceptional day -- worth +7.5% on the July 2023 window,
    which would silently deflate every strategy's reported "% of oracle".
    State of charge still carries across periods; only the discharge allowance
    resets.

    **Why the integer variable is necessary.** Dropping `z` gives a pure LP, and
    that LP is tight whenever prices are positive: round-trip efficiency makes
    simultaneous charge and discharge strictly lossy, so an optimizer never does
    it. At *negative* prices the sign flips and it becomes profitable -- the
    relaxation discovers it can draw 100 MWh (being paid) while injecting 85
    MWh (paying a negative price), netting cash with no change in state of
    charge. That is a money pump: it uses the battery as an unlimited dump load,
    which a single-inverter asset physically cannot do.

    The effect is small but real. Five hours at -$10/MWh: the LP returns
    $4,750.00 against a true physical bound of $4,705.88, inventing $44 that
    does not exist. `z` forbids it by construction. On the price paths in this
    study the two agree to the cent -- negative prices here are too brief to
    trigger the pump -- but an oracle that is only conditionally correct is not
    an oracle, and MILP costs ~0.1s per window.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = len(prices)
    if n == 0:
        return 0.0

    max_energy = spec.power_mw * dt_hours
    zeros = np.zeros((n, n))
    identity = np.eye(n)

    # Variables: [c_0..c_{n-1}, d_0..d_{n-1}, z_0..z_{n-1}]
    # milp minimizes, so negate the profit objective.
    objective = np.concatenate([prices, -prices, np.zeros(n)])

    # soc_t = eff * sum(c_0..t) - sum(d_0..t), for every prefix t
    prefix = np.tril(np.ones((n, n)))
    soc = np.hstack([spec.efficiency * prefix, -prefix, zeros])
    constraints = [
        LinearConstraint(soc, 0, spec.capacity_mwh),
        # c_t <= max_energy * z_t   (charging only when z=1)
        LinearConstraint(np.hstack([identity, zeros, -max_energy * identity]), -np.inf, 0),
        # d_t <= max_energy * (1 - z_t)   (discharging only when z=0)
        LinearConstraint(np.hstack([zeros, identity, max_energy * identity]), -np.inf, max_energy),
    ]

    budget = spec.daily_throughput_mwh()
    if np.isfinite(budget):
        # One constraint per 24-hour period rather than a single pooled row.
        steps_per_day = round(24.0 / dt_hours)
        for start in range(0, n, steps_per_day):
            window = np.zeros(3 * n)
            window[n + start : n + min(start + steps_per_day, n)] = 1.0
            constraints.append(LinearConstraint(window, -np.inf, budget))

    result = milp(
        c=objective,
        constraints=constraints,
        integrality=np.concatenate([np.zeros(2 * n), np.ones(n)]),
        bounds=Bounds(
            lb=np.zeros(3 * n),
            ub=np.concatenate([np.full(2 * n, max_energy), np.ones(n)]),
        ),
    )
    if not result.success:
        raise RuntimeError(f"oracle MILP failed to solve: {result.message}")

    return float(-result.fun)
