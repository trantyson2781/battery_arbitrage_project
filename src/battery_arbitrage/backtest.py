"""Dispatch simulation.

The bug this module exists to prevent (original notebook, cell 15): the cell
built ``test_result_df['predicted_LMP']``, then ran a loop that never read it.
The loop was a verbatim copy of the rule-based cell above it, iterating the
original frame and reading actual prices. It printed "Total Profit earned via
ML: $371,505" -- a number containing no ML at all.

The separation enforced here is the fix: **the forecast decides, the market
settles.** `decide` sees only `forecast`; `run` pays only `actual_price`.
Passing a single price series into both is what makes a backtest report
perfect-foresight profit and call it a forecast result.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pandas as pd

from .battery import Action, BatterySpec, BatteryState, step


def run(
    times: Sequence,
    actual_prices: Sequence[float],
    actions: Sequence[Action],
    spec: BatterySpec | None = None,
    dt_hours: float = 1.0,
) -> pd.DataFrame:
    """Settle a sequence of dispatch decisions against realized prices.

    `actions` must have been produced without reference to `actual_prices` at
    or beyond the corresponding index; that causality is the caller's contract
    and is verified by ``tests/test_no_lookahead.py``.

    Returns a per-step frame; total profit is ``result['cash'].iloc[-1]``.
    """
    spec = spec or BatterySpec()
    if not len(times) == len(actual_prices) == len(actions):
        raise ValueError(
            f"length mismatch: times={len(times)}, prices={len(actual_prices)}, "
            f"actions={len(actions)}"
        )

    budget = spec.daily_throughput_mwh()
    state = BatteryState()
    rows = []
    steps_per_day = round(24.0 / dt_hours)

    for i, (time, price, intent) in enumerate(zip(times, actual_prices, actions)):
        # The cycle allowance resets every 24 hours and does not carry over.
        # Without this reset the budget pools across the horizon, letting the
        # battery bank days of allowance and spend them all at once.
        if i > 0 and i % steps_per_day == 0:
            state = replace(state, discharged_mwh=0.0)

        result = step(
            spec=spec,
            state=state,
            intent=intent,
            price=price,
            dt_hours=dt_hours,
            throughput_budget_mwh=budget,
        )
        state = result.state
        rows.append(
            {
                "Time": time,
                "LMP": price,
                # The realized action, which may be IDLE where the intent was
                # not physically possible. Reporting the intent instead is how
                # the original booked no-op trades.
                "action": result.action.value,
                "intent": intent.value,
                "energy_mwh": result.energy_mwh,
                "soc_mwh": state.soc_mwh,
                "cash": state.cash,
            }
        )

    return pd.DataFrame(rows)


def total_profit(result: pd.DataFrame) -> float:
    """Realized cash at the end of the horizon.

    Energy still in the battery is deliberately worth nothing: it was bought
    and never sold. See the `battery` module docstring.
    """
    return 0.0 if result.empty else float(result["cash"].iloc[-1])
