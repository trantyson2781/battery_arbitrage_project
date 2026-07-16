"""Oracle correctness and dominance.

The oracle is only useful as a benchmark if it is actually optimal, so it gets
checked two ways: against a case whose answer is computable by hand, and
against the invariant that no causal strategy may ever beat it.
"""

import numpy as np
import pandas as pd
import pytest

from battery_arbitrage.backtest import run, total_profit
from battery_arbitrage.battery import Action, BatterySpec
from battery_arbitrage.strategies import (
    perfect_foresight_profit,
    threshold_decisions,
    trailing_quantile_thresholds,
)

UNCONSTRAINED = BatterySpec(
    capacity_mwh=100, power_mw=100, efficiency=1.0, max_cycles_per_day=None
)


def test_oracle_matches_hand_computed_optimum():
    """Buy 100 MWh at $10, sell it at $50: profit $4,000. Hour 2 is a trap --
    buying there can never be sold, so an optimizer that touches it is wrong."""
    profit = perfect_foresight_profit(np.array([10.0, 50.0, 10.0]), UNCONSTRAINED)
    assert profit == pytest.approx(4000.0)


def test_oracle_earns_nothing_on_a_flat_price():
    """No spread, no arbitrage. A nonzero answer here means the LP is finding
    money that does not exist."""
    profit = perfect_foresight_profit(np.full(24, 42.0), UNCONSTRAINED)
    assert profit == pytest.approx(0.0, abs=1e-6)


def test_oracle_respects_round_trip_efficiency():
    """With an 85% efficient battery a $10 -> $50 round trip on 100 MWh of grid
    intake yields 85 MWh delivered: 85*50 - 100*10 = $3,250, not $4,000."""
    lossy = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=0.85, max_cycles_per_day=None)
    profit = perfect_foresight_profit(np.array([10.0, 50.0]), lossy)
    assert profit == pytest.approx(3250.0)


def test_oracle_declines_a_losing_spread():
    """A spread too narrow to cover efficiency losses must be left alone."""
    lossy = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=0.5, max_cycles_per_day=None)
    # Selling at $15 what cost $10 loses money at 50% efficiency: 50*15 < 100*10
    profit = perfect_foresight_profit(np.array([10.0, 15.0]), lossy)
    assert profit == pytest.approx(0.0, abs=1e-6)


def test_oracle_exploits_negative_prices():
    """Being paid to charge, then paid again to discharge, is real money."""
    profit = perfect_foresight_profit(np.array([-10.0, 20.0]), UNCONSTRAINED)
    assert profit == pytest.approx(3000.0)  # +1000 to charge, +2000 to discharge


def test_oracle_cannot_use_the_battery_as_a_dump_load():
    """The money pump an LP relaxation permits, and a MILP forbids.

    Sustained negative prices invert the usual logic: charging pays, so an
    optimizer allowed to charge and discharge in the same interval will draw
    100 MWh while injecting 85 MWh, pocketing the difference at zero net state
    of charge, forever. A single-inverter battery cannot do both at once.

    The physical bound is therefore "get paid to fill the battery, once":
    400 MWh of storage needs 400/0.85 = 470.59 MWh from the grid, at $10 =
    $4,705.88. An LP returns $4,750.00 here. Anything above the bound means
    the complementarity constraint has been lost.
    """
    spec = BatterySpec(capacity_mwh=400, power_mw=100, efficiency=0.85, max_cycles_per_day=None)

    profit = perfect_foresight_profit(np.full(5, -10.0), spec)

    physical_bound = 10.0 * (400 / 0.85)
    assert profit == pytest.approx(physical_bound)
    assert profit < 4_750.0  # the value the LP relaxation invented


def test_oracle_never_charges_and_discharges_at_once(hourly_jul_2023):
    """Regression guard on real prices, which do go negative at this node."""
    spec = BatterySpec()
    profit = perfect_foresight_profit(hourly_jul_2023["LMP"].to_numpy(), spec)
    # Sanity: bounded by buying at the min and selling at the max, all month.
    assert 0 < profit < spec.capacity_mwh * 31 * hourly_jul_2023["LMP"].max()


def test_cycle_limit_reduces_oracle_profit():
    capped = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=1.0, max_cycles_per_day=1.0)
    prices = np.tile([10.0, 50.0], 12)  # 24 hours of alternating cheap/expensive

    uncapped_profit = perfect_foresight_profit(prices, UNCONSTRAINED)
    capped_profit = perfect_foresight_profit(prices, capped)

    assert capped_profit < uncapped_profit
    # One equivalent full cycle per day = 100 MWh discharged at a $40 spread
    assert capped_profit == pytest.approx(4000.0)


def test_cycle_budget_does_not_bank_across_days():
    """The allowance is per 24h and must not carry over.

    Two days: a poor $10->$20 spread, then an excellent $10->$100 one. With a
    non-bankable 1 cycle/day limit the oracle takes both days separately
    ($1,000 + $9,000 = $10,000). A pooled horizon budget lets it skip day 1 and
    spend two days of allowance on day 2, reporting $18,000 -- 80% more, while
    doing two full cycles in a day under a limit named `max_cycles_per_day`.
    """
    spec = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=1.0, max_cycles_per_day=1.0)
    day_one = np.concatenate([np.full(12, 10.0), np.full(12, 20.0)])
    day_two = np.concatenate([np.full(12, 10.0), np.full(12, 100.0)])

    profit = perfect_foresight_profit(np.concatenate([day_one, day_two]), spec)

    assert profit == pytest.approx(10_000.0)
    assert profit < 18_000.0  # the value a pooled budget would report


def test_backtest_cycle_budget_caps_each_day_and_resets():
    """The oracle and the backtest must share budget semantics, or "% of oracle"
    compares two different batteries.

    Alternating charge/discharge for 48h could physically move 100 MWh out
    twelve times per day. The 1 cycle/day cap must hold it to 100 MWh on day
    one, then grant a fresh 100 MWh on day two -- 200 MWh total. A budget that
    never reset would stop at 100 for the whole run; one that never capped would
    reach 1,200.
    """
    spec = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=1.0, max_cycles_per_day=1.0)
    actions = [Action.CHARGE if h % 2 == 0 else Action.DISCHARGE for h in range(48)]

    result = run(pd.RangeIndex(48), np.full(48, 50.0), actions, spec=spec)

    def discharged_between(first_hour, last_hour):
        window = result.iloc[first_hour:last_hour]
        return window.loc[window["action"] == "Discharge", "energy_mwh"].sum()

    assert discharged_between(0, 24) == pytest.approx(100.0)  # day one capped
    assert discharged_between(24, 48) == pytest.approx(100.0)  # day two fresh budget


def test_oracle_dominates_causal_strategy_on_real_prices(hourly_jul_2023):
    """The invariant: no strategy that cannot see the future may beat one that
    can. A violation means either the LP is not optimal or a strategy cheats."""
    spec = BatterySpec()
    prices = hourly_jul_2023["LMP"]

    thresholds = trailing_quantile_thresholds(prices)
    actions = threshold_decisions(prices, thresholds)
    realized = total_profit(
        run(hourly_jul_2023["Time"], prices, actions, spec=spec)
    )
    oracle = perfect_foresight_profit(prices.to_numpy(), spec)

    assert oracle >= realized - 1e-6
    assert oracle > 0


@pytest.mark.parametrize("seed", range(5))
def test_oracle_dominates_random_strategies(seed):
    """Fuzz the invariant: no random action sequence may beat the oracle."""
    rng = np.random.default_rng(seed)
    prices = rng.uniform(-20, 300, 96)
    spec = BatterySpec(capacity_mwh=200, power_mw=50)

    choices = [Action.CHARGE, Action.DISCHARGE, Action.IDLE]
    # Index into the list rather than rng.choice-ing over it: Action subclasses
    # str, so numpy would coerce the members to numpy.str_ and lose the enum.
    actions = [choices[i] for i in rng.integers(0, len(choices), size=len(prices))]
    realized = total_profit(run(pd.RangeIndex(len(prices)), prices, actions, spec=spec))
    oracle = perfect_foresight_profit(prices, spec)

    assert oracle >= realized - 1e-6
