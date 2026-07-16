"""Battery physics for arbitrage simulation.

State is immutable: `step` takes a state and returns a new one, so a backtest
cannot accidentally leak state between runs and every intermediate state is
inspectable in tests.

Conventions, stated explicitly because leaving them implicit is how a backtest
starts quietly overstating revenue:

- **Efficiency is one-way, applied on charge.** Drawing ``E`` MWh from the grid
  stores ``E * efficiency``; discharging ``E`` MWh from storage delivers ``E``
  to the grid. This matches the original notebook's convention so results stay
  comparable. Round-tripping a MWh therefore loses ``1 - efficiency`` of it.
- **Power is a rate, energy is a quantity.** Every limit is ``power_mw *
  dt_hours``. The original capped per-call at ``max_pwr`` with no timestep
  term, which is only correct at exactly 1-hour resolution and silently
  over-discharges by 12x on 5-minute data.
- **Leftover energy is worth nothing.** The battery starts empty and profit is
  realized cash only, so energy bought and never sold is a loss -- which it is.
  This removes the end-of-horizon boundary effect where a simulation can dump
  stored energy it never paid a closing price for, and it applies identically
  to the oracle and to every heuristic.
- **Prices can be negative.** CAISO real-time LMP goes below zero (-$9.00/MWh
  in July 2024 at this node); charging then *earns* money. Nothing here may
  assume ``price > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Action(str, Enum):
    CHARGE = "Charge"
    DISCHARGE = "Discharge"
    IDLE = "Idle"


@dataclass(frozen=True)
class BatterySpec:
    """Physical limits of the storage asset."""

    capacity_mwh: float = 400.0
    power_mw: float = 100.0
    efficiency: float = 0.85
    # A real BESS is warrantied to roughly one equivalent full cycle per day.
    # Unconstrained cycling is the easiest way to fabricate arbitrage revenue,
    # so this is on by default. `None` disables it.
    max_cycles_per_day: float | None = 1.0

    def __post_init__(self) -> None:
        if self.capacity_mwh <= 0:
            raise ValueError(f"capacity_mwh must be positive, got {self.capacity_mwh}")
        if self.power_mw <= 0:
            raise ValueError(f"power_mw must be positive, got {self.power_mw}")
        if not 0 < self.efficiency <= 1:
            raise ValueError(f"efficiency must be in (0, 1], got {self.efficiency}")
        if self.max_cycles_per_day is not None and self.max_cycles_per_day <= 0:
            raise ValueError(f"max_cycles_per_day must be positive, got {self.max_cycles_per_day}")

    def daily_throughput_mwh(self) -> float:
        """Dischargeable energy allowed within a single calendar day.

        The budget is **not bankable**. An earlier version pooled it across the
        whole horizon (``cycles * capacity * hours/24``), which let an optimizer
        save six days of degradation allowance and spend it all on the best
        day -- six cycles in one day, under a field named `max_cycles_per_day`.
        That inflated the July 2023 oracle by 7.5%.

        Real warranties are usually written against total lifetime throughput,
        so banking is arguably defensible; but it is not what this field says,
        and a limit that permits the behaviour it is named for preventing is
        worse than no limit at all.
        """
        if self.max_cycles_per_day is None:
            return float("inf")
        return self.max_cycles_per_day * self.capacity_mwh


@dataclass(frozen=True)
class BatteryState:
    """Mutable-in-principle quantities, held immutably."""

    soc_mwh: float = 0.0
    cash: float = 0.0
    discharged_mwh: float = 0.0


@dataclass(frozen=True)
class StepResult:
    state: BatteryState
    action: Action
    energy_mwh: float


def step(
    spec: BatterySpec,
    state: BatteryState,
    intent: Action,
    price: float,
    dt_hours: float = 1.0,
    throughput_budget_mwh: float = float("inf"),
) -> StepResult:
    """Apply one dispatch decision and return the resulting state.

    The returned ``action`` reflects what *actually happened*, not what was
    intended: a charge into a full battery is reported as ``IDLE`` with zero
    energy. The original recorded the intent instead, which is why its output
    showed three ``Discharge`` rows while SoC sat at 0.0 -- no-ops booked as
    trades, corrupting any cycle or action-frequency statistic built on them.
    """
    if dt_hours <= 0:
        raise ValueError(f"dt_hours must be positive, got {dt_hours}")

    max_energy = spec.power_mw * dt_hours

    if intent is Action.CHARGE:
        headroom = spec.capacity_mwh - state.soc_mwh
        # Cap by grid-side energy: storing `headroom` requires drawing
        # `headroom / efficiency` from the grid.
        grid_energy = min(max_energy, headroom / spec.efficiency)
        if grid_energy <= 0:
            return StepResult(state, Action.IDLE, 0.0)
        new_state = replace(
            state,
            soc_mwh=state.soc_mwh + grid_energy * spec.efficiency,
            cash=state.cash - price * grid_energy,
        )
        return StepResult(new_state, Action.CHARGE, grid_energy)

    if intent is Action.DISCHARGE:
        remaining_budget = max(0.0, throughput_budget_mwh - state.discharged_mwh)
        energy = min(max_energy, state.soc_mwh, remaining_budget)
        if energy <= 0:
            return StepResult(state, Action.IDLE, 0.0)
        new_state = replace(
            state,
            soc_mwh=state.soc_mwh - energy,
            cash=state.cash + price * energy,
            discharged_mwh=state.discharged_mwh + energy,
        )
        return StepResult(new_state, Action.DISCHARGE, energy)

    return StepResult(state, Action.IDLE, 0.0)
