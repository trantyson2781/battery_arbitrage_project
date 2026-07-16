import pytest

from battery_arbitrage.battery import Action, BatterySpec, BatteryState, step


def test_soc_never_exceeds_capacity():
    spec = BatterySpec(capacity_mwh=100, power_mw=1000, efficiency=1.0)
    state = BatteryState()
    for _ in range(10):
        state = step(spec, state, Action.CHARGE, price=10.0).state
        assert state.soc_mwh <= spec.capacity_mwh + 1e-9


def test_soc_never_goes_negative():
    spec = BatterySpec(capacity_mwh=100, power_mw=1000)
    state = BatteryState(soc_mwh=10.0)
    for _ in range(5):
        state = step(spec, state, Action.DISCHARGE, price=10.0).state
        assert state.soc_mwh >= -1e-9


def test_power_limit_scales_with_timestep():
    """The MW-vs-MWh bug: the original capped per call with no dt term, so at
    5-minute resolution it moved 12x the energy it should have."""
    spec = BatterySpec(capacity_mwh=400, power_mw=100, efficiency=1.0)
    state = BatteryState(soc_mwh=400.0)

    hourly = step(spec, state, Action.DISCHARGE, price=10.0, dt_hours=1.0)
    five_min = step(spec, state, Action.DISCHARGE, price=10.0, dt_hours=5 / 60)

    assert hourly.energy_mwh == pytest.approx(100.0)
    assert five_min.energy_mwh == pytest.approx(100.0 * 5 / 60)


def test_round_trip_at_constant_price_loses_money():
    """Buying and selling a MWh at the same price must lose exactly the
    efficiency loss. If this ever passes at break-even, efficiency is not
    being applied and every profit figure is inflated."""
    spec = BatterySpec(capacity_mwh=400, power_mw=100, efficiency=0.85, max_cycles_per_day=None)
    state = BatteryState()

    charged = step(spec, state, Action.CHARGE, price=50.0)
    discharged = step(spec, charged.state, Action.DISCHARGE, price=50.0)

    assert discharged.state.cash < 0
    # Paid for 100 MWh, stored and resold 85 MWh: -100*50 + 85*50 = -750
    assert discharged.state.cash == pytest.approx(-750.0)


def test_negative_prices_pay_you_to_charge():
    """CAISO LMP hits -$9/MWh at this node; charging then earns money."""
    spec = BatterySpec(capacity_mwh=400, power_mw=100)
    result = step(spec, BatteryState(), Action.CHARGE, price=-9.0)
    assert result.state.cash > 0
    assert result.action is Action.CHARGE


def test_charge_into_full_battery_reports_idle_not_charge():
    """The original labelled the row by intent, so a no-op into a full battery
    was booked as a trade -- its output showed Action=Discharge at SoC=0.0."""
    spec = BatterySpec(capacity_mwh=100, power_mw=50)
    full = BatteryState(soc_mwh=100.0)

    result = step(spec, full, Action.CHARGE, price=10.0)

    assert result.action is Action.IDLE
    assert result.energy_mwh == 0.0
    assert result.state == full


def test_discharge_from_empty_battery_reports_idle():
    spec = BatterySpec(capacity_mwh=100, power_mw=50)
    result = step(spec, BatteryState(), Action.DISCHARGE, price=10.0)
    assert result.action is Action.IDLE
    assert result.energy_mwh == 0.0


def test_cycle_budget_caps_discharge():
    spec = BatterySpec(capacity_mwh=100, power_mw=100, efficiency=1.0, max_cycles_per_day=1.0)
    state = BatteryState(soc_mwh=100.0, discharged_mwh=95.0)

    result = step(spec, state, Action.DISCHARGE, price=10.0, throughput_budget_mwh=100.0)

    assert result.energy_mwh == pytest.approx(5.0)


def test_state_is_immutable():
    spec = BatterySpec()
    original = BatteryState()
    step(spec, original, Action.CHARGE, price=10.0)
    assert original.soc_mwh == 0.0 and original.cash == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity_mwh": 0},
        {"power_mw": -1},
        {"efficiency": 0},
        {"efficiency": 1.5},
        {"max_cycles_per_day": 0},
    ],
)
def test_invalid_spec_rejected(kwargs):
    with pytest.raises(ValueError):
        BatterySpec(**kwargs)
