"""What-if scenario tests: direction and sanity of each scenario."""

from wattwise import (make_demo_profile, Rate194, solar_scenario,
                      ev_scenario, heat_pump_scenario)


def _month():
    hourly, _, temp = make_demo_profile(seed=7)
    return hourly.iloc[-30 * 24:], temp.iloc[-30 * 24:]


def test_solar_reduces_bill():
    month, _ = _month()
    out = solar_scenario(month, Rate194(), system_kw=6.0)
    assert out["bill_after"] < out["bill_before"]
    assert out["monthly_saving"] > 0
    assert out["monthly_gen_kwh"] > 0
    assert out["simple_payback_years"] > 0


def test_solar_bigger_system_saves_more():
    month, _ = _month()
    small = solar_scenario(month, Rate194(), system_kw=4.0)
    big = solar_scenario(month, Rate194(), system_kw=8.0)
    assert big["monthly_saving"] > small["monthly_saving"]


def test_ev_adds_cost_but_cheap_per_mile():
    month, _ = _month()
    out = ev_scenario(month, Rate194())
    assert out["added_monthly_cost"] > 0
    assert out["extra_kwh_per_month"] > 0
    # Overnight off-peak EV fuel should beat gasoline by a mile.
    assert out["fuel_cost_per_mile_cents"] < 10.0


def test_heat_pump_adds_winterish_load():
    month, temp = _month()
    out = heat_pump_scenario(month, temp, Rate194(), cop=3.0)
    assert out["added_monthly_cost"] >= 0
    # Better COP -> less added cost.
    bad = heat_pump_scenario(month, temp, Rate194(), cop=1.5)
    assert out["added_monthly_cost"] <= bad["added_monthly_cost"]


def test_assumptions_documented():
    month, temp = _month()
    for out in (solar_scenario(month, Rate194()),
                ev_scenario(month, Rate194()),
                heat_pump_scenario(month, temp, Rate194())):
        assert isinstance(out["assumptions"], str) and len(out["assumptions"]) > 10


# --- Rate 180 what-if pricing and scenario parameter honesty ---
# Hand-checked arithmetic on a flat 1 kWh/hour load for 30 July days
# (720 kWh). Rate 180 summer delivery is $0.1021/kWh for the first
# 250 kWh and $0.1294/kWh above that, supply is $0.1392/kWh, and the
# fixed charge is $0.54/day:
#   base = 250*.1021 + 470*.1294 + 720*.1392 + 30*.54 = $202.77
# An EV at 30 mi/day and 0.30 kWh/mile adds 270 kWh, all above the
# 250 kWh tier, so the added cost is 270*(.1294 + .1392) = $72.52.

import pandas as pd
import pytest

from wattwise import Rate180


def _july():
    idx = pd.date_range("2026-07-01", periods=30 * 24, freq="h")
    return pd.Series(1.0, index=idx)


def test_rate180_ev_bill_matches_hand_checked_tier_math():
    out = ev_scenario(_july(), Rate180())
    assert out["bill_before"] == 202.77
    assert out["added_monthly_cost"] == 72.52
    assert out["bill_after"] == 275.29
    # $72.52 over 30 mi/day * 30 days = 900 miles.
    assert out["fuel_cost_per_mile_cents"] == 8.1


def test_rate180_solar_zeroes_exports_hourly_before_tier_math():
    # A huge system zeroes every sunlit hour (7 AM-7 PM), but the
    # 11 sunless hours each day still draw 1 kWh, so the clipped net
    # total is 330 kWh: 250*.1021 + 80*.1294 + 330*.1392 + 30*.54.
    out = solar_scenario(_july(), Rate180(), system_kw=1000.0)
    assert out["bill_before"] == 202.77
    assert out["bill_after"] == 98.01


def test_ev_fuel_cost_per_mile_scales_with_efficiency():
    # Overnight July charging is summer off-peak under Rate 194:
    # .1049 + 0.83*.1392 = $0.220436/kWh, so fuel per mile is that
    # price times the car's actual kWh/mile.
    july = _july()
    efficient = ev_scenario(july, Rate194(), kwh_per_mile=0.15)
    thirsty = ev_scenario(july, Rate194(), kwh_per_mile=0.60)
    assert efficient["fuel_cost_per_mile_cents"] == 3.3
    assert thirsty["fuel_cost_per_mile_cents"] == 13.2
    assert "0.15 kWh/mile" in efficient["assumptions"]
    assert "0.60 kWh/mile" in thirsty["assumptions"]


def test_solar_assumptions_name_the_actual_system_size():
    out = solar_scenario(_july(), Rate194(), system_kw=12.0)
    assert out["scenario"] == "12 kW rooftop solar"
    assert out["assumptions"].startswith("12 kW,")


def test_rate194_default_outputs_pinned():
    july = _july()
    solar = solar_scenario(july, Rate194())
    assert solar["bill_before"] == 197.02
    assert solar["bill_after"] == 93.03
    assert solar["monthly_saving"] == 104.0
    assert solar["monthly_gen_kwh"] == pytest.approx(872.857, abs=0.001)
    assert solar["self_consumed_pct"] == pytest.approx(42.619, abs=0.001)
    assert solar["simple_payback_years"] == 13.3
    assert solar["assumptions"].startswith("6 kW,")

    ev = ev_scenario(july, Rate194())
    assert ev["bill_before"] == 197.02
    assert ev["bill_after"] == 256.54
    assert ev["added_monthly_cost"] == 59.52
    assert ev["fuel_cost_per_mile_cents"] == 6.6
    assert ev["assumptions"].startswith("0.30 kWh/mile,")

    temp = pd.Series(30.0, index=july.index)
    hp = heat_pump_scenario(july, temp, Rate194())
    assert hp["bill_before"] == 197.02
    assert hp["bill_after"] == 402.23
    assert hp["added_monthly_cost"] == 205.2
    assert hp["extra_kwh_per_month"] == 770.0


@pytest.mark.parametrize("kwargs", [
    {"system_kw": 0.0}, {"system_kw": -6.0},
    {"system_kw": float("nan")}, {"system_kw": float("inf")},
])
def test_solar_rejects_non_positive_system_size(kwargs):
    with pytest.raises(ValueError, match="system_kw"):
        solar_scenario(_july(), Rate194(), **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"miles_per_day": 0.0}, {"miles_per_day": -30.0},
    {"kwh_per_mile": 0.0}, {"kwh_per_mile": -0.30},
    {"kwh_per_mile": float("nan")},
])
def test_ev_rejects_non_positive_parameters(kwargs):
    with pytest.raises(ValueError, match="miles_per_day|kwh_per_mile"):
        ev_scenario(_july(), Rate194(), **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"cop": 0.0}, {"cop": -3.0},
    {"heat_kwh_per_hdd": 0.0}, {"heat_kwh_per_hdd": -2.2},
    {"cop": float("inf")},
])
def test_heat_pump_rejects_non_positive_parameters(kwargs):
    july = _july()
    temp = pd.Series(30.0, index=july.index)
    with pytest.raises(ValueError, match="cop|heat_kwh_per_hdd"):
        heat_pump_scenario(july, temp, Rate194(), **kwargs)
