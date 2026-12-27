"""Bring-your-own tariff config: strict validation, exact PSEG default."""

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from wattwise import household as hh
from wattwise.rates import Rate194, Rate194History

ROOT = Path(__file__).resolve().parents[1]

FLAT = {"kind": "flat", "name": "Mine", "delivery_per_kwh": 0.11,
        "supply_per_kwh": 0.13, "daily_service_charge": 0.50}
TOU = {"kind": "tou", "name": "Mine TOU",
       "peak_delivery_per_kwh": 0.21, "offpeak_delivery_per_kwh": 0.10,
       "peak_supply_per_kwh": 0.28, "offpeak_supply_per_kwh": 0.11,
       "daily_service_charge": 0.55, "peak_start_hour": 15,
       "peak_end_hour": 19, "peak_weekdays": [0, 1, 2, 3, 4],
       "holidays": ["2026-01-01"]}


def test_example_configs_load_and_price():
    flat = hh.load_tariff_config(ROOT / "examples/tariff-flat.example.json")
    assert flat.marginal_price() == pytest.approx(0.24)
    assert flat.fixed_charge(30) == pytest.approx(15.0)
    tou = hh.load_tariff_config(ROOT / "examples/tariff-tou.example.json")
    monday_peak = dt.datetime(2026, 1, 5, 16)
    holiday_peak = dt.datetime(2026, 1, 1, 16)  # Thursday, declared holiday
    assert tou.is_peak(monday_peak)
    assert not tou.is_peak(holiday_peak)
    assert tou.marginal_price(monday_peak) == pytest.approx(0.49)
    assert tou.marginal_price(holiday_peak) == pytest.approx(0.21)


def test_pseg194_config_is_exact_default():
    tariff = hh.load_tariff_config(
        ROOT / "examples/tariff-pseg-194.example.json")
    rate = Rate194()
    for ts in [dt.datetime(2026, 7, 6, 16), dt.datetime(2026, 1, 5, 10),
               dt.datetime(2026, 7, 4, 16)]:
        assert tariff.marginal_price(ts) == rate.marginal_price(ts)
    assert tariff.fixed_charge(30) == rate.fixed_charge(30)


def test_pseg194_default_reproduces_13_bills():
    history = Rate194History()
    assert len(history.periods) == 13
    # Unrounded worst error is $0.004927 (2026-04-06), inside half
    # a cent. It rounds to $0.0049 at four decimals, which is how
    # it was previously reported; max_error no longer rounds its
    # own verdict, so the bound asserted here is the true one.
    assert history.max_error() == pytest.approx(0.004927, abs=1e-6)
    assert history.max_error() <= 0.005


def test_synthetic_second_tariff_prices_household():
    intervals = pd.DataFrame(
        {"kwh": [10.0]},
        index=pd.to_datetime(["2026-01-05T00:00:00"]))
    dataset = hh.HouseholdDataset(
        household_id="second-home", intervals=intervals,
        tariff=hh.tariff_from_spec(FLAT))
    summary = hh.summarize_household(dataset)
    assert summary["bill_estimate"]["energy_usd"] == pytest.approx(2.40)
    assert summary["bill_estimate"]["total_usd"] == pytest.approx(2.90)


@pytest.mark.parametrize("spec", [
    {**FLAT, "delivery_per_kwh": "0.11"},          # string rate
    {**FLAT, "delivery_per_kwh": True},            # boolean rate
    {**FLAT, "delivery_per_kwh": -0.01},           # negative rate
    {**FLAT, "delivery_per_kwh": float("inf")},    # non-finite rate
    {**FLAT, "tax_rate": 0.07},                    # unknown field
    {k: v for k, v in FLAT.items() if k != "name"},  # missing field
    {**FLAT, "name": "  "},                        # empty name
    {**FLAT, "schema": "wattwise-tariff-config/2"},  # wrong schema
    {**TOU, "peak_start_hour": 19, "peak_end_hour": 15},  # inverted window
    {**TOU, "peak_start_hour": 15.5},              # fractional hour
    {**TOU, "peak_weekdays": [0, 0, 1]},           # duplicate weekday
    {**TOU, "peak_weekdays": [7]},                 # weekday out of range
    {**TOU, "peak_weekdays": []},                  # empty weekdays
    {**TOU, "holidays": ["Jan 1 2026"]},           # unparseable holiday
    {**TOU, "holidays": ["2026-01-01", "2026-01-01"]},  # duplicate holiday
    {"kind": "pseg-194", "delivery_per_kwh": 0.1},  # field on built-in
    {"kind": "mystery"},                           # unknown kind
    ["not", "an", "object"],                       # non-object document
])
def test_malformed_configs_rejected_loudly(spec):
    with pytest.raises(hh.SchemaError):
        hh.tariff_from_spec(spec)


def test_load_tariff_config_file_errors(tmp_path):
    with pytest.raises(hh.SchemaError, match="cannot read"):
        hh.load_tariff_config(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(hh.SchemaError, match="not valid JSON"):
        hh.load_tariff_config(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({**FLAT, "supply_per_kwh": -1}),
                     encoding="utf-8")
    with pytest.raises(hh.SchemaError, match="wrong.json"):
        hh.load_tariff_config(wrong)
