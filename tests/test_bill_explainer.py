"""Bill anomaly explainer: exact decomposition on synthetic fixtures.

Every fixture here is synthetic and labeled as such. No measured
household data is read; the point is the arithmetic identity
(components sum to the change), the strict validation, and the
audit regressions for traps found beside the explainer.
"""

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from wattwise import household as hh
from wattwise.bill_explainer import (explain_bill_change,
                                     load_daily_temperatures)
from wattwise.cli import main as cli_main
from wattwise.decision_analysis import shapley_bill_change
from wattwise.rates import Rate180, Rate194, Rate194History
from wattwise.weather import temperature_sensitivity

TOU_BASE = hh.TimeOfUseTariff(
    name="synthetic tou base", peak_delivery_per_kwh=0.30,
    offpeak_delivery_per_kwh=0.10, peak_supply_per_kwh=0.20,
    offpeak_supply_per_kwh=0.10, daily_service_charge=0.50)
TOU_NEW = hh.TimeOfUseTariff(
    name="synthetic tou new", peak_delivery_per_kwh=0.35,
    offpeak_delivery_per_kwh=0.12, peak_supply_per_kwh=0.25,
    offpeak_supply_per_kwh=0.10, daily_service_charge=0.55)


def synthetic_hourly(start, days, offpeak_kwh=0.5, peak_kwh=1.0):
    """Synthetic hourly intervals: flat off-peak, heavier peak."""
    index = pd.date_range(start, periods=days * 24, freq="h")
    values = [
        peak_kwh if ts.weekday() < 5 and 15 <= ts.hour < 19
        else offpeak_kwh
        for ts in index
    ]
    return pd.DataFrame({"kwh": values}, index=index)


def test_components_sum_to_modeled_change_with_all_factors_moving():
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 35, offpeak_kwh=0.6,
                               peak_kwh=1.6)
    result = explain_bill_change(baseline, current, TOU_BASE, TOU_NEW)
    total = result.current["modeled_bill_usd"] \
        - result.baseline["modeled_bill_usd"]
    assert sum(result.components_usd.values()) == pytest.approx(
        total, abs=1e-9)
    assert result.modeled_change_usd == pytest.approx(total)
    # Every factor moved in the expensive direction.
    for component in ("period_length", "daily_usage_intensity",
                      "peak_timing", "energy_rates", "fixed_charge"):
        assert result.components_usd[component] > 0, component
    assert result.current["is_spike"] is True
    payload = result.to_dict()
    assert payload["components_sum_usd"] == pytest.approx(
        payload["total_change_usd"], abs=1e-9)
    drivers = payload["drivers_ranked"]
    assert [abs(d["usd"]) for d in drivers] == sorted(
        (abs(d["usd"]) for d in drivers), reverse=True)


def test_usage_only_change_attributes_nothing_to_rates_or_fixed():
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 28, offpeak_kwh=1.0,
                               peak_kwh=2.0)
    result = explain_bill_change(baseline, current, TOU_BASE)
    assert result.components_usd["energy_rates"] == pytest.approx(0.0)
    assert result.components_usd["fixed_charge"] == pytest.approx(0.0)
    assert result.components_usd["period_length"] == pytest.approx(0.0)
    assert result.components_usd["daily_usage_intensity"] > 0
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)


def test_counterfactual_repricings_match_energy_on_the_diagonal():
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 28, peak_kwh=2.0)
    result = explain_bill_change(baseline, current, TOU_BASE, TOU_NEW)
    matrix = result.counterfactuals_usd[
        "energy_usd_by_usage_and_prices"]
    assert matrix["baseline_usage_at_baseline_prices"] == pytest.approx(
        result.baseline["energy_usd"])
    assert matrix["current_usage_at_current_prices"] == pytest.approx(
        result.current["energy_usd"])
    # Current usage at old prices is cheaper than at new prices.
    assert matrix["current_usage_at_baseline_prices"] \
        < matrix["current_usage_at_current_prices"]


def test_flat_tariffs_report_timing_not_separable():
    flat = hh.FlatTariff(name="synthetic flat", delivery_per_kwh=0.11,
                         supply_per_kwh=0.13, daily_service_charge=0.50)
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 28, peak_kwh=3.0)
    result = explain_bill_change(baseline, current, flat)
    assert result.components_usd["peak_timing"] == pytest.approx(0.0)
    assert result.baseline["peak_share"] is None
    assert any("not separable" in note for note in result.notes)
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)


def test_billed_amounts_add_residual_and_sum_to_billed_change():
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 28, peak_kwh=2.0)
    plain = explain_bill_change(baseline, current, TOU_BASE)
    billed = explain_bill_change(
        baseline, current, TOU_BASE,
        baseline_billed_usd=plain.baseline["modeled_bill_usd"] + 10.0,
        current_billed_usd=plain.current["modeled_bill_usd"] + 14.0)
    assert billed.total_change_basis == "billed"
    assert billed.components_usd["unexplained_residual"] \
        == pytest.approx(4.0)
    assert sum(billed.components_usd.values()) == pytest.approx(
        billed.total_change_usd, abs=1e-9)
    with pytest.raises(ValueError, match="both periods"):
        explain_bill_change(baseline, current, TOU_BASE,
                            baseline_billed_usd=100.0)


def test_zero_usage_and_weekend_only_periods_stay_exact():
    baseline = synthetic_hourly("2026-01-05", 28)
    zero = synthetic_hourly("2026-02-02", 28, offpeak_kwh=0.0,
                            peak_kwh=0.0)
    result = explain_bill_change(baseline, zero, TOU_BASE)
    assert result.current["peak_share"] is None
    assert result.current["modeled_bill_usd"] == pytest.approx(14.0)
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)

    weekend = synthetic_hourly("2026-01-03", 2)  # Sat-Sun, no peak
    result = explain_bill_change(weekend, baseline, TOU_BASE,
                                 baseline_days=2, current_days=28)
    assert result.baseline["peak_price_basis"] \
        == "assumed_equal_to_other_bucket"
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)


def test_peak_definition_change_is_visible_not_behavior():
    shifted = hh.TimeOfUseTariff(
        name="synthetic tou shifted", peak_delivery_per_kwh=0.30,
        offpeak_delivery_per_kwh=0.10, peak_supply_per_kwh=0.20,
        offpeak_supply_per_kwh=0.10, daily_service_charge=0.50,
        peak_start_hour=17, peak_end_hour=21)
    usage = synthetic_hourly("2026-01-05", 28, peak_kwh=2.0)
    result = explain_bill_change(usage, usage, TOU_BASE, shifted)
    views = result.peak_share_views
    # Same usage: decomposition shares (current definition) match,
    # own-definition shares differ. The window moved, not behavior.
    assert views["baseline"]["decomposition_peak_share"] \
        == pytest.approx(views["current"]["decomposition_peak_share"])
    assert views["baseline"]["own_tariff_peak_share"] \
        != pytest.approx(views["current"]["own_tariff_peak_share"])
    assert result.components_usd["peak_timing"] == pytest.approx(0.0)
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)


def _weather_fixture():
    """Synthetic daily load = 10 + 0.8 * CDD, plus a residual jump."""
    base_dates = pd.date_range("2026-07-06", periods=28, freq="D")
    base_temps = pd.Series(
        [70.0 + (i % 10) * 2.0 for i in range(28)],
        index=base_dates, name="temp_f")
    base_daily = 10.0 + 0.8 * (base_temps - 65.0)
    current_dates = pd.date_range("2026-08-03", periods=28, freq="D")
    current_temps = pd.Series([90.0] * 28, index=current_dates,
                              name="temp_f")
    current_daily = pd.Series(
        [10.0 + 0.8 * 25.0 + 3.0] * 28, index=current_dates)

    def hourly(daily):
        index = pd.date_range(daily.index[0], periods=28 * 24, freq="h")
        values = np.repeat(daily.to_numpy() / 24.0, 24)
        return pd.DataFrame({"kwh": values}, index=index)

    return (hourly(base_daily), hourly(current_daily),
            base_temps, current_temps)


def test_weather_fit_uses_baseline_only_and_splits_intensity():
    baseline, current, base_temps, current_temps = _weather_fixture()
    result = explain_bill_change(
        baseline, current, TOU_BASE,
        baseline_daily_temps_f=base_temps,
        current_daily_temps_f=current_temps)
    weather = result.weather
    assert weather["status"] == "baseline_fit"
    assert weather["cooling_kwh_per_cdd"] == pytest.approx(0.8, abs=1e-6)
    assert weather["heating_kwh_per_hdd"] is None
    # Weather predicts part of the jump; the planted +3 kWh/day
    # residual is reported as residual, not absorbed into weather.
    assert weather["residual_delta_kwh_per_day"] == pytest.approx(
        3.0, abs=1e-6)
    assert weather["weather_expected_delta_kwh_per_day"] \
        + weather["residual_delta_kwh_per_day"] == pytest.approx(
            weather["actual_intensity_delta_kwh_per_day"])
    # Weather is a sub-decomposition: dollar components still sum
    # to the modeled change with no weather dollar component.
    assert "weather" not in result.components_usd
    assert sum(result.components_usd.values()) == pytest.approx(
        result.modeled_change_usd, abs=1e-9)


def test_weather_short_baseline_is_descriptive_only():
    baseline = synthetic_hourly("2026-07-06", 7)
    current = synthetic_hourly("2026-07-13", 7, peak_kwh=2.0)
    temps = lambda start: pd.Series(  # noqa: E731
        [85.0] * 7, index=pd.date_range(start, periods=7, freq="D"))
    result = explain_bill_change(
        baseline, current, TOU_BASE,
        baseline_daily_temps_f=temps("2026-07-06"),
        current_daily_temps_f=temps("2026-07-13"))
    assert result.weather["status"] == "descriptive_only"
    assert "cooling_kwh_per_cdd" not in result.weather


def test_weather_partial_day_is_unavailable_not_filled():
    baseline, current, base_temps, current_temps = _weather_fixture()
    partial = current.iloc[:-1]
    result = explain_bill_change(
        baseline, partial, TOU_BASE,
        baseline_daily_temps_f=base_temps,
        current_daily_temps_f=current_temps)
    assert result.weather["status"] == "unavailable"
    assert "partial day" in result.weather["reason"]


def test_strict_validation_rejects_coercion_traps():
    baseline = synthetic_hourly("2026-01-05", 7)
    current = synthetic_hourly("2026-01-12", 7)

    tz = baseline.copy()
    tz.index = tz.index.tz_localize("America/New_York")
    with pytest.raises(ValueError, match="UTC offset"):
        explain_bill_change(tz, current, TOU_BASE)

    dup = pd.concat([baseline, baseline.iloc[:1]]).sort_index()
    with pytest.raises(ValueError, match="duplicate"):
        explain_bill_change(dup, current, TOU_BASE)

    negative = baseline.copy()
    negative.iloc[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        explain_bill_change(negative, current, TOU_BASE)

    strings = baseline.copy()
    strings["kwh"] = strings["kwh"].astype(str)
    with pytest.raises(ValueError, match="not coerced"):
        explain_bill_change(strings, current, TOU_BASE)

    for bad_days in (True, 28.5, 0, -3, "28"):
        with pytest.raises(ValueError, match="days"):
            explain_bill_change(baseline, current, TOU_BASE,
                                baseline_days=bad_days)

    temps = pd.Series([70.0] * 6,
                      index=pd.date_range("2026-01-05", periods=6,
                                          freq="D"))
    full = pd.Series([70.0] * 7,
                     index=pd.date_range("2026-01-12", periods=7,
                                         freq="D"))
    with pytest.raises(ValueError, match="exactly the interval dates"):
        explain_bill_change(baseline, current, TOU_BASE,
                            baseline_daily_temps_f=temps,
                            current_daily_temps_f=full)


class _NegativePriceTariff:
    name = "synthetic negative"

    def marginal_price(self, timestamp):
        return -0.10

    def fixed_charge(self, days):
        return 0.5 * days


class _StringPeakTariff:
    name = "synthetic string peak"

    def marginal_price(self, timestamp):
        return 0.20

    def fixed_charge(self, days):
        return 0.5 * days

    def is_peak(self, timestamp):
        return "yes"


def test_custom_tariff_traps_rejected():
    baseline = synthetic_hourly("2026-01-05", 7)
    with pytest.raises(ValueError, match="nonnegative"):
        explain_bill_change(baseline, baseline, _NegativePriceTariff())
    with pytest.raises(ValueError, match="boolean"):
        explain_bill_change(baseline, baseline, _StringPeakTariff())


def test_explanation_is_deterministic():
    baseline = synthetic_hourly("2026-01-05", 28)
    current = synthetic_hourly("2026-02-02", 28, peak_kwh=1.7)
    first = explain_bill_change(baseline, current, TOU_BASE, TOU_NEW)
    second = explain_bill_change(baseline, current, TOU_BASE, TOU_NEW)
    assert first.to_dict() == second.to_dict()


def test_load_daily_temperatures_strict(tmp_path):
    good = tmp_path / "temps.csv"
    good.write_text("date,temp_f\n2026-01-05,40.5\n2026-01-06,41\n")
    series = load_daily_temperatures(good)
    assert list(series) == [40.5, 41.0]
    for text in ("date,temp_f\n2026-01-05,true\n",
                 "date,temp_f\n2026-01-05,\n",
                 "date,temp_f\n2026-01-05,40\n2026-01-05,41\n",
                 "date,temp_c\n2026-01-05,4\n",
                 "date,temp_f\nJan 5 2026,40\n"):
        bad = tmp_path / "bad.csv"
        bad.write_text(text)
        with pytest.raises(ValueError):
            load_daily_temperatures(bad)


def _write_intervals(frame, path):
    out = frame.reset_index(names="timestamp")
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out.to_csv(path, index=False)


def test_cli_explain_bill_end_to_end_synthetic(tmp_path, capsys):
    baseline, current, base_temps, current_temps = _weather_fixture()
    _write_intervals(baseline, tmp_path / "baseline.csv")
    _write_intervals(current, tmp_path / "current.csv")
    for name, temps in (("base_temps", base_temps),
                        ("current_temps", current_temps)):
        pd.DataFrame({
            "date": temps.index.strftime("%Y-%m-%d"),
            "temp_f": temps.to_numpy(),
        }).to_csv(tmp_path / f"{name}.csv", index=False)
    tariff = {"kind": "tou", "name": "synthetic cli tou",
              "peak_delivery_per_kwh": 0.30,
              "offpeak_delivery_per_kwh": 0.10,
              "peak_supply_per_kwh": 0.20,
              "offpeak_supply_per_kwh": 0.10,
              "daily_service_charge": 0.50}
    (tmp_path / "tariff.json").write_text(json.dumps(tariff))
    code = cli_main([
        "explain-bill",
        "--baseline-intervals", str(tmp_path / "baseline.csv"),
        "--current-intervals", str(tmp_path / "current.csv"),
        "--tariff-json", str(tmp_path / "tariff.json"),
        "--baseline-temps", str(tmp_path / "base_temps.csv"),
        "--current-temps", str(tmp_path / "current_temps.csv"),
        "--provenance", "demo",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "wattwise-bill-explanation/1"
    assert payload["weather"]["status"] == "baseline_fit"
    assert sum(payload["components_usd"].values()) == pytest.approx(
        payload["total_change_usd"], abs=1e-9)
    assert payload["provenance"]["kind"] == "demo"


def test_cli_tariff_combinations_fail_loudly(tmp_path):
    intervals = tmp_path / "intervals.csv"
    _write_intervals(synthetic_hourly("2026-01-05", 2), intervals)
    tariff = tmp_path / "tariff.json"
    tariff.write_text(json.dumps(
        {"kind": "flat", "name": "synthetic", "delivery_per_kwh": 0.1,
         "supply_per_kwh": 0.1, "daily_service_charge": 0.5}))
    # Both tariff sources: previously one was silently dropped.
    with pytest.raises(SystemExit) as exc:
        cli_main(["household", "--id", "home-a",
                  "--intervals", str(intervals),
                  "--tariff-json", str(tariff),
                  "--tariff", "pseg-194"])
    assert exc.value.code == 2
    # Supply rate with no built-in tariff to apply it to.
    with pytest.raises(SystemExit):
        cli_main(["household", "--id", "home-a",
                  "--intervals", str(intervals),
                  "--tariff-json", str(tariff),
                  "--supply-rate", "0.20"])
    # Negative supply rate.
    with pytest.raises(SystemExit):
        cli_main(["household", "--id", "home-a",
                  "--intervals", str(intervals),
                  "--tariff", "pseg-194", "--supply-rate", "-1"])
    # Per-period and shared tariffs together.
    with pytest.raises(SystemExit):
        cli_main(["explain-bill",
                  "--baseline-intervals", str(intervals),
                  "--current-intervals", str(intervals),
                  "--tariff-json", str(tariff),
                  "--baseline-tariff-json", str(tariff),
                  "--current-tariff-json", str(tariff)])


# --- Audit regressions: traps confirmed on main beside this unit ---

def test_direct_tariff_construction_rejects_coercion():
    with pytest.raises(ValueError):
        hh.FlatTariff(name="", delivery_per_kwh=0.11,
                      supply_per_kwh=0.13, daily_service_charge=0.50)
    with pytest.raises(ValueError):
        hh.FlatTariff(name="x", delivery_per_kwh="0.11",
                      supply_per_kwh=0.13, daily_service_charge=0.50)
    with pytest.raises(ValueError):
        hh.FlatTariff(name="x", delivery_per_kwh=0.11,
                      supply_per_kwh=True, daily_service_charge=0.50)
    flat = hh.FlatTariff(name="x", delivery_per_kwh=0.11,
                         supply_per_kwh=0.13, daily_service_charge=0.50)
    with pytest.raises(ValueError):
        flat.energy_charge(-10)
    with pytest.raises(ValueError):
        flat.fixed_charge(-2)
    with pytest.raises(ValueError):
        flat.fixed_charge(2.5)
    with pytest.raises(ValueError):
        hh.TimeOfUseTariff(
            name="x", peak_delivery_per_kwh=0.2,
            offpeak_delivery_per_kwh=0.1, peak_supply_per_kwh=0.2,
            offpeak_supply_per_kwh=0.1, daily_service_charge=0.5,
            peak_start_hour=15.5, peak_end_hour=19)


def test_pseg_rates_reject_negative_and_coerced_inputs():
    when = dt.datetime(2026, 1, 5, 10)
    with pytest.raises(ValueError):
        Rate194(supply_rate=-1)
    with pytest.raises(ValueError):
        Rate194(supply_rate="0.14")
    with pytest.raises(ValueError):
        Rate194().energy_charge(-5, when)
    with pytest.raises(ValueError):
        Rate194().fixed_charge(-3)
    with pytest.raises(ValueError):
        Rate180(supply_rate=float("nan"))
    with pytest.raises(ValueError):
        Rate180().energy_charge(100, summer="yes")
    # Valid pricing is unchanged.
    assert Rate194().fixed_charge(30) == pytest.approx(16.20)


def test_household_loaders_reject_offsets_booleans_and_bill_times(tmp_path):
    tz = tmp_path / "tz.csv"
    tz.write_text("timestamp,kwh\n2026-01-05T00:00:00+05:00,1\n")
    with pytest.raises(hh.SchemaError, match="UTC offset"):
        hh.load_household_intervals(tz)
    boolean = tmp_path / "bool.csv"
    boolean.write_text("timestamp,kwh\n2026-01-05T00:00:00,true\n")
    with pytest.raises(hh.SchemaError, match="boolean"):
        hh.load_household_intervals(boolean)
    timed = tmp_path / "bills.csv"
    timed.write_text(
        "period_start,period_end,kwh,bill_usd\n"
        "2026-01-01T12:00:00,2026-01-31T12:00:00,100,50\n")
    with pytest.raises(hh.SchemaError, match="calendar date"):
        hh.load_household_bills(timed)
    empty = tmp_path / "empty.csv"
    empty.write_text("period_start,period_end,kwh,bill_usd\n")
    with pytest.raises(hh.SchemaError, match="no rows"):
        hh.load_household_bills(empty)
    # Blank billed values remain allowed, as documented.
    blank = tmp_path / "blank.csv"
    blank.write_text(
        "period_start,period_end,kwh,bill_usd\n2026-01-01,2026-02-01,,\n")
    frame = hh.load_household_bills(blank)
    assert pd.isna(frame.iloc[0]["kwh"])


def test_household_dataset_rejects_object_kwh_and_extra_columns():
    index = pd.to_datetime(["2026-01-05", "2026-01-06"])
    flat = hh.FlatTariff(name="x", delivery_per_kwh=0.1,
                         supply_per_kwh=0.1, daily_service_charge=0.5)
    with pytest.raises(hh.SchemaError):
        hh.HouseholdDataset(
            "home-a",
            pd.DataFrame({"kwh": ["1", "2"]}, index=index), flat)
    with pytest.raises(hh.SchemaError):
        hh.HouseholdDataset(
            "home-a",
            pd.DataFrame({"kwh": [1.0, 2.0], "extra": [9, 9]},
                         index=index), flat)
    with pytest.raises(hh.SchemaError):
        hh.HouseholdDataset(
            "home-a",
            pd.DataFrame({"kwh": [1.0, 2.0]}, index=index), object())


def test_shapley_bill_change_zero_and_impossible_bills():
    base = dict(kwh=100, peak_kwh=20, peak_price=0.5,
                offpeak_price=0.2, basic_usd=15, mfc_usd=1, der_usd=1,
                other_taxes_usd=5)
    zero = {**base, "kwh": 0, "peak_kwh": 0}
    result = shapley_bill_change(zero, base)
    expected = (100 * (0.2 * 0.5 + 0.8 * 0.2) + 22) - 22
    assert sum(result.values()) == pytest.approx(expected)
    with pytest.raises(ValueError, match="exceeds"):
        shapley_bill_change(base, {**base, "peak_kwh": 150})
    with pytest.raises(ValueError, match="nonnegative"):
        shapley_bill_change(base, {**base, "kwh": -10, "peak_kwh": -5})


def test_measured_history_error_is_unrounded():
    history = Rate194History()
    assert len(history.periods) == 13
    worst = max(history.validation_report(),
                key=lambda row: abs(row["error"]))
    assert worst["bill_date"] == "2026-04-06"
    assert abs(worst["error"]) == pytest.approx(0.004927, abs=1e-6)
    assert history.max_error() == pytest.approx(
        abs(worst["error"]), abs=1e-12)
    assert history.max_error() <= 0.005


def test_weather_sensitivity_reported_slopes_match_fitted():
    index = pd.date_range("2026-07-01", periods=20, freq="D")
    temp = pd.Series([70.0 + i for i in range(20)], index=index)
    # Load falls as temperature rises: the bounded fit must report
    # a zero cooling slope and fitted values from that same model.
    kwh = pd.Series([50.0 - 0.5 * i for i in range(20)], index=index)
    out = temperature_sensitivity(kwh, temp)
    assert out["cooling_kwh_per_cdd"] == pytest.approx(0.0)
    assert out["heating_kwh_per_hdd"] == pytest.approx(0.0)
    fitted = out["daily"]["fitted"].to_numpy()
    assert fitted == pytest.approx(
        np.full(20, out["base_kwh_per_day"]))
    assert out["r_squared"] == pytest.approx(0.0, abs=1e-9)
