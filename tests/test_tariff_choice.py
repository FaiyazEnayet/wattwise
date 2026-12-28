"""Tariff choice with the exact bill reproduction guard.

All fixtures are synthetic and constructed in this file; no measured
household data is read. The current tariff's bills are computed from
the same declared rates the guard checks, so a passing guard is an
exact reproduction, and a failing guard is a deliberately
misdeclared tariff.
"""

import json

import numpy as np
import pandas as pd
import pytest

from wattwise import household as hh
from wattwise.cli import main as cli_main
from wattwise.tariff_choice import compare_tariffs

# Four 30-day periods of hourly intervals starting Monday 2026-01-05.
# Peak-hour (15:00-19:00 weekday) use is heavier in the first two
# periods and lighter in the last two, so the flat and time-of-use
# tariffs each win some periods.
PERIODS = [(pd.Timestamp("2026-01-05") + pd.Timedelta(days=30 * i),
            pd.Timestamp("2026-01-05") + pd.Timedelta(days=30 * (i + 1)))
           for i in range(4)]


def make_intervals(peak_kwh_by_period=(2.0, 2.0, 0.2, 0.2)):
    stamps, values = [], []
    for (start, end), peak_kwh in zip(PERIODS, peak_kwh_by_period):
        for ts in pd.date_range(start, end - pd.Timedelta(hours=1),
                                freq="h"):
            stamps.append(ts)
            is_peak = ts.weekday() < 5 and 15 <= ts.hour < 19
            values.append(peak_kwh if is_peak else 0.5)
    return pd.DataFrame({"kwh": values},
                        index=pd.DatetimeIndex(stamps))


FLAT = hh.FlatTariff("Flat current", 0.10, 0.10, 0.50)       # $0.20/kWh
TOU = hh.TimeOfUseTariff("TOU candidate", 0.20, 0.05, 0.20, 0.05,
                         0.50)                                # .40/.10
CHEAP_FLAT = hh.FlatTariff("Cheap flat", 0.05, 0.05, 0.50)   # $0.10/kWh


def bills_for(intervals, tariff, periods=PERIODS, extra_usd=0.0):
    rows = []
    for start, end in periods:
        seg = intervals[(intervals.index >= start)
                        & (intervals.index < end)]
        energy = float((seg["kwh"] * hh._price_series(seg, tariff)).sum())
        rows.append({
            "period_start": start, "period_end": end,
            "kwh": float(seg["kwh"].sum()),
            "bill_usd": round(energy + tariff.fixed_charge(
                (end - start).days) + extra_usd, 2),
        })
    return pd.DataFrame(rows)


def test_guard_passes_and_cheaper_candidate_recommended():
    iv = make_intervals()
    result = compare_tariffs(iv, [FLAT, CHEAP_FLAT],
                             bills=bills_for(iv, FLAT))
    report = result.to_dict()
    assert result.guard_status == "passed"
    assert report["guard"]["periods_checked"] == 4
    assert report["guard"]["max_abs_error_usd"] <= 0.005
    assert result.recommendation == "Cheap flat"
    rows = {r["name"]: r for r in report["tariffs"]}
    assert rows["Cheap flat"]["savings_vs_current_usd"] > 0
    assert rows["Cheap flat"]["period_wins"] == 4
    assert rows["Flat current"]["worst_period_regret_usd"] > 0
    assert report["cheapest_total"] == "Cheap flat"
    assert report["minimax_regret_tariff"] == "Cheap flat"
    assert report["leave_one_period_out"] == {
        "windows": 4, "winner_unchanged": 4}
    boot = report["period_bootstrap"]
    assert boot["winner_frequency"]["Cheap flat"] == 1.0
    assert boot["winner_savings_vs_current_usd_percentiles"]["p5"] > 0


def test_guard_failure_withholds_recommendation():
    iv = make_intervals()
    # Bills carry $25 per period the declared tariff cannot explain:
    # a misdeclared rate or unmodeled charges. No verdict may ship.
    bills = bills_for(iv, FLAT, extra_usd=25.0)
    result = compare_tariffs(iv, [FLAT, CHEAP_FLAT], bills=bills)
    assert result.guard_status == "failed"
    assert result.recommendation is None
    assert "Withheld" in result.to_dict()["verdict"]
    # The numbers are still present, labeled by the failed guard.
    assert result.to_dict()["cheapest_total"] == "Cheap flat"
    # Declaring a tolerance that covers the unmodeled charge is the
    # honest way back to a verdict.
    declared = compare_tariffs(iv, [FLAT, CHEAP_FLAT], bills=bills,
                               tolerance_usd=25.01)
    assert declared.guard_status == "passed"
    assert declared.recommendation == "Cheap flat"


def test_no_bills_is_unverified_not_silent():
    iv = make_intervals()
    result = compare_tariffs(iv, [FLAT, CHEAP_FLAT])
    report = result.to_dict()
    assert result.guard_status == "unverified"
    assert report["basis"].startswith("observed interval span")
    assert result.recommendation == "Cheap flat"
    assert "unverified" in report["verdict"]


def test_stay_verdict_when_current_is_cheapest():
    iv = make_intervals()
    result = compare_tariffs(iv, [CHEAP_FLAT, FLAT],
                             bills=bills_for(iv, CHEAP_FLAT))
    assert result.recommendation == "Cheap flat"
    assert result.to_dict()["verdict"].startswith("Stay on Cheap flat")


def test_partial_period_excluded_never_priced():
    iv = make_intervals()
    # Drop a day inside the second period: it must be excluded with
    # its coverage, and totals must cover three periods only.
    hole = (iv.index >= "2026-02-10") & (iv.index < "2026-02-11")
    gappy = iv[~hole]
    result = compare_tariffs(gappy, [FLAT, CHEAP_FLAT],
                             bills=bills_for(iv, FLAT))
    report = result.to_dict()
    assert report["scored_periods"] == 3
    assert len(report["excluded_periods"]) == 1
    excluded = report["excluded_periods"][0]
    assert excluded["coverage"]["complete"] is False
    assert excluded["coverage"]["missing_intervals"] == 24
    assert result.guard_status == "passed"
    full = compare_tariffs(iv, [FLAT, CHEAP_FLAT],
                           bills=bills_for(iv, FLAT)).to_dict()
    assert report["scored_days"] == full["scored_days"] - 30


def test_no_fully_covered_period_refused():
    iv = make_intervals()
    bills = bills_for(iv, FLAT, periods=[
        (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-31"))])
    with pytest.raises(hh.SchemaError, match="fully covered"):
        compare_tariffs(iv, [FLAT, CHEAP_FLAT], bills=bills)


def test_regret_break_evens_and_price_scales_are_exact():
    iv = make_intervals()
    report = compare_tariffs(iv, [FLAT, TOU],
                             bills=bills_for(iv, FLAT)).to_dict()
    rows = {r["name"]: r for r in report["tariffs"]}
    # Each tariff wins the periods shaped for it.
    assert rows["Flat current"]["period_wins"] == 2
    assert rows["TOU candidate"]["period_wins"] == 2
    # Break-even scale: scaling the candidate energy prices by it
    # ties the totals exactly, fixed charges untouched.
    scale = rows["TOU candidate"][
        "break_even_energy_price_scale_vs_current"]
    tied = scale * rows["TOU candidate"]["energy_usd"] \
        + rows["TOU candidate"]["fixed_usd"]
    assert tied == pytest.approx(rows["Flat current"]["total_usd"])
    # Price-scale grid is the same linear identity at declared points.
    grid = rows["TOU candidate"]["total_usd_at_energy_price_scales"]
    assert grid["1.0"] == pytest.approx(rows["TOU candidate"]["total_usd"])
    assert grid["0.8"] == pytest.approx(
        0.8 * rows["TOU candidate"]["energy_usd"]
        + rows["TOU candidate"]["fixed_usd"])
    # Usage break-even, when present, ties the totals too.
    usage = rows["TOU candidate"]["break_even_usage_scale_vs_current"]
    if usage is not None:
        assert usage * rows["TOU candidate"]["energy_usd"] \
            + rows["TOU candidate"]["fixed_usd"] == pytest.approx(
                usage * rows["Flat current"]["energy_usd"]
                + rows["Flat current"]["fixed_usd"])


def test_bootstrap_is_deterministic():
    iv = make_intervals()
    a = compare_tariffs(iv, [FLAT, TOU],
                        bills=bills_for(iv, FLAT)).to_dict()
    b = compare_tariffs(iv, [FLAT, TOU],
                        bills=bills_for(iv, FLAT)).to_dict()
    assert a["period_bootstrap"] == b["period_bootstrap"]
    freq = a["period_bootstrap"]["winner_frequency"]
    assert sum(freq.values()) == pytest.approx(1.0)


def test_validation_refuses_silent_coercion():
    iv = make_intervals()
    with pytest.raises(hh.SchemaError, match="at least two"):
        compare_tariffs(iv, [FLAT])
    with pytest.raises(hh.SchemaError, match="unique"):
        compare_tariffs(iv, [FLAT, hh.FlatTariff("Flat current",
                                                 0.1, 0.1, 0.5)])
    with pytest.raises(hh.SchemaError, match="current_index"):
        compare_tariffs(iv, [FLAT, TOU], current_index=2)
    with pytest.raises(hh.SchemaError, match="tolerance_usd"):
        compare_tariffs(iv, [FLAT, TOU], tolerance_usd="0.01")
    with pytest.raises(hh.SchemaError, match="tolerance_usd"):
        compare_tariffs(iv, [FLAT, TOU], tolerance_usd=float("nan"))
    bad = iv.copy()
    bad["kwh"] = bad["kwh"].astype(str)
    with pytest.raises(hh.SchemaError, match="numeric"):
        compare_tariffs(bad, [FLAT, TOU])

    class NegativeFixed:
        name = "Negative fixed"

        def marginal_price(self, timestamp=None):
            return 0.1

        def fixed_charge(self, days):
            return -1.0

    with pytest.raises(hh.SchemaError, match="fixed charge"):
        compare_tariffs(iv, [FLAT, NegativeFixed()])


def test_cli_tariff_choice(tmp_path, capsys):
    iv = make_intervals()
    intervals_csv = tmp_path / "intervals.csv"
    iv.assign(timestamp=iv.index.strftime("%Y-%m-%dT%H:%M:%S"))[
        ["timestamp", "kwh"]].to_csv(intervals_csv, index=False)
    bills_csv = tmp_path / "bills.csv"
    bills = bills_for(iv, FLAT)
    bills.assign(
        period_start=bills["period_start"].dt.strftime("%Y-%m-%d"),
        period_end=bills["period_end"].dt.strftime("%Y-%m-%d"),
    ).to_csv(bills_csv, index=False)
    current_json = tmp_path / "current.json"
    current_json.write_text(json.dumps({
        "kind": "flat", "name": "Flat current",
        "delivery_per_kwh": 0.10, "supply_per_kwh": 0.10,
        "daily_service_charge": 0.50}))
    candidate_json = tmp_path / "candidate.json"
    candidate_json.write_text(json.dumps({
        "kind": "flat", "name": "Cheap flat",
        "delivery_per_kwh": 0.05, "supply_per_kwh": 0.05,
        "daily_service_charge": 0.50}))
    out = tmp_path / "choice.json"
    assert cli_main([
        "tariff-choice", "--intervals", str(intervals_csv),
        "--bills", str(bills_csv),
        "--current-tariff-json", str(current_json),
        "--candidate-tariff-json", str(candidate_json),
        "--provenance", "demo", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["guard"]["status"] == "passed"
    assert report["recommendation"] == "Cheap flat"
    assert report["provenance"]["kind"] == "demo"


# Audit regressions in the touched household path.


def test_ambiguous_locale_timestamp_refused(tmp_path):
    path = tmp_path / "intervals.csv"
    path.write_text("timestamp,kwh\n01/02/2026,1.0\n")
    with pytest.raises(hh.SchemaError, match="not ISO"):
        hh.load_household_intervals(path)
    path.write_text(
        "timestamp,kwh\n2026-01-02,1.0\n2026-01-03T00:00:00,2.0\n")
    frame = hh.load_household_intervals(path)
    assert list(frame["kwh"]) == [1.0, 2.0]


def test_nat_has_no_peak_status():
    with pytest.raises(ValueError, match="NaT"):
        TOU.is_peak(pd.NaT)
    with pytest.raises(ValueError, match="NaT"):
        hh.rate194_tariff().marginal_price(pd.NaT)


def test_summary_reports_coverage_and_nulls_partial_reconstruction():
    iv = make_intervals()
    hole = (iv.index >= "2026-02-10") & (iv.index < "2026-02-11")
    dataset = hh.HouseholdDataset(
        household_id="synthetic-home", intervals=iv[~hole],
        tariff=FLAT, bills=bills_for(iv, FLAT))
    summary = hh.summarize_household(dataset)
    assert summary["coverage"]["complete"] is False
    assert summary["coverage"]["missing_intervals"] == 24
    partial = summary["bill_reconciliation"][1]
    assert partial["coverage_complete"] is False
    assert partial["reconstructed_usd"] is None
    assert partial["difference_pct"] is None
    complete = summary["bill_reconciliation"][0]
    assert complete["coverage_complete"] is True
    assert complete["reconstruction_difference_usd"] == pytest.approx(
        0.0, abs=0.005)


def test_zero_coverage_period_is_not_reconstructed():
    iv = make_intervals()
    bills = pd.DataFrame({
        "period_start": [pd.Timestamp("2025-01-01")],
        "period_end": [pd.Timestamp("2025-01-31")],
        "kwh": [100.0], "bill_usd": [50.0]})
    dataset = hh.HouseholdDataset(
        household_id="synthetic-home", intervals=iv, tariff=FLAT,
        bills=bills)
    entry = hh.summarize_household(dataset)["bill_reconciliation"][0]
    assert entry["coverage_pct"] == 0.0
    assert entry["reconstructed_usd"] is None
