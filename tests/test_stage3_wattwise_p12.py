"""Stage 3 wattwise P12: CPU-grade performance engineering.

Pins:
- The holiday calendar is built once per date range and reused: repeated
  `peak_mask` calls over the same range return identical masks and hit
  the cache instead of rebuilding the calendar.
- The report build reuses one peak mask and one overnight mask over the
  full history and accumulates per-day sums in index order, instead of
  rescanning all intervals and rebuilding the holiday calendar for
  every day. The rebuilt report matches the original committed report
  section by section (canonical hashes recorded before the change),
  with spot values checked exactly.
- `predict_daily` only computes the 28-day fallback median when a
  lagged day is actually missing; the eager default argument used to
  run a median over every lag lookup.
- The load-shifting optimizer still returns its known optima (LP and
  MILP on toy fixtures).
- The deterministic benchmark script (`evaluation/benchmark_runtime.py`)
  runs end to end on the real public data, reports wall time, peak
  memory, platform and output equivalence, and makes no unmeasured
  speed claim: its output contains no "faster" or "speedup" wording.

The golden hashes below were recorded from the committed
`demo/analysis.json` before this change. They are hashes over the
canonical JSON bytes of each section, so they pin every published
number to the repo's own canonical precision.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wattwise import decision_analysis as da

ROOT = Path(__file__).resolve().parents[1]

GOLDEN = {
    "daily": "407493f114de5b3497900d827e494c27dedf06271fd38d0c93d74fa1ae08d84b",
    "tariffs": "5a10b94c223b4c2409a1a0bf1351ebca4921a48a85b27e5aed7509f3be2989f7",
    "bills": "5cf814d6cf81201e7554d42dcff5d8193b13391359fb8d950fd541a53385ccd2",
    "summary": "aa7760a14562afc6d170ccc0cc7240b27e8aa4edaa7f15cc77ecb4c7f7348bb3",
    "shapes": "fcfd3a5d55777b1d52cc6500a6dbe1353506508cea93ac05bb35733057f28f87",
    "forecast.models": "4bc17ec4451e3690f6e9bcbee4b643a04f3986cc289ec17c524ed48385909eb4",
    "forecast.horizon_results": "a3d656c1246ca5777f81e83cab6921fd0c9f9e7df6e5af60a06ae436f379abca",
    "forecast.holdout": "22938d3dd7f20ce65fcb8564ecdfeff4ab569db2f3cb05f356a85ef0967d87c4",
    "weather.core": "0886ea3799a44520952e70ad5c3b398b397a53be91e8a13cd07702d6035c32f8",
    "open_bill": "ed4c24351203b85d67c97d1815b3fb908614f2b07fa69479c038ddeb02a5cd08",
    "attribution": "f4055af8892500945fd93b7cd12fec44b959a11be3ab0371c247510f8c2e914f",
    "weekday_heatmap": "1ddaf9b2c873a0b21de6bd979f0f7c9d425c9ba73cfd3a79f16211240ba73483",
    "intervals": "b4e7f36aa2107d4463ddb5644a793891d8fc0ee7b055417caa8c461c82930ccf",
    "whole-minus-manifest": "91df2e29c924660039625aefb9388dd031e5777e5406e66a7773ae21c2237ef4",
}

# P6 re-recorded "bills" and "whole-minus-manifest" (only): reconcile_bills
# now carries per-period billing-coverage fields and interval_quality
# carries the typed audit events and day states. Every previously pinned
# bill value is byte-identical; all other section hashes are unchanged.


def _section_hash(value):
    return hashlib.sha256(da.canonical_json_bytes(value)).hexdigest()


def test_stage3_wattwise_12_perf_holiday_calendar_cached():
    index = pd.date_range("2026-06-01", periods=96, freq="15min")
    first = da.peak_mask(index)
    second = da.peak_mask(index)
    np.testing.assert_array_equal(first, second)
    # Same range hits the cache: the identical object comes back.
    start = index.min().normalize()
    end = index.max().normalize()
    assert da._federal_holidays(start, end) is da._federal_holidays(start, end)
    # A different range builds a different entry, not a stale reuse.
    other = da._federal_holidays("2025-01-01", "2025-12-31")
    assert other is not da._federal_holidays(start, end)
    # The cache is bounded: at most 32 ranges are kept, and the
    # repeated same-range calls above registered as cache hits.
    info = da._federal_holidays_cached.cache_info()
    assert info.maxsize == 32
    assert info.currsize <= 32
    assert info.hits >= 1


def test_stage3_wattwise_12_perf_peak_mask_matches_reference():
    from pandas.tseries.holiday import USFederalHolidayCalendar

    # Spans the observed July 4th holiday in 2026 (Friday July 3).
    index = pd.date_range("2026-07-01", periods=24 * 4 * 7, freq="15min")
    holidays = USFederalHolidayCalendar().holidays(
        index.min().normalize(), index.max().normalize())
    expected = ((index.weekday < 5) & (index.hour >= 15) & (index.hour < 19)
                & ~index.normalize().isin(holidays))
    np.testing.assert_array_equal(da.peak_mask(index), expected)
    # July 3 is a holiday: no peak intervals that day.
    july3 = da.peak_mask(index[index.normalize() == pd.Timestamp("2026-07-03")])
    assert not july3.any()
    # The following Monday is a peak day again.
    july6 = da.peak_mask(index[index.normalize() == pd.Timestamp("2026-07-06")])
    assert july6.any()


def test_stage3_wattwise_12_perf_reconcile_matches_frozen():
    iv = da.read_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    details = pd.read_csv(ROOT / "demo" / "pseg_rates_detailed.csv")
    rebuilt = da.reconcile_bills(iv, details)
    committed = json.loads((ROOT / "demo" / "analysis.json").read_text(encoding="utf-8"))
    assert len(rebuilt) == len(committed["bills"])
    for new, old in zip(rebuilt, committed["bills"]):
        assert new["raw_kwh"] == old["raw_kwh"]
        assert new["raw_peak_kwh"] == old["raw_peak_kwh"]
        assert new["reconstructed"] == old["reconstructed"]
        assert new["reconstruction_error"] == old["reconstruction_error"]


def test_stage3_wattwise_12_perf_predict_daily_lag_fallback():
    # Daily values equal their day-of-month, so every lag is hand-checkable.
    days = pd.date_range("2026-01-01", periods=60, freq="D")
    values = np.array([float(d.day) for d in days])
    history = pd.Series(values, index=days)
    # 2026-02-15 is a Sunday; its 7-day lag (Feb 8) is present.
    out = da.predict_daily(history, ["2026-02-15"], "weekly_naive")
    assert out == [8.0]
    # Drop Feb 8: the lag is missing, so the fallback median of the
    # trailing 28 days of history before Feb 15 applies.
    gapped = history.drop(pd.Timestamp("2026-02-08"))
    past = gapped[gapped.index < pd.Timestamp("2026-02-15")]
    expected = float(past.tail(28).median())
    out = da.predict_daily(gapped, ["2026-02-15"], "weekly_naive")
    assert out == [expected]
    assert out != [8.0]


def test_stage3_wattwise_12_perf_optimizer_known_answers():
    from wattwise.optimize import (optimize_consecutive_cycles,
                                  optimize_load_shift)

    idx = pd.date_range("2026-10-07", periods=24, freq="h")
    end_use = pd.DataFrame(
        0.0, index=idx,
        columns=["baseload", "water_heater", "dishwasher", "laundry"])
    end_use["baseload"] = 1.0 / 24
    end_use.loc[idx[0], "dishwasher"] = 2.2
    hourly = end_use.sum(axis=1)
    prices = np.full(24, 0.50)
    prices[3] = 0.05
    prices[4] = 0.05
    # Baseload costs (22 * 0.50 + 2 * 0.05) / 24; the 2.2 kWh cycle
    # moves to the two cheap hours at $0.05 in both solvers.
    baseload_cost = (22 * 0.50 + 2 * 0.05) / 24
    lp = optimize_load_shift(hourly, end_use, prices,
                             flexible={"dishwasher": 1.1})
    milp = optimize_consecutive_cycles(hourly, end_use, prices,
                                       flexible={"dishwasher": 1.1})
    assert lp.cost_after == pytest.approx(baseload_cost + 2.2 * 0.05, abs=1e-6)
    assert milp.cost_after == pytest.approx(baseload_cost + 2.2 * 0.05, abs=1e-6)
    assert milp.cost_after == pytest.approx(lp.cost_after, abs=1e-6)
    assert milp.savings == pytest.approx(0.99, abs=1e-6)


def test_stage3_wattwise_12_perf_rebuilt_report_matches_golden():
    report = da.build_report(ROOT)
    for key in ("daily", "tariffs", "bills", "summary", "shapes",
                "attribution", "weekday_heatmap", "intervals"):
        assert _section_hash(report[key]) == GOLDEN[key], key
    assert _section_hash(report["forecast"]["models"]) == GOLDEN["forecast.models"]
    assert _section_hash(report["forecast"]["horizon_results"]) == GOLDEN["forecast.horizon_results"]
    assert _section_hash({"actual": report["forecast"]["holdout_actual"],
                          "predicted": report["forecast"]["holdout_predicted"]}) == GOLDEN["forecast.holdout"]
    assert _section_hash({
        "slope": report["weather"]["cooling_slope"],
        "mae": report["weather"]["conditional_holdout_mae"],
        "base": report["weather"]["baseline_holdout_mae"],
        "r2": report["weather"]["r2_descriptive"],
        "assoc": report["weather"]["association_kwh"],
    }) == GOLDEN["weather.core"]
    assert _section_hash(report["open_bill_forecast"]) == GOLDEN["open_bill"]
    assert _section_hash({k: v for k, v in report.items() if k != "manifest"}) == GOLDEN["whole-minus-manifest"]
    # Spot values, checked exactly against the original report.
    tariffs = {row["plan"]: row for row in report["tariffs"]}
    assert tariffs["180"]["energy_usd"] == pytest.approx(948.21501544, abs=1e-6)
    assert tariffs["194"]["subtotal_usd"] == pytest.approx(1148.16645224, abs=1e-6)
    assert tariffs["195"]["subtotal_usd"] == pytest.approx(1135.45357778, abs=1e-6)
    assert report["summary"]["total_billed_usd"] == pytest.approx(1354.33, abs=1e-9)
    assert report["summary"]["max_reconstruction_error"] == pytest.approx(0.005136, abs=1e-9)
    first, hundredth, last = report["daily"][0], report["daily"][100], report["daily"][-1]
    # Canonical precision (9 significant digits) is the repo's own
    # equivalence standard: raw resample sums can differ in the last
    # ulp between builds, so spot values use approximate comparison.
    assert first["kwh"] == pytest.approx(7.28, abs=1e-9)
    assert first["peak_kwh"] == pytest.approx(1.52, abs=1e-9)
    assert first["overnight_kwh"] == pytest.approx(1.63, abs=1e-9)
    assert first["kw_max"] == pytest.approx(1.24, abs=1e-9)
    assert first["intervals"] == 96
    assert hundredth["kwh"] == pytest.approx(5.01, abs=1e-9)
    assert hundredth["peak_kwh"] == pytest.approx(0.0, abs=1e-9)
    assert hundredth["overnight_kwh"] == pytest.approx(2.04, abs=1e-9)
    assert hundredth["kw_max"] == pytest.approx(1.55, abs=1e-9)
    assert last["kwh"] == pytest.approx(6.89, abs=1e-9)
    assert last["peak_kwh"] == pytest.approx(0.0, abs=1e-9)
    assert last["overnight_kwh"] == pytest.approx(2.49, abs=1e-9)
    assert last["kw_max"] == pytest.approx(2.64, abs=1e-9)
    assert last["intervals"] == 60
    models = {row["model"]: row["holdout_mae"] for row in report["forecast"]["models"]}
    assert models["weekly_naive"] == pytest.approx(1.748929, abs=1e-6)
    assert models["ridge_ar"] == pytest.approx(1.753203, abs=1e-6)


def test_stage3_wattwise_12_perf_serialized_payload_roundtrip():
    committed = json.loads((ROOT / "demo" / "analysis.json").read_text(encoding="utf-8"))
    frozen = da.frozen_report_bytes(committed)
    assert len(frozen) > 1_000_000
    assert json.loads(frozen)["quality"]["rows"] == 39800
    assert json.loads(frozen)["quality"]["total_kwh"] == pytest.approx(4264.91, abs=1e-9)
    # Canonical bytes are deterministic: same report, same bytes.
    assert da.frozen_report_bytes(committed) == frozen


def test_stage3_wattwise_12_perf_benchmark_script_runs(tmp_path):
    out_path = tmp_path / "benchmark.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "evaluation" / "benchmark_runtime.py"),
         "--root", str(ROOT), "--json", str(out_path)],
        capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "faster" not in proc.stdout.lower()
    assert "speedup" not in proc.stdout.lower()
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["schema"] == "wattwise-runtime-benchmark/1"
    assert result["platform"]["system"]
    assert result["platform"]["python"]
    names = [stage["name"] for stage in result["stages"]]
    for expected in ("read_intervals", "interval_quality", "reconcile_bills",
                     "tariff_replay", "forecast_analysis", "weather_analysis",
                     "build_report", "serialize_report", "optimizer_lp",
                     "optimizer_milp"):
        assert expected in names, expected
    for stage in result["stages"]:
        assert stage["wall_seconds_median"] > 0
    build = next(s for s in result["stages"] if s["name"] == "build_report")
    assert build["tracemalloc_peak_mb"] > 0
    assert result["peak_rss_mb"] > 0
    assert result["payload"]["interval_rows"] == 39800
    assert result["payload"]["frozen_bytes"] > 1_000_000
    assert result["payload"]["raw_json_bytes"] > result["payload"]["frozen_bytes"]
    assert result["equivalence"]["frozen_bytes_match_committed_report"] is True
    assert result["optimizer"]["lp_cost_after_usd"] > 0
    assert result["optimizer"]["milp_cost_after_usd"] > 0
    if shutil.which("node") is not None:
        assert result["browser"] is not None
        assert result["browser"]["reprice"]["wall_seconds_median"] > 0
        diffs = result["equivalence"]["browser_reprice_minus_python_usd"]
        for plan in ("180", "194", "195"):
            assert abs(diffs[plan]) < 0.01, plan
