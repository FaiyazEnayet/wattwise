"""Deterministic runtime benchmark for the WattWise analysis (P12).

Measures, on the real public data already in the repo:

- wall time for each analysis stage (reading, quality, bill
  reconciliation, tariff replay, forecast, weather, the full report
  build) and for the load-shifting optimizer (LP and MILP);
- peak memory of the full report build (tracemalloc peak and peak
  resident set size);
- the serialized report payload (canonical frozen bytes and raw JSON
  bytes, plus the interval row count);
- output equivalence: the rebuilt report compared with the committed
  ``demo/analysis.json`` as canonical frozen bytes, and the browser
  reprice totals compared with the Python tariff replay;
- browser arithmetic timing for the same payload (reprice, simulate,
  task scheduling) through ``dashboard_ui/decisions.js``.

The script reports what it measured and nothing more. Wall times vary
between runs and machines; the deterministic parts are the equivalence
checks, the payload sizes and the reported key numbers (tariff
subtotals, forecast holdout errors, optimizer results). Pass a previous
run with ``--baseline`` to print the same numbers side by side with
their differences. No claim is made about one run being better than
another; the numbers speak for themselves.

Usage:

    python evaluation/benchmark_runtime.py [--root .] [--json out.json]
                                           [--baseline previous.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

SCHEMA = "wattwise-runtime-benchmark/1"

_BROWSER_DRIVER = """\
const fs = require('fs');
const decisions = require(process.argv[2]);
const reportPath = process.argv[3];
const report = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
const holidays = report.holidays;
const data = report.intervals;
const supply = 0.139822;
const options = {allowUnresolvedDst: true};
function medianSeconds(label, fn, runs) {
  const times = [];
  let result;
  for (let i = 0; i < runs; i++) {
    const start = performance.now();
    result = fn();
    times.push((performance.now() - start) / 1000);
  }
  times.sort((a, b) => a - b);
  return {label, wall_seconds_median: times[Math.floor(times.length / 2)],
          wall_seconds_runs: times};
}
const out = {};
out.reprice = medianSeconds('reprice', () => decisions.reprice(data, supply, holidays, options), 3);
out.reprice.totals = {};
for (const row of decisions.reprice(data, supply, holidays, options)) {
  out.reprice.totals[row.plan] = row.energy;
}
const bill = report.bills.find((b) => b.complete);
out.simulate = medianSeconds('simulate', () => decisions.simulate(data, bill, 0.5, 500, 3000, holidays, options), 3);
out.simulate.savings = decisions.simulate(data, bill, 0.5, 500, 3000, holidays, options).savings;
out.schedule = medianSeconds('schedule', () => decisions.schedule('2026-10-07', 1500, 2, 8, 22, supply, holidays), 3);
console.log(JSON.stringify(out));
"""


def _platform_info():
    import numpy
    import pandas
    import scipy

    info = {
        "system": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": __import__("os").cpu_count(),
        "pandas": pandas.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }
    node = shutil.which("node")
    if node is not None:
        proc = subprocess.run([node, "--version"], capture_output=True,
                              text=True, timeout=30)
        info["node"] = proc.stdout.strip()
    return info


def _time(fn, repeats=1):
    """Median wall seconds over `repeats` runs; returns (median, result)."""
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times), result


def _peak_rss_mb():
    # ru_maxrss is kilobytes on Linux, bytes on macOS.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        rss = rss / 1024.0
    return rss / 1024.0


def _browser_stage(root):
    """Time the browser arithmetic on the real report payload."""
    node = shutil.which("node")
    decisions = root / "dashboard_ui" / "decisions.js"
    report_path = root / "demo" / "analysis.json"
    if node is None or not decisions.exists() or not report_path.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="wattwise-benchmark-") as tmp:
        driver = Path(tmp) / "driver.cjs"
        driver.write_text(_BROWSER_DRIVER, encoding="utf-8")
        proc = subprocess.run(
            [node, str(driver), str(decisions), str(report_path)],
            capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[-500:]}
    return json.loads(proc.stdout)


def run_benchmark(root):
    """Run every stage and return the report dict."""
    from wattwise import decision_analysis as da
    from wattwise.optimize import (optimize_consecutive_cycles,
                                  optimize_load_shift)
    from wattwise.profile import make_demo_profile
    from wattwise.rates import Rate194

    import numpy as np
    import pandas as pd

    root = Path(root)
    stages = []

    def stage(name, fn, repeats=1):
        seconds, result = _time(fn, repeats)
        stages.append({"name": name, "wall_seconds_median": seconds,
                       "repeats": repeats})
        return result

    iv = stage("read_intervals",
               lambda: da.read_intervals(root / "demo" / "pseg_interval_15min.csv"),
               repeats=3)
    daily, quality = stage(
        "interval_quality", lambda: da.interval_quality(iv), repeats=3)
    details = pd.read_csv(root / "demo" / "pseg_rates_detailed.csv")
    bills = stage("reconcile_bills",
                  lambda: da.reconcile_bills(iv, details), repeats=3)
    replay = iv[(iv.index >= pd.Timestamp("2025-10-01"))
                & (iv.index < pd.Timestamp("2026-10-01"))]

    def _replay_all():
        return {plan: da.tariff_replay(replay, plan, allow_unresolved_dst=True)
                for plan in ("180", "194", "195")}

    replayed = stage("tariff_replay", _replay_all, repeats=3)
    forecast = stage("forecast_analysis",
                     lambda: da.forecast_analysis(daily), repeats=1)
    weather = stage(
        "weather_analysis",
        lambda: da.weather_analysis(daily, root / "demo" / "household_weather.csv"),
        repeats=1)

    tracemalloc.start()
    start = time.perf_counter()
    report = da.build_report(root)
    build_seconds = time.perf_counter() - start
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stages.append({"name": "build_report", "wall_seconds_median": build_seconds,
                   "repeats": 1,
                   "tracemalloc_peak_mb": tracemalloc_peak / 1024.0 / 1024.0})

    def _serialize():
        frozen = da.frozen_report_bytes(report)
        raw = json.dumps(report, sort_keys=True).encode("utf-8")
        return len(frozen), len(raw)

    serialize_seconds, (frozen_bytes, raw_bytes) = _time(_serialize, repeats=3)
    stages.append({"name": "serialize_report",
                   "wall_seconds_median": serialize_seconds, "repeats": 3})

    hourly, end_use, _ = make_demo_profile(seed=7)
    day = hourly.iloc[-24:]
    day_end_use = end_use.iloc[-24:]
    rate = Rate194()
    prices = np.array([rate.marginal_price(ts) for ts in day.index])
    lp_seconds, lp = _time(
        lambda: optimize_load_shift(day, day_end_use, prices), repeats=3)
    stages.append({"name": "optimizer_lp", "wall_seconds_median": lp_seconds,
                   "repeats": 3})

    # The MILP needs whole-hour cycles, so it runs on the toy fixture
    # from the WW3 contract tests, not on the demo profile day.
    idx = pd.date_range("2026-10-07", periods=24, freq="h")
    toy_end_use = pd.DataFrame(
        0.0, index=idx,
        columns=["baseload", "water_heater", "dishwasher", "laundry"])
    toy_end_use["baseload"] = 1.0 / 24
    toy_end_use.loc[idx[0], "dishwasher"] = 2.2
    toy_hourly = toy_end_use.sum(axis=1)
    toy_prices = np.full(24, 0.50)
    toy_prices[3] = 0.05
    toy_prices[4] = 0.05
    milp_seconds, milp = _time(
        lambda: optimize_consecutive_cycles(
            toy_hourly, toy_end_use, toy_prices,
            flexible={"dishwasher": 1.1}),
        repeats=3)
    stages.append({"name": "optimizer_milp",
                   "wall_seconds_median": milp_seconds, "repeats": 3})

    browser = _browser_stage(root)

    committed = json.loads((root / "demo" / "analysis.json").read_text(encoding="utf-8"))
    frozen_match = (da.frozen_report_bytes(report)
                    == da.frozen_report_bytes(committed))
    tariff_subtotals = {
        plan: float(replayed[plan][0].sum()) for plan in replayed}
    browser_differences = None
    if browser is not None and "totals" in browser.get("reprice", {}):
        browser_differences = {
            plan: browser["reprice"]["totals"][plan] - tariff_subtotals[plan]
            for plan in ("180", "194", "195")}

    return {
        "schema": SCHEMA,
        "platform": _platform_info(),
        "stages": stages,
        "payload": {
            "interval_rows": int(quality["rows"]),
            "total_kwh": float(quality["total_kwh"]),
            "frozen_bytes": frozen_bytes,
            "raw_json_bytes": raw_bytes,
        },
        "equivalence": {
            "frozen_bytes_match_committed_report": frozen_match,
            "tariff_energy_usd": tariff_subtotals,
            "browser_reprice_minus_python_usd": browser_differences,
            "forecast_holdout_mae_kwh_per_day": {
                row["model"]: row["holdout_mae"]
                for row in forecast["models"]},
            "summary": report["summary"],
        },
        "optimizer": {
            "lp_cost_after_usd": float(lp.cost_after),
            "lp_savings_usd": float(lp.savings),
            "milp_cost_after_usd": float(milp.cost_after),
            "milp_savings_usd": float(milp.savings),
        },
        "browser": browser,
        "peak_rss_mb": _peak_rss_mb(),
    }


def _print_table(result, baseline=None):
    by_name = {s["name"]: s["wall_seconds_median"] for s in result["stages"]}
    base = None
    if baseline is not None:
        base = {s["name"]: s["wall_seconds_median"]
                for s in baseline.get("stages", [])}
    print("WattWise runtime benchmark")
    print(f"platform: {result['platform']['system']}")
    print(f"python: {result['platform']['python']}, "
          f"pandas {result['platform']['pandas']}, "
          f"numpy {result['platform']['numpy']}, "
          f"scipy {result['platform']['scipy']}")
    print(f"peak RSS: {result['peak_rss_mb']:.1f} MB")
    build = next(s for s in result["stages"] if s["name"] == "build_report")
    print(f"build tracemalloc peak: {build['tracemalloc_peak_mb']:.1f} MB")
    print(f"payload: {result['payload']['frozen_bytes']} frozen bytes, "
          f"{result['payload']['raw_json_bytes']} raw JSON bytes, "
          f"{result['payload']['interval_rows']} intervals, "
          f"{result['payload']['total_kwh']:.2f} kWh")
    print("equivalence with committed report: "
          f"{result['equivalence']['frozen_bytes_match_committed_report']}")
    for stage in result["stages"]:
        line = (f"  {stage['name']}: {stage['wall_seconds_median']:.3f}s "
                f"(median of {stage['repeats']})")
        if base is not None and stage["name"] in base:
            delta = stage["wall_seconds_median"] - base[stage["name"]]
            line += f"  [baseline {base[stage['name']]:.3f}s, diff {delta:+.3f}s]"
        print(line)
    if result["browser"] is not None and "reprice" in result["browser"]:
        browser = result["browser"]
        print(f"  browser reprice: {browser['reprice']['wall_seconds_median']:.3f}s "
              f"(median of 3)")
        print(f"  browser simulate: {browser['simulate']['wall_seconds_median']:.3f}s "
              f"(median of 3)")
        print(f"  browser schedule: {browser['schedule']['wall_seconds_median']:.3f}s "
              f"(median of 3)")
        print("  browser reprice minus python tariff energy (USD): "
              f"{result['equivalence']['browser_reprice_minus_python_usd']}")
    print("optimizer: LP cost after "
          f"${result['optimizer']['lp_cost_after_usd']:.4f}, "
          f"MILP cost after ${result['optimizer']['milp_cost_after_usd']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(ROOT),
                        help="repository root (default: the repo this file lives in)")
    parser.add_argument("--json", default=None,
                        help="write the benchmark report JSON to this path")
    parser.add_argument("--baseline", default=None,
                        help="previous benchmark JSON to compare against")
    args = parser.parse_args(argv)

    result = run_benchmark(args.root)
    baseline = None
    if args.baseline is not None:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    _print_table(result, baseline)
    if args.json is not None:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n",
                                   encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
