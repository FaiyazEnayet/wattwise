"""Run the calibration drift benchmark (E6).

Rebuilds the daily series from the committed interval export and
scores daily and 7/14/28-day cumulative bands on the same weekly
origins as the many-origin study. Baselines are the empirical
residual bands and rolling historical quantiles; the candidate
adapts its miscoverage level online from earlier misses only, with
a predeclared fixed step and feedback delayed until a target
window has fully ended. The final 28 usable days stay untouched.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.calibration_drift import evaluate_calibration_drift
from wattwise.decision_analysis import interval_quality, read_intervals


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "demo" / "pseg_interval_15min.csv"
    intervals = read_intervals(source)
    daily, _quality = interval_quality(intervals)
    result = evaluate_calibration_drift(daily)
    if not result.get("available"):
        raise SystemExit(
            f"calibration drift benchmark unavailable: "
            f"{result.get('reason')}")
    result["input"] = {
        "path": "demo/pseg_interval_15min.csv",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rows": int(len(intervals)),
    }
    out = root / "demo" / "calibration_drift.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"origins {result['origins']['count']} "
          f"{result['origins']['first']}..{result['origins']['last']} "
          f"final block {result['final_untouched_block']['start']}.."
          f"{result['final_untouched_block']['end']} "
          f"look-ahead violations "
          f"{result['look_ahead_audit']['look_ahead_violations']} "
          f"test-fitted coefficients "
          f"{result['look_ahead_audit']['test_fitted_calibration_coefficients']}")
    for row in result["by_horizon"]:
        if row["method"] != "weekly_naive":
            continue
        print(f"{row['horizon_days']:2d}d "
              f"{row['calibration_method']:32s} "
              f"coverage {row['coverage_numerator']}/"
              f"{row['coverage_denominator']} "
              f"({row['coverage']:.2f}) "
              f"mean width {row['mean_width_kwh']:.2f} kWh "
              f"interval score {row['mean_interval_score_kwh']:.2f} kWh")
    for row in result["drift_summary"]:
        if row["method"] != "weekly_naive":
            continue
        print(f"drift {row['horizon_days']:2d}d "
              f"{row['calibration_method']:32s} "
              f"early {row['early_coverage_numerator']}/"
              f"{row['early_coverage_denominator']} "
              f"late {row['late_coverage_numerator']}/"
              f"{row['late_coverage_denominator']} "
              f"change {row['coverage_change_late_minus_early']:+.2f}")


if __name__ == "__main__":
    main()
