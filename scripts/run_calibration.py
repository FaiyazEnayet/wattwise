"""Run the prequential calibration study (P8).

Rebuilds the daily series from the committed interval export and
evaluates 80 percent bands at the 7/14/28-day cumulative horizons
directly, on the same weekly origins as the many-origin study, with
every band built only from earlier calibration origins whose whole
target window ends before the scored origin. The final 28 usable
days stay untouched and the issued-weather arm stays not_measured
until a forecast archive issued at each origin is committed.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.calibration import evaluate_calibration
from wattwise.decision_analysis import interval_quality, read_intervals


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "demo" / "pseg_interval_15min.csv"
    intervals = read_intervals(source)
    daily, _quality = interval_quality(intervals)
    result = evaluate_calibration(daily)
    if not result.get("available"):
        raise SystemExit(
            f"calibration study unavailable: {result.get('reason')}")
    result["input"] = {
        "path": "demo/pseg_interval_15min.csv",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rows": int(len(intervals)),
    }
    out = root / "demo" / "calibration.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"origins {result['origins']['count']} "
          f"{result['origins']['first']}..{result['origins']['last']} "
          f"final block {result['final_untouched_block']['start']}.."
          f"{result['final_untouched_block']['end']} "
          f"look-ahead violations "
          f"{result['look_ahead_audit']['look_ahead_violations']}")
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


if __name__ == "__main__":
    main()
