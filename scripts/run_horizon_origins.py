"""Run the many-origin cumulative-horizon evaluation (WW11).

Rebuilds the daily series from the committed interval export and
evaluates weekly persistence, the weekday median and regularized
autoregression on identical weekly origins at 7/14/28-day cumulative
horizons, keeping the final 28 usable days untouched. The issued
weather arm stays not_measured until a forecast archive issued at
each origin is committed.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.decision_analysis import interval_quality, read_intervals
from wattwise.horizon_origins import evaluate_horizon_origins


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "demo" / "pseg_interval_15min.csv"
    intervals = read_intervals(source)
    daily, _quality = interval_quality(intervals)
    result = evaluate_horizon_origins(daily)
    if not result.get("available"):
        raise SystemExit(f"horizon evaluation unavailable: {result.get('reason')}")
    result["input"] = {
        "path": "demo/pseg_interval_15min.csv",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rows": int(len(intervals)),
    }
    out = root / "demo" / "horizon_origins.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"origins {result['origins']['count']} "
          f"{result['origins']['first']}..{result['origins']['last']} "
          f"final block {result['final_untouched_block']['start']}.."
          f"{result['final_untouched_block']['end']}")
    for row in result["by_horizon"]:
        coverage = row["coverage_80"]
        print(f"{row['horizon_days']:2d}d {row['method']:16s} "
              f"MAE {row['mae_kwh']:.3f} kWh "
              f"({row['mae_pct_of_actual']:.1f}% of actual) "
              f"bias {row['bias_kwh']:+.3f} "
              f"coverage80 {'n/a' if coverage is None else format(coverage, '.2f')} "
              f"n={row['origins']}")


if __name__ == "__main__":
    main()
