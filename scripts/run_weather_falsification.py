"""Run the weather association falsification (E4) and write the result.

Rebuilds the daily series from the committed interval export and the
daily weather from the committed ERA5 file, then evaluates the weekday
baseline against the weather candidates on identical frozen origins.
The decision rule is applied mechanically; the result is reported as
YES or NO, and nothing here promotes a model automatically.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.decision_analysis import interval_quality, read_intervals
from wattwise.weather_falsification import run_weather_falsification


def main():
    root = Path(__file__).resolve().parents[1]
    intervals = read_intervals(root / "demo" / "pseg_interval_15min.csv")
    daily, _quality = interval_quality(intervals)
    result = run_weather_falsification(
        daily, root / "demo" / "household_weather.csv")
    if not result.get("available"):
        raise SystemExit(
            f"weather falsification unavailable: {result.get('reason')}")
    out = root / "demo" / "weather_falsification.json"
    out.write_text(json.dumps(result, indent=2))
    control = result["control"]
    print(f"{'weekday_median':16s} selection MAE "
          f"{control['selection_mae']:.3f} "
          f"holdout MAE {control['holdout_mae']:.3f} "
          f"origins {control['holdout_origins']}")
    for candidate in result["candidates"]:
        for regime in ("realized", "operational"):
            row = candidate[regime]
            improvement = row["improvement_vs_control"]
            print(f"{candidate['model']:16s} {regime:11s} "
                  f"selection MAE {row['selection_mae']:.3f} "
                  f"holdout MAE {row['holdout_mae']:.3f} "
                  f"improvement "
                  f"{improvement if improvement is None else round(improvement, 3)} "
                  f"origins {row['holdout_origins']}")
        if "threshold" in candidate:
            print(f"{candidate['model']:16s} tuned threshold "
                  f"{candidate['threshold']} F")
    decision = result["decision"]
    print(f"decision: {decision['decision']}"
          + (f" winner: {decision['winner']}" if decision["winner"] else "")
          + f" best operational improvement: "
            f"{decision['best_operational_improvement']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
