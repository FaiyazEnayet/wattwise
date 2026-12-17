"""Run the model audit suite (P9).

Rebuilds the daily series from the committed interval export and
audits the forecast candidates on the same 31 weekly origins as the
many-origin study: feature-drop ablations, regularization and
weather-threshold sweeps with selection on the first half of the
origins only, realized conditional weather against an available
persistence forecast, summer/winter season shift tests, test-day
exclusions and missing-data stress tests. The final 28 usable days
stay untouched and the issued-weather arm stays not_measured until
a forecast archive issued at each origin is committed.
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wattwise.decision_analysis import interval_quality, read_intervals
from wattwise.model_audit import evaluate_model_audit


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "demo" / "pseg_interval_15min.csv"
    intervals = read_intervals(source)
    daily, _quality = interval_quality(intervals)
    weather_source = root / "demo" / "household_weather.csv"
    weather = pd.read_csv(weather_source, parse_dates=["timestamp"])
    weather = weather.set_index("timestamp")
    # A daily mean needs at least 20 observed hours; missing
    # weather is never read as 0 F.
    daily_temp = weather.temperature_f.resample("D").agg(["mean", "count"])
    daily_temp_f = daily_temp["mean"].where(daily_temp["count"] >= 20)
    result = evaluate_model_audit(daily, daily_temp_f=daily_temp_f)
    if not result.get("available"):
        raise SystemExit(
            f"model audit unavailable: {result.get('reason')}")
    result["input"] = {
        "path": "demo/pseg_interval_15min.csv",
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rows": int(len(intervals)),
    }
    result["weather_input"] = {
        "path": "demo/household_weather.csv",
        "sha256": hashlib.sha256(weather_source.read_bytes()).hexdigest(),
        "rows": int(len(weather)),
        "daily_mean_rule": "mean of hourly temperature_f over days "
                           "with at least 20 observed hours",
    }
    out = root / "demo" / "model_audit.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    audit = result["comparison_audit"]
    print(f"origins {result['origins']['count']} "
          f"{result['origins']['first']}..{result['origins']['last']} "
          f"final block {result['final_untouched_block']['start']}.."
          f"{result['final_untouched_block']['end']} "
          f"unequal comparisons {audit['unequal_comparisons']} "
          f"final-block selection uses "
          f"{audit['final_block_selection_uses']}")
    for row in result["ablations"]:
        if row["horizon_days"] != 28:
            continue
        print(f"28d ablation {row['variant']:22s} "
              f"MAE {row['mae_kwh']:.2f} kWh "
              f"delta vs full {row['mae_delta_vs_reference_kwh']:+.2f} "
              f"wins {row['wins_vs_reference']}/{row['origins']}")
    for row in result["weather_arms"]:
        if row["horizon_days"] == 28 and row["status"] == "measured":
            print(f"28d weather {row['variant']:32s} "
                  f"MAE {row['mae_kwh']:.2f} kWh "
                  f"delta vs full "
                  f"{row['mae_delta_vs_reference_kwh']:+.2f}")
    selection = result["selection"]
    print(f"selection origins {len(selection['selection_origins'])} "
          f"evaluation origins {len(selection['evaluation_origins'])} "
          f"selected penalty {selection['selected_penalty']} "
          f"selected threshold {selection['selected_threshold_f']} F "
          f"(incumbents retained, nothing promoted)")


if __name__ == "__main__":
    main()
