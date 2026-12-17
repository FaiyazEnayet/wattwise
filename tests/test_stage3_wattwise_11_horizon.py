"""Stage 3 wattwise WW11: forecast usefulness at the actual horizon.

Cumulative 7/14/28-day evaluation over many chronological origins,
seasonal persistence against transparent regression, a final untouched
time block, per-season and per-horizon tables, failure regimes, and
the issued-at-origin weather arm recorded honestly when no forecast
archive is committed. Synthetic fixtures are labelled as such and are
never household findings.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wattwise.decision_analysis import interval_quality, read_intervals  # noqa: E402
from wattwise.horizon_origins import (  # noqa: E402
    assess_issued_weather,
    evaluate_horizon_origins,
    season_of,
)


def _daily(values, start="2025-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"sum": np.asarray(values, dtype=float),
                         "usable": True}, index=index)


def _pattern(days=320):
    # Labelled synthetic fixture: weekday pattern plus a slow wave.
    t = np.arange(days)
    weekday = (pd.date_range("2025-01-01", periods=days, freq="D")
               .weekday.to_numpy())
    return 10.0 + (weekday >= 5) * 3.0 + 2.0 * np.sin(t / 30.0)


def test_stage3_wattwise_11_constant_series_known_answer():
    result = evaluate_horizon_origins(_daily([10.0] * 320))
    assert result["available"] is True
    assert result["origins"]["count"] >= 10
    for row in result["by_horizon"]:
        if row["method"] == "weekly_naive":
            assert row["mae_kwh"] == pytest.approx(0.0)
            assert row["mean_actual_kwh"] == pytest.approx(
                10.0 * row["horizon_days"])
            assert row["coverage_80"] == pytest.approx(1.0)


def test_stage3_wattwise_11_final_block_is_untouched():
    values = _pattern()
    base = evaluate_horizon_origins(_daily(values))
    mutated = values.copy()
    mutated[-28:] = mutated[-28:] * 50.0 + 1000.0
    after = evaluate_horizon_origins(_daily(mutated))
    # Nothing in training, calibration or scoring may read the final
    # block, so every published table is identical under mutation.
    assert after["by_horizon"] == base["by_horizon"]
    assert after["by_season_horizon"] == base["by_season_horizon"]
    assert after["failure_regimes"] == base["failure_regimes"]
    block = base["final_untouched_block"]
    assert block["days"] == 28
    assert block["used_for"] == []
    assert base["origins"]["last_target_end"] < block["start"]


def test_stage3_wattwise_11_season_and_horizon_tables_complete():
    result = evaluate_horizon_origins(_daily(_pattern()))
    cells = {(r["season"], r["horizon_days"], r["method"])
             for r in result["by_season_horizon"]}
    assert len(cells) == 4 * 3 * 3
    for row in result["by_season_horizon"]:
        if row["origins"] == 0:
            assert row["mae_kwh"] is None
            assert row["status"] == "no_origins"
    assert season_of(pd.Timestamp("2026-01-15")) == "winter"
    assert season_of(pd.Timestamp("2026-07-15")) == "summer"
    # Identical origins at every horizon, so horizons are comparable.
    counts = {r["origins"] for r in result["by_horizon"]}
    assert len(counts) == 1


def test_stage3_wattwise_11_failure_regimes_published():
    result = evaluate_horizon_origins(_daily(_pattern()))
    failures = result["failure_regimes"]
    assert failures["worst_origins"]
    for row in failures["worst_origins"]:
        assert row["abs_error_kwh"] >= 0
        assert row["origin"] < result["final_untouched_block"]["start"]
    comparison = failures["regression_vs_persistence"]
    assert len(comparison) == 3
    for row in comparison:
        assert (row["regression_wins"] + row["persistence_wins"]
                + row["ties"] == row["origins"])
    assert result["promotion"]["promoted"] is False


def test_stage3_wattwise_11_issued_weather_not_measured_without_archive():
    result = evaluate_horizon_origins(_daily(_pattern()))
    weather = result["issued_weather"]
    assert weather["status"] == "not_measured"
    assert "issued_at" in weather["unblocking_spec"]
    assert "reanalysis" in weather["reason"]


def test_stage3_wattwise_11_issued_weather_archive_validation():
    origins = [pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-08")]
    # Labelled fixture archive: issued before each origin, covering
    # the full 28-day valid window.
    records = [
        {"issued_at": "2026-02-28T12:00:00", "valid_start": "2026-03-01",
         "valid_end": "2026-03-28", "provider": "fixture",
         "variables": ["temperature_f"]},
        {"issued_at": "2026-03-07T12:00:00", "valid_start": "2026-03-08",
         "valid_end": "2026-04-04", "provider": "fixture",
         "variables": ["temperature_f"]},
    ]
    assert assess_issued_weather(records, origins, 28)["status"] == "measured"
    # A forecast issued after its origin is realized weather in
    # disguise and must be refused.
    late = [dict(records[0], issued_at="2026-03-02T00:00:00"), records[1]]
    refused = assess_issued_weather(late, origins, 28)
    assert refused["status"] == "not_measured"
    assert refused["missing_origins"] == ["2026-03-01"]


def test_stage3_wattwise_11_short_series_refused():
    result = evaluate_horizon_origins(_daily([10.0] * 100))
    assert result["available"] is False


def test_stage3_wattwise_11_committed_series_and_artifact():
    intervals = read_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    daily, _quality = interval_quality(intervals)
    result = evaluate_horizon_origins(daily)
    assert result["available"] is True
    # More chronological origins than the single complete 28-day
    # holdout window the earlier calibration rested on.
    assert result["origins"]["count"] >= 20
    block = result["final_untouched_block"]
    assert block["start"] == "2026-10-09"
    assert block["end"] == "2026-11-06"
    seasons = {r["season"] for r in result["by_season_horizon"]
               if r["origins"] > 0}
    assert seasons == {"winter", "spring", "summer", "autumn"}
    artifact = json.loads(
        (ROOT / "demo" / "horizon_origins.json").read_text())
    assert artifact["origins"] == result["origins"]
    # Numeric fields agree to float noise across library versions;
    # counts, methods and horizons must match exactly.
    assert len(artifact["by_horizon"]) == len(result["by_horizon"])
    for stored, fresh in zip(artifact["by_horizon"],
                             result["by_horizon"]):
        for key, value in stored.items():
            if isinstance(value, float):
                assert fresh[key] == pytest.approx(value, rel=1e-9)
            else:
                assert fresh[key] == value
    assert artifact["issued_weather"]["status"] == "not_measured"
    assert artifact["input"]["path"] == "demo/pseg_interval_15min.csv"
    assert len(artifact["input"]["sha256"]) == 64
