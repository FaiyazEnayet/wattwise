"""Stage 3 wattwise P8: calibration and uncertainty hardening.

Prequential interval evaluation at the 7/14/28-day cumulative
horizons directly: every band is built only from earlier calibration
origins whose whole target window ends before the scored origin.
Synthetic fixtures are labelled as such and are never household
findings.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from wattwise.calibration import (  # noqa: E402
    CALIBRATION_METHODS,
    evaluate_calibration,
    interval_score,
)
from wattwise.decision_analysis import interval_quality, read_intervals  # noqa: E402
from evaluation import calibration as eval_calibration  # noqa: E402


def _daily(values, start="2025-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"sum": np.asarray(values, dtype=float),
                         "usable": True}, index=index)


def _pattern(days=420):
    # Labelled synthetic fixture: weekday pattern plus a slow wave
    # and a level shift, so calibration can drift.
    t = np.arange(days)
    weekday = (pd.date_range("2025-01-01", periods=days, freq="D")
               .weekday.to_numpy())
    return (10.0 + (weekday >= 5) * 3.0 + 2.0 * np.sin(t / 30.0)
            + (t >= 300) * 4.0)


def test_stage3_wattwise_8_interval_score_known_answer():
    # Inside the band the score is the width.
    assert interval_score(50.0, 40.0, 60.0, alpha=0.2) == pytest.approx(20.0)
    # Below the band: width + (2/alpha) * shortfall.
    assert interval_score(35.0, 40.0, 60.0, alpha=0.2) == pytest.approx(70.0)
    # Above the band: width + (2/alpha) * excess.
    assert interval_score(63.0, 40.0, 60.0, alpha=0.2) == pytest.approx(50.0)


def test_stage3_wattwise_8_constant_series_known_answer():
    result = evaluate_calibration(_daily([10.0] * 420))
    assert result["available"] is True
    for row in result["by_horizon"]:
        if row["method"] == "weekly_naive":
            assert row["coverage_numerator"] == row["coverage_denominator"]
            assert row["coverage_denominator"] > 0
            assert row["coverage"] == pytest.approx(1.0)
            assert row["mean_width_kwh"] == pytest.approx(0.0)
            assert row["mean_interval_score_kwh"] == pytest.approx(0.0)
            assert row["mean_pinball_loss_kwh"] == pytest.approx(0.0)


def test_stage3_wattwise_8_zero_look_ahead_and_direct_horizon():
    result = evaluate_calibration(_daily(_pattern()))
    audit = result["look_ahead_audit"]
    assert audit["look_ahead_violations"] == 0
    assert audit["intervals_evaluated"] > 0
    assert audit["direct_at_target_horizon"] is True
    # Every scored interval records that its latest calibration
    # target ended strictly before the scored origin.
    for row in result["scored_intervals"]:
        assert row["latest_calibration_target_end"] < row["origin"]
        assert row["calibration_origins"] >= 8
        assert row["horizon_days"] in (7, 14, 28)
        assert row["lower_kwh"] <= row["upper_kwh"]


def test_stage3_wattwise_8_future_mutation_cannot_move_earlier_bands():
    values = _pattern()
    base = evaluate_calibration(_daily(values))
    mutated = values.copy()
    # Mutating the final untouched block moves nothing at all.
    mutated[-28:] = mutated[-28:] * 50.0 + 1000.0
    after = evaluate_calibration(_daily(mutated))
    assert after["by_horizon"] == base["by_horizon"]
    assert after["conditional_misses"] == base["conditional_misses"]
    assert after["temporal_drift"] == base["temporal_drift"]
    block = base["final_untouched_block"]
    assert block["days"] == 28
    assert block["used_for"] == []


def test_stage3_wattwise_8_methods_and_conditional_tables_complete():
    result = evaluate_calibration(_daily(_pattern()))
    cells = {(r["horizon_days"], r["method"], r["calibration_method"])
             for r in result["by_horizon"]}
    assert len(cells) == 3 * 3 * len(CALIBRATION_METHODS)
    for row in result["by_horizon"]:
        assert row["coverage_denominator"] > 0
        assert 0 <= row["coverage_numerator"] <= row["coverage_denominator"]
        assert row["coverage"] == pytest.approx(
            row["coverage_numerator"] / row["coverage_denominator"])
        assert row["mean_width_kwh"] >= 0
        assert row["misses_below"] + row["misses_above"] == (
            row["coverage_denominator"] - row["coverage_numerator"])
    conditional = result["conditional_misses"]
    assert {r["season"] for r in conditional["by_season"]} == {
        "winter", "spring", "summer", "autumn"}
    # Weekly origins share one weekday, so the weekday table must say
    # so instead of inventing weekday coverage.
    weekday = conditional["by_origin_weekday"]
    assert weekday["status"] == "single_weekday_origins"
    assert len(weekday["rows"]) == 1
    assert {r["usage_level"] for r in conditional["by_trailing_usage"]} == {
        "lower_half", "upper_half"}
    drift = result["temporal_drift"]
    assert drift
    for row in drift:
        assert row["first_half"]["denominator"] > 0
        assert row["second_half"]["denominator"] > 0


def test_stage3_wattwise_8_no_coverage_certification():
    result = evaluate_calibration(_daily(_pattern()))
    verdict = result["coverage_verdict"]
    assert verdict["certified"] is False
    assert "exchangeability" in verdict["note"]
    assert result["issued_weather"]["status"] == "not_measured"
    assert result["open_bill_band"]["status"] == (
        "not_a_calibrated_monthly_interval")


def test_stage3_wattwise_8_evaluation_surface_reexports():
    assert eval_calibration.evaluate_calibration is evaluate_calibration
    assert eval_calibration.interval_score is interval_score


def test_stage3_wattwise_8_short_series_refused():
    assert evaluate_calibration(_daily([10.0] * 100))["available"] is False


def test_stage3_wattwise_8_committed_series_and_artifact():
    intervals = read_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    daily, _quality = interval_quality(intervals)
    result = evaluate_calibration(daily)
    assert result["available"] is True
    assert result["series"]["usable_days"] == 411
    assert result["origins"]["count"] == 31
    assert result["final_untouched_block"]["start"] == "2026-10-09"
    assert result["final_untouched_block"]["end"] == "2026-11-06"
    assert result["look_ahead_audit"]["look_ahead_violations"] == 0
    # Acceptance: numerator, denominator and width at every horizon,
    # for the persistence control under every calibration method.
    for horizon in (7, 14, 28):
        rows = [r for r in result["by_horizon"]
                if r["horizon_days"] == horizon
                and r["method"] == "weekly_naive"]
        assert len(rows) == len(CALIBRATION_METHODS)
        for row in rows:
            assert row["coverage_denominator"] > 0
            assert row["mean_width_kwh"] > 0
    artifact = json.loads((ROOT / "demo" / "calibration.json").read_text())
    assert artifact["origins"] == result["origins"]
    assert len(artifact["by_horizon"]) == len(result["by_horizon"])
    for stored, fresh in zip(artifact["by_horizon"], result["by_horizon"]):
        for key, value in stored.items():
            if isinstance(value, float):
                assert fresh[key] == pytest.approx(value, rel=1e-9)
            else:
                assert fresh[key] == value
    assert artifact["input"]["path"] == "demo/pseg_interval_15min.csv"
    assert len(artifact["input"]["sha256"]) == 64
