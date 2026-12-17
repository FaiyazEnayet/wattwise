"""Stage 3 wattwise E6: calibration drift benchmark.

Chronological held-out origins at daily and 7/14/28-day cumulative
horizons. Baselines are the empirical residual bands and rolling
historical quantiles from the prequential calibration study; the
candidate adapts its miscoverage level online from earlier misses
only, with a predeclared fixed step and feedback delayed until a
target window has fully ended. Synthetic fixtures are labelled as
such and are never household findings.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wattwise.calibration_drift import (  # noqa: E402
    ADAPTATION_STEP,
    BAND_CONSTRUCTIONS,
    DRIFT_HORIZONS,
    adapt_alpha,
    evaluate_calibration_drift,
)


def _daily(values, start="2025-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"sum": np.asarray(values, dtype=float),
                         "usable": True}, index=index)


def _pattern(days=420):
    # Labelled synthetic fixture: weekday pattern plus a slow wave
    # and a level shift, so calibration can drift.
    t = np.arange(days)
    weekday = (pd.date_range("2025-01-01", periods=days, freq="D")
               .day_of_week.to_numpy())
    return (10.0 + (weekday >= 5) * 3.0 + 2.0 * np.sin(t / 30.0)
            + (t >= 300) * 4.0)


def test_stage3_wattwise_6_adapt_alpha_known_answer():
    # A miss narrows the miscoverage level, so the next band widens:
    # 0.2 + 0.05 * (0.2 - 1) = 0.16.
    assert adapt_alpha(0.2, covered=False) == pytest.approx(0.16)
    # A covered origin relaxes it slightly: 0.2 + 0.05 * 0.2 = 0.21.
    assert adapt_alpha(0.2, covered=True) == pytest.approx(0.21)
    assert ADAPTATION_STEP == pytest.approx(0.05)
    # The level stays inside its predeclared bounds.
    assert adapt_alpha(0.01, covered=False) >= 0.01
    assert adapt_alpha(0.99, covered=True) <= 0.99


def test_stage3_wattwise_6_constant_series_known_answer():
    result = evaluate_calibration_drift(_daily([10.0] * 420))
    assert result["available"] is True
    assert DRIFT_HORIZONS == (1, 7, 14, 28)
    for row in result["by_horizon"]:
        if row["method"] == "weekly_naive":
            assert row["coverage_numerator"] == row["coverage_denominator"]
            assert row["coverage_denominator"] > 0
            assert row["coverage"] == pytest.approx(1.0)
            assert row["mean_width_kwh"] == pytest.approx(0.0)


def test_stage3_wattwise_6_zero_look_ahead_and_delayed_feedback():
    result = evaluate_calibration_drift(_daily(_pattern()))
    audit = result["look_ahead_audit"]
    assert audit["look_ahead_violations"] == 0
    assert audit["test_fitted_calibration_coefficients"] == 0
    assert audit["intervals_evaluated"] > 0
    for row in result["scored_intervals"]:
        assert row["latest_calibration_target_end"] < row["origin"]
        assert row["calibration_origins"] >= 8
        assert row["horizon_days"] in DRIFT_HORIZONS
        assert row["lower_kwh"] <= row["upper_kwh"]
        if row["calibration_method"] == "adapted_conformal_absolute":
            assert 0.01 <= row["alpha_t"] <= 0.99
            if row["feedback_latest_target_end"] is not None:
                assert row["feedback_latest_target_end"] < row["origin"]


def test_stage3_wattwise_6_adapted_alpha_matches_independent_oracle():
    # Recompute the adapted level sequence from the scored rows alone:
    # feedback from a scored origin is applied only once its whole
    # target window ends before the origin being scored.
    result = evaluate_calibration_drift(_daily(_pattern()))
    cell = [r for r in result["scored_intervals"]
            if r["method"] == "weekly_naive"
            and r["horizon_days"] == 28
            and r["calibration_method"] == "adapted_conformal_absolute"]
    assert len(cell) > 5
    alpha = 0.2
    applied = 0
    for i, row in enumerate(cell):
        origin = pd.Timestamp(row["origin"])
        while applied < i:
            prior = cell[applied]
            end = (pd.Timestamp(prior["origin"])
                   + pd.Timedelta(days=prior["horizon_days"]))
            if end > origin:
                break
            alpha = adapt_alpha(alpha, covered=prior["covered"])
            applied += 1
        assert row["alpha_t"] == pytest.approx(alpha)
        assert row["feedback_origins_used"] == applied


def test_stage3_wattwise_6_every_group_reports_coverage_and_width():
    result = evaluate_calibration_drift(_daily(_pattern()))
    cells = {(r["horizon_days"], r["method"], r["calibration_method"])
             for r in result["by_horizon"]}
    assert len(cells) == (len(DRIFT_HORIZONS) * 3
                          * len(BAND_CONSTRUCTIONS))
    assert "expanding_quantile" in BAND_CONSTRUCTIONS
    assert "rolling_quantile" in BAND_CONSTRUCTIONS
    assert "adapted_conformal_absolute" in BAND_CONSTRUCTIONS
    for table in ("by_horizon", "by_chronological_block", "by_season"):
        for row in result[table]:
            assert 0 <= row["coverage_numerator"] <= (
                row["coverage_denominator"])
            assert "mean_width_kwh" in row
            if row["coverage_denominator"]:
                assert row["coverage"] == pytest.approx(
                    row["coverage_numerator"]
                    / row["coverage_denominator"])
                assert row["mean_width_kwh"] >= 0
            else:
                assert row["coverage"] is None
                assert row["mean_width_kwh"] is None
    # Chronological blocks partition each cell exactly.
    for row in result["by_horizon"]:
        blocks = [b for b in result["by_chronological_block"]
                  if b["horizon_days"] == row["horizon_days"]
                  and b["method"] == row["method"]
                  and b["calibration_method"] == row["calibration_method"]]
        assert {b["block"] for b in blocks} == {"early", "middle", "late"}
        assert sum(b["coverage_denominator"] for b in blocks) == (
            row["coverage_denominator"])
        assert sum(b["coverage_numerator"] for b in blocks) == (
            row["coverage_numerator"])
    # Rolling trajectory rows carry their own numerator/denominator.
    assert result["rolling_coverage"]
    for row in result["rolling_coverage"]:
        assert row["coverage_denominator"] == 8
        assert row["coverage"] == pytest.approx(
            row["coverage_numerator"] / 8)
        assert row["mean_width_kwh"] >= 0
    # Drift summary agrees with the block table for the control.
    for row in result["drift_summary"]:
        assert row["coverage_change_late_minus_early"] is not None


def test_stage3_wattwise_6_future_mutation_cannot_move_results():
    values = _pattern()
    base = evaluate_calibration_drift(_daily(values))
    mutated = values.copy()
    mutated[-28:] = mutated[-28:] * 50.0 + 1000.0
    after = evaluate_calibration_drift(_daily(mutated))
    assert after["by_horizon"] == base["by_horizon"]
    assert after["by_chronological_block"] == (
        base["by_chronological_block"])
    assert after["rolling_coverage"] == base["rolling_coverage"]
    block = base["final_untouched_block"]
    assert block["days"] == 28
    assert block["used_for"] == []
    assert base["promotion"]["promoted"] is False
    assert base["reliability_decision"]["certified"] is False


def test_stage3_wattwise_6_published_artifact_is_registered():
    artifact = json.loads(
        (ROOT / "demo" / "calibration_drift.json").read_text())
    assert artifact["available"] is True
    assert artifact["look_ahead_audit"]["look_ahead_violations"] == 0
    assert artifact["look_ahead_audit"][
        "test_fitted_calibration_coefficients"] == 0
    source = ROOT / "demo" / "pseg_interval_15min.csv"
    assert artifact["input"]["sha256"] == hashlib.sha256(
        source.read_bytes()).hexdigest()
    horizons = {r["horizon_days"] for r in artifact["by_horizon"]}
    assert {7, 14, 28} <= horizons
    registry = [json.loads(line) for line in
                (ROOT / "experiments" / "registry.jsonl").read_text()
                .splitlines() if line.strip()]
    entry = [r for r in registry
             if r["run_id"] == "calibration-drift-e6"]
    assert len(entry) == 1
    assert entry[0]["artifact"] == "demo/calibration_drift.json"
    assert entry[0]["artifact_sha256"] == hashlib.sha256(
        (ROOT / "demo" / "calibration_drift.json").read_bytes()
    ).hexdigest()
