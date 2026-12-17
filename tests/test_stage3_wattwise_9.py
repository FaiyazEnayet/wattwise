"""Stage 3 wattwise P9: model audit suite, ablations and shift tests.

Every ablation, sweep arm and stress arm is scored on the identical
chronological origins and evaluation targets as the many-origin
study, and the final untouched block is used zero times for
selection. Synthetic fixtures are labelled as such and are never
household findings.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wattwise.decision_analysis import predict_daily  # noqa: E402
from wattwise.model_audit import (  # noqa: E402
    ABLATIONS,
    REGULARIZATION_GRID,
    WEATHER_THRESHOLDS_F,
    evaluate_model_audit,
    ridge_path,
)


def _daily(values, start="2025-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"sum": np.asarray(values, dtype=float),
                         "usable": True}, index=index)


def _pattern(days=560):
    # Labelled synthetic fixture: weekday pattern, a slow seasonal
    # wave and a level shift, spanning more than one seasonal cycle
    # so season-restricted training can run in both directions.
    t = np.arange(days)
    index = pd.date_range("2025-01-01", periods=days, freq="D")
    return (10.0 + (index.weekday.to_numpy() >= 5) * 3.0
            + 4.0 * np.maximum(np.sin(2 * np.pi * (t - 100) / 365.0), 0)
            + (t >= 400) * 2.0)


def _weather(days=560, start="2025-01-01"):
    # Labelled synthetic fixture temperature, warm in summer.
    t = np.arange(days)
    index = pd.date_range(start, periods=days, freq="D")
    temp = 55.0 + 25.0 * np.sin(2 * np.pi * (t - 100) / 365.0)
    return pd.Series(temp, index=index)


def test_stage3_wattwise_9_full_ridge_reproduces_incumbent():
    # Known answer: the audit full-feature ridge at the incumbent
    # penalty is exactly decision_analysis ridge_ar, so every
    # ablation delta is measured against the shipped candidate.
    daily = _daily(_pattern())
    history = daily["sum"].iloc[:300]
    dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1),
                          periods=28, freq="D")
    audit_path, info = ridge_path(history, dates, groups=ABLATIONS["full"],
                                  penalty=10.0)
    incumbent = predict_daily(history, dates, "ridge_ar")
    assert audit_path == pytest.approx(incumbent, abs=1e-9)
    assert info["n_features"] == 11
    assert info["failures"] == []


def test_stage3_wattwise_9_constant_series_known_answer():
    result = evaluate_model_audit(_daily([10.0] * 420))
    assert result["available"] is True
    for row in result["ablations"]:
        # Ridge shrinkage leaves a residual of order 1e-3 kWh
        # on the 28-day total of a constant series.
        assert row["mae_kwh"] == pytest.approx(0.0, abs=0.01)
    audit = result["comparison_audit"]
    assert audit["unequal_comparisons"] == 0
    assert audit["final_block_selection_uses"] == 0


def test_stage3_wattwise_9_identical_origins_and_targets():
    result = evaluate_model_audit(_daily(_pattern()),
                                  daily_temp_f=_weather())
    audit = result["comparison_audit"]
    assert audit["unequal_comparisons"] == 0
    assert audit["final_block_selection_uses"] == 0
    assert audit["origins"] == result["origins"]["count"] > 0
    # Every scored arm reports the same origin count per horizon.
    for section in ("ablations", "regularization_sweep",
                    "weather_arms", "missing_data_stress"):
        counts = {(r["horizon_days"], r["origins"])
                  for r in result[section] if r["status"] == "measured"}
        assert counts == {(h, audit["origins"]) for h in (7, 14, 28)}, section
    names = {r["variant"] for r in result["ablations"]}
    assert names == set(ABLATIONS) | {"weekly_naive"}
    assert {r["penalty"] for r in result["regularization_sweep"]} == \
        set(REGULARIZATION_GRID)
    assert {r["threshold_f"] for r in result["weather_threshold_sweep"]} == \
        set(WEATHER_THRESHOLDS_F)


def test_stage3_wattwise_9_weather_arms_labelled_honestly():
    result = evaluate_model_audit(_daily(_pattern()),
                                  daily_temp_f=_weather())
    arms = {r["variant"]: r for r in result["weather_arms"]}
    assert arms["realized_conditional_weather"]["availability"] == \
        "conditional_on_realized_weather_not_available_at_issuance"
    assert arms["available_persistence_weather"]["availability"] == \
        "available_at_issuance"
    issued = result["issued_weather"]
    assert issued["status"] == "not_measured"
    # Without a temperature series the weather arms refuse rather
    # than substituting zeros, and the rest of the audit still runs.
    bare = evaluate_model_audit(_daily(_pattern()))
    assert bare["weather_arms"][0]["status"] == "not_measured"
    assert bare["comparison_audit"]["unequal_comparisons"] == 0


def test_stage3_wattwise_9_final_block_mutation_moves_nothing():
    values = _pattern()
    base = evaluate_model_audit(_daily(values), daily_temp_f=_weather())
    mutated = values.copy()
    mutated[-28:] = mutated[-28:] * 50.0 + 1000.0
    temp = _weather()
    temp.iloc[-28:] = temp.iloc[-28:] + 80.0
    after = evaluate_model_audit(_daily(mutated), daily_temp_f=temp)
    for section in ("ablations", "regularization_sweep", "weather_arms",
                    "weather_threshold_sweep", "season_shift",
                    "missing_data_stress", "exclusion_sensitivity",
                    "selection"):
        assert after[section] == base[section], section
    assert base["final_untouched_block"]["used_for"] == []


def test_stage3_wattwise_9_selection_uses_selection_origins_only():
    result = evaluate_model_audit(_daily(_pattern()),
                                  daily_temp_f=_weather())
    selection = result["selection"]
    origins = result["origins"]["dates"]
    assert selection["selection_origins"] == origins[:len(
        selection["selection_origins"])]
    assert selection["evaluation_origins"] == origins[len(
        selection["selection_origins"]):]
    assert selection["selected_threshold_f"] in WEATHER_THRESHOLDS_F
    assert selection["selected_penalty"] in REGULARIZATION_GRID
    # Nothing is promoted from an exploratory audit.
    assert result["promotion"]["promoted"] is False
    assert result["exploratory"] is True
    assert result["comparisons_made"] > 20


def test_stage3_wattwise_9_season_shift_and_stress_recorded():
    result = evaluate_model_audit(_daily(_pattern()),
                                  daily_temp_f=_weather())
    shift = {(r["train_season"], r["eval_season"]): r
             for r in result["season_shift"]}
    assert ("summer", "winter") in shift
    assert ("winter", "summer") in shift
    for row in result["season_shift"]:
        if row["status"] == "measured":
            assert row["origins"] > 0
            assert row["mae_kwh"] >= 0
        else:
            assert row["status"] == "not_measured"
            assert row["reason"]
    stress = {r["variant"] for r in result["missing_data_stress"]}
    assert {"full_ridge__drop_every_7th_day",
            "full_ridge__drop_recent_7_days",
            "weekly_naive__drop_recent_7_days"} <= stress
    for row in result["missing_data_stress"]:
        assert row["masked_share"] > 0
    # Failures, complexity and prediction cost are recorded per arm.
    for row in result["ablations"]:
        assert "failures" in row and "n_features" in row
        assert row["fit_predict_ops_per_origin"] > 0


def test_stage3_wattwise_9_committed_artifact_matches_protocol():
    artifact = json.loads(
        (ROOT / "demo" / "model_audit.json").read_text(encoding="utf-8"))
    assert artifact["origins"]["count"] == 31
    assert artifact["origins"]["first"] == "2026-01-18"
    assert artifact["origins"]["last"] == "2026-09-07"
    assert artifact["final_untouched_block"]["start"] == "2026-10-09"
    assert artifact["comparison_audit"]["unequal_comparisons"] == 0
    assert artifact["comparison_audit"]["final_block_selection_uses"] == 0
    assert artifact["input"]["path"] == "demo/pseg_interval_15min.csv"
    assert artifact["weather_input"]["path"] == \
        "demo/household_weather.csv"
    # The full ridge row reproduces the many-origin ridge numbers.
    full = {(r["horizon_days"]): r for r in artifact["ablations"]
            if r["variant"] == "full"}
    horizon = json.loads(
        (ROOT / "demo" / "horizon_origins.json").read_text(
            encoding="utf-8"))
    ridge = {r["horizon_days"]: r for r in horizon["by_horizon"]
             if r["method"] == "ridge_ar"}
    for h in (7, 14, 28):
        assert full[h]["mae_kwh"] == pytest.approx(
            ridge[h]["mae_kwh"], abs=1e-6)
