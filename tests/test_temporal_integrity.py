"""Stage 3 wattwise P2 part 1: temporal integrity of the forecast benchmark.

Every feature must be known at issuance, and every training or calibration
target must end before the origin it informs. These tests attack both rules
with adversarial future values.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from wattwise.forecast_experiments import (  # noqa: E402
    FeatureSpec,
    TemporalIntegrityError,
    admissible_rows,
    assert_target_end_embargo,
    build_feature_row,
    calibration_origins,
    daily_feature_specs,
    direct_training_origins,
    issue_time_dataset,
    quarter_hour_issue_time_dataset,
    synthetic_fixture,
)


def _daily(n=200, seed=3):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.Series(10.0 + rng.normal(0, 0.5, n), index=index)


def test_stage3_wattwise_2_part_1_future_injection_cannot_move_features():
    series = _daily()
    origin = series.index[150]
    specs = daily_feature_specs()
    clean = build_feature_row(series, origin, origin, specs)
    poisoned = series.copy()
    poisoned.loc[origin:] = 1.0e9
    attacked = build_feature_row(poisoned, origin, origin, specs)
    assert clean.values == attacked.values
    for name, meta in clean.provenance.items():
        if meta["source"] == "observed":
            assert pd.Timestamp(meta["latest_source_timestamp"]) < origin, name
            assert meta["known_at_issuance"] is True, name


def test_stage3_wattwise_2_part_1_dataset_slices_strictly_before_origin():
    series = _daily()
    origin = series.index[150]
    dataset = issue_time_dataset(series, origin)
    assert dataset.history.index.max() < origin
    assert dataset.origin == origin
    poisoned = series.copy()
    poisoned.loc[origin:] = -5.0e8
    attacked = issue_time_dataset(poisoned, origin)
    pd.testing.assert_series_equal(dataset.history, attacked.history)
    with pytest.raises(TemporalIntegrityError):
        issue_time_dataset(series, origin, strict=True)


def test_stage3_wattwise_2_part_1_same_day_observed_feature_refused():
    with pytest.raises(TemporalIntegrityError):
        FeatureSpec("leaked_today", lag_days=0)
    calendar = FeatureSpec("is_weekend", lag_days=0, known_in_advance=True)
    assert calendar.known_in_advance is True
    with pytest.raises(TemporalIntegrityError):
        FeatureSpec("negative_lag", lag_days=-1)


def test_stage3_wattwise_2_part_1_recursive_feature_needs_prediction():
    series = _daily()
    origin = series.index[150]
    target = origin + pd.Timedelta(days=3)
    specs = [FeatureSpec("lag_1", lag_days=1)]
    with pytest.raises(TemporalIntegrityError):
        build_feature_row(series, origin, target, specs)
    predicted = {origin + pd.Timedelta(days=i): 11.0 + i for i in range(3)}
    row = build_feature_row(series, origin, target, specs, predicted=predicted)
    assert row.values["lag_1"] == 13.0
    assert row.provenance["lag_1"]["source"] == "recursive_prediction"
    assert row.provenance["lag_1"]["known_at_issuance"] is False


def test_stage3_wattwise_2_part_1_target_end_embargo_boundary():
    origin = pd.Timestamp("2025-06-01")
    rows = [
        {"target_start": origin - pd.Timedelta(days=7),
         "target_end": origin},
        {"target_start": origin - pd.Timedelta(days=6),
         "target_end": origin + pd.Timedelta(days=1)},
        {"target_start": origin, "target_end": origin + pd.Timedelta(days=7)},
    ]
    kept = admissible_rows(rows, origin)
    assert kept == rows[:1]
    assert_target_end_embargo(rows[:1], origin)
    with pytest.raises(TemporalIntegrityError):
        assert_target_end_embargo(rows, origin)


def test_stage3_wattwise_2_part_1_direct_and_calibration_origins_embargoed():
    series = _daily(400)
    origin = series.index[350]
    for horizon in (1, 7, 14, 28):
        for train_origin in direct_training_origins(series, origin, horizon):
            assert train_origin + pd.Timedelta(days=horizon) <= origin
        for cal_origin in calibration_origins(series, origin, horizon):
            assert cal_origin + pd.Timedelta(days=horizon) <= origin


def test_stage3_wattwise_2_part_1_quarter_hour_issue_time_dataset():
    index = pd.date_range("2025-01-01", periods=96 * 40, freq="15min")
    rng = np.random.default_rng(5)
    intervals = pd.Series(0.4 + rng.normal(0, 0.02, len(index)), index=index)
    origin = index[96 * 30]
    dataset = quarter_hour_issue_time_dataset(intervals, origin)
    assert dataset.history.index.max() < origin
    assert dataset.target_index[0] == origin
    assert len(dataset.target_index) == 96
    for name, meta in dataset.feature_provenance.items():
        if meta["source"] == "observed":
            assert pd.Timestamp(meta["latest_source_timestamp"]) < origin, name
    poisoned = intervals.copy()
    poisoned.loc[origin:] = 1.0e9
    attacked = quarter_hour_issue_time_dataset(poisoned, origin)
    assert dataset.features == attacked.features
    # Weekday 15:00 to 19:00 is the declared peak window: 16 slots a day.
    weekday = pd.Timestamp("2025-01-13")  # a Monday
    monday = quarter_hour_issue_time_dataset(intervals, weekday)
    assert sum(monday.peak_mask) == 16


def test_stage3_wattwise_2_part_1_fixture_is_labelled_synthetic():
    fixture = synthetic_fixture()
    assert fixture["provenance"] == "synthetic_fixture"
    assert "not measured" in fixture["description"]
    assert len(fixture["daily"]) == len(fixture["peak_daily"])
    assert (fixture["peak_daily"] <= fixture["daily"]).all()
