"""Stage 3 wattwise E4: weather association falsification tests."""

import json

import numpy as np
import pandas as pd
import pytest

from wattwise.weather_falsification import (
    CANDIDATES,
    N_ORIGINS,
    N_SELECTION,
    REGIMES,
    THRESHOLD_GRID,
    WIN_MARGIN,
    _features_for_day,
    _paired_improvement,
    _summarize,
    _tune_threshold,
    load_daily_weather,
    run_weather_falsification,
)


def _synthetic_series(n=300, seed=11, weather_driven=True, slope=0.8,
                      noise=0.5):
    """Daily load plus an hourly weather frame with a smooth temperature.

    Temperature is a short seasonal cycle plus an AR(1) process, so the
    previous day's temperature is a genuine persistence forecast and
    weather signal is present in every window, selection and holdout
    alike. Load follows cooling degree-days above 65 F only when
    ``weather_driven`` is true.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n, freq="D")
    t = np.arange(n)
    seasonal = 72 + 8 * np.sin(2 * np.pi * t / 90.0)
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.7 * ar[i - 1] + rng.normal(0, 2.0)
    temp = seasonal + ar
    humidity = np.clip(60 + 10 * np.sin(2 * np.pi * t / 30.0)
                       + rng.normal(0, 5, n), 30, 100)
    weekday = np.array([1.0 if d.weekday() < 5 else -1.0 for d in index])
    cdd = np.clip(temp - 65, 0, None)
    load = 10 + weekday + (slope * cdd if weather_driven else 0.0) \
        + rng.normal(0, noise, n)
    daily = pd.DataFrame({"sum": load, "usable": True}, index=index)
    hours = []
    for day, temp_d, hum_d in zip(index, temp, humidity):
        for hour in range(24):
            hours.append({
                "timestamp": day + pd.Timedelta(hours=hour),
                "temperature_f": temp_d + 4 * np.sin(2 * np.pi * (hour - 9) / 24),
                "relative_humidity_pct": hum_d})
    return daily, pd.DataFrame(hours)


def _write_weather(tmp_path, frame):
    path = tmp_path / "weather.csv"
    frame.to_csv(path, index=False)
    return path


def test_stage3_wattwise_e4_protocol_constants():
    assert WIN_MARGIN == 0.05
    assert N_ORIGINS == 84
    assert N_SELECTION == 56
    assert 65.0 in THRESHOLD_GRID
    assert set(CANDIDATES) == {"cdd_threshold", "cdd_lagtemp",
                               "cdd_humidity", "ridge_weather",
                               "tree_weather"}
    assert set(REGIMES) == {"realized", "operational"}


def test_stage3_wattwise_e4_operational_features_ignore_target_day(tmp_path):
    daily, frame = _synthetic_series(n=60)
    path = _write_weather(tmp_path, frame)
    weather = load_daily_weather(path)
    history = daily["sum"]
    day = daily.index[30]
    before = _features_for_day(history, weather, day, "operational", 65.0)
    changed = weather.copy()
    changed.loc[day, "temp_f"] = 120.0
    changed.loc[day, "humidity_pct"] = 5.0
    after = _features_for_day(history, changed, day, "operational", 65.0)
    assert before == after
    realized_before = _features_for_day(history, weather, day, "realized",
                                        65.0)
    realized_after = _features_for_day(history, changed, day, "realized",
                                       65.0)
    assert realized_before != realized_after
    assert realized_after["temp"] == 120.0


def test_stage3_wattwise_e4_missing_weather_is_absent_not_zero(tmp_path):
    daily, frame = _synthetic_series(n=60)
    path = _write_weather(tmp_path, frame)
    weather = load_daily_weather(path)
    history = daily["sum"]
    day = daily.index[30]
    gapped = weather.drop(index=daily.index[29])
    assert _features_for_day(history, gapped, day, "operational",
                             65.0) is None
    assert load_daily_weather(tmp_path / "nope.csv") is None


def test_stage3_wattwise_e4_weather_driven_load_passes(tmp_path):
    daily, frame = _synthetic_series(weather_driven=True)
    result = run_weather_falsification(
        daily, _write_weather(tmp_path, frame), n_origins=40, n_selection=28)
    assert result["available"] is True
    assert result["protocol"]["origins"] == 40
    assert result["protocol"]["selection_origins"] == 28
    assert result["protocol"]["holdout_origins"] == 12
    assert result["decision"]["decision"] == "YES"
    assert result["decision"]["winner"] in CANDIDATES
    assert result["decision"]["best_operational_improvement"] >= WIN_MARGIN
    assert result["decision"]["best_operational_improvement_vs_weekday_only"] \
        >= WIN_MARGIN
    for candidate in result["candidates"]:
        for regime in REGIMES:
            row = candidate[regime]
            assert row["holdout_mae"] is None or np.isfinite(row["holdout_mae"])


def test_stage3_wattwise_e4_weather_independent_load_fails(tmp_path):
    daily, frame = _synthetic_series(weather_driven=False, seed=23)
    result = run_weather_falsification(
        daily, _write_weather(tmp_path, frame), n_origins=40, n_selection=28)
    assert result["available"] is True
    assert result["decision"]["decision"] == "NO"
    assert result["decision"]["winner"] is None
    # The guard does the work here: the candidates clear the median
    # baseline by re-estimating the weekday pattern, but do not clear
    # the weekday-only fit on the same window, so the win is not weather.
    assert result["decision"]["best_operational_improvement_vs_weekday_only"] \
        < WIN_MARGIN


def test_stage3_wattwise_e4_deterministic(tmp_path):
    daily, frame = _synthetic_series(weather_driven=True)
    path = _write_weather(tmp_path, frame)
    first = run_weather_falsification(daily, path, n_origins=12,
                                      n_selection=8)
    second = run_weather_falsification(daily, path, n_origins=12,
                                       n_selection=8)
    assert json.dumps(first, sort_keys=True) \
        == json.dumps(second, sort_keys=True)


def test_stage3_wattwise_e4_threshold_uses_selection_only(tmp_path):
    daily, frame = _synthetic_series(weather_driven=True)
    path = _write_weather(tmp_path, frame)
    weather = load_daily_weather(path)
    history = daily["sum"]
    origins = history.index[-24:]
    actual = history.reindex(origins).to_numpy(dtype=float)
    chosen, scores = _tune_threshold(history, weather, origins[:16],
                                     actual[:16], "realized")
    assert chosen == min(
        (s for s in scores if s["selection_mae"] is not None),
        key=lambda s: (s["selection_mae"], s["threshold"]))["threshold"]
    # Corrupting weather on and after the first holdout origin must not
    # move the choice: holdout data never enters selection.
    corrupted = weather.copy()
    corrupted.loc[origins[16]:, "temp_f"] = 120.0
    corrupted.loc[origins[16]:, "humidity_pct"] = 5.0
    chosen_again, scores_again = _tune_threshold(
        history, corrupted, origins[:16], actual[:16], "realized")
    assert chosen_again == chosen
    assert scores_again == scores


def test_stage3_wattwise_e4_small_data_unavailable(tmp_path):
    daily, frame = _synthetic_series(n=100)
    result = run_weather_falsification(
        daily, _write_weather(tmp_path, frame))
    assert result["available"] is False


def test_stage3_wattwise_e4_summarize_and_paired_improvement():
    assert _summarize([None, None], [10.0, 11.0]) == {
        "origins": 0, "mae": None, "bias": None, "wape": None}
    improvement, paired, count = _paired_improvement(
        [10.0, 11.0], [12.0, 13.0], [10.0, 11.0])
    assert improvement == pytest.approx(1.0)
    assert paired == pytest.approx(2.0)
    assert count == 2
    assert _paired_improvement([None], [12.0], [10.0])[0] is None


def test_stage3_wattwise_e4_reduced_real_data(tmp_path):
    from pathlib import Path

    from wattwise.decision_analysis import interval_quality, read_intervals
    root = Path(__file__).resolve().parents[1] / "demo"
    intervals = read_intervals(root / "pseg_interval_15min.csv")
    daily, _quality = interval_quality(intervals)
    result = run_weather_falsification(
        daily, root / "household_weather.csv", n_origins=10, n_selection=6)
    assert result["available"] is True
    assert result["protocol"]["origins"] == 10
    assert result["decision"]["decision"] in ("YES", "NO")
    assert np.isfinite(result["control"]["holdout_mae"])
    for candidate in result["candidates"]:
        for regime in REGIMES:
            row = candidate[regime]
            assert row["holdout_mae"] is None or np.isfinite(row["holdout_mae"])
