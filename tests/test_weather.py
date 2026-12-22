"""Weather correlation tests: known slopes are recovered."""

import numpy as np
import pandas as pd
import pytest

from wattwise.weather import temperature_sensitivity, degree_days


def _synthetic_weather_load(seed=5, days=90, cool_slope=1.5, heat_slope=0.8,
                            temp_mean=75.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-07-14", periods=days * 24, freq="h")
    temp = temp_mean + 8 * np.sin(2 * np.pi * (idx.hour - 9) / 24) \
        + 6 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 6)) \
        + rng.normal(0, 1.0, len(idx))
    temp_f = pd.Series(temp, index=idx)
    dd = degree_days(temp_f)
    daily_base = 10 + rng.normal(0, 0.5, days)
    daily_kwh = daily_base + cool_slope * dd["cdd"] + heat_slope * dd["hdd"]
    hourly = pd.Series(np.repeat((daily_kwh / 24).to_numpy(), 24), index=idx)
    return hourly, temp_f


def test_recovers_cooling_slope():
    hourly, temp = _synthetic_weather_load(cool_slope=1.5, heat_slope=0.0)
    out = temperature_sensitivity(hourly, temp)
    assert abs(out["cooling_kwh_per_cdd"] - 1.5) < 0.25
    assert out["r_squared"] > 0.8


def test_recovers_heating_slope():
    hourly, temp = _synthetic_weather_load(cool_slope=0.0, heat_slope=0.8,
                                           temp_mean=50.0)
    out = temperature_sensitivity(hourly, temp)
    assert abs(out["heating_kwh_per_hdd"] - 0.8) < 0.25


def test_degree_days_definition():
    idx = pd.date_range("2026-10-01", periods=48, freq="h")
    temp = pd.Series([70.0] * 24 + [60.0] * 24, index=idx)
    dd = degree_days(temp)
    assert abs(dd["cdd"].iloc[0] - 5.0) < 1e-9
    assert abs(dd["hdd"].iloc[1] - 5.0) < 1e-9
    assert dd["cdd"].iloc[1] == 0.0


def _exact_cooling_load(days=60):
    """Load that is exactly 10 + 2 kWh per cooling degree-day.

    Daily mean temperature alternates 65 F and 85 F, so the true
    cooling slope is 2.0 and the true base is 10 kWh/day.
    """
    idx = pd.date_range("2026-07-01", periods=days * 24, freq="h")
    daily_temp = np.where(np.arange(days) % 2, 85.0, 65.0)
    temp = pd.Series(np.repeat(daily_temp, 24), index=idx)
    daily_kwh = 10.0 + 2.0 * np.clip(daily_temp - 65.0, 0, None)
    hourly = pd.Series(np.repeat(daily_kwh / 24, 24), index=idx)
    return hourly, temp


def test_missing_weather_days_are_not_neutral_days():
    hourly, temp = _exact_cooling_load()
    # Temperature data stops halfway through the load history. The
    # uncovered days used to enter the fit as 65 F days (zero CDD and
    # zero HDD), dragging the recovered slope from 2.0 down to 1.33.
    out = temperature_sensitivity(hourly, temp.iloc[:30 * 24])
    assert out["days_used"] == 30
    assert out["daily"].index.max() == pd.Timestamp("2026-07-30")
    assert out["cooling_kwh_per_cdd"] == pytest.approx(2.0)
    assert out["base_kwh_per_day"] == pytest.approx(10.0)
    assert out["r_squared"] == pytest.approx(1.0)


def test_incomplete_days_are_excluded_from_the_fit():
    hourly, temp = _exact_cooling_load()
    # Keep only the first three hours of one hot day's temperature.
    # That partial mean is not the day's mean temperature, so the day
    # must drop out instead of entering with a fabricated degree-day.
    hot_day = pd.Timestamp("2026-07-02")
    keep = ~((temp.index.normalize() == hot_day) & (temp.index.hour >= 3))
    out = temperature_sensitivity(hourly, temp[keep])
    assert out["days_used"] == 59
    assert hot_day not in out["daily"].index
    assert out["cooling_kwh_per_cdd"] == pytest.approx(2.0)

    # The same holds on the load side: a partial load day is not a
    # full day of energy.
    keep_load = ~((hourly.index.normalize() == hot_day)
                  & (hourly.index.hour >= 3))
    out = temperature_sensitivity(hourly[keep_load], temp)
    assert out["days_used"] == 59
    assert hot_day not in out["daily"].index
    assert out["cooling_kwh_per_cdd"] == pytest.approx(2.0)


def test_degree_days_omits_missing_and_incomplete_days():
    hourly, temp = _exact_cooling_load(days=6)
    # Drop one whole day and most of another.
    keep = temp.index.normalize() != pd.Timestamp("2026-07-03")
    keep &= ~((temp.index.normalize() == pd.Timestamp("2026-07-04"))
              & (temp.index.hour >= 3))
    dd = degree_days(temp[keep])
    assert list(dd.index) == [pd.Timestamp(day) for day in
                              ("2026-07-01", "2026-07-02",
                               "2026-07-05", "2026-07-06")]


def test_too_few_overlapping_complete_days_raises():
    hourly, temp = _exact_cooling_load()
    with pytest.raises(ValueError, match="at least 4 complete days"):
        temperature_sensitivity(hourly, temp.iloc[:2 * 24])
    # No overlap at all is an error too, not a neutral-weather fit.
    shifted = temp.copy()
    shifted.index = shifted.index + pd.Timedelta(days=365)
    with pytest.raises(ValueError, match="at least 4 complete days"):
        temperature_sensitivity(hourly, shifted)
