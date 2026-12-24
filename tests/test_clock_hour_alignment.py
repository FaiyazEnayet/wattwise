"""Anomaly and disaggregation math aligns by clock hour, not position.

Real meter exports end mid-day and contain daylight-saving days.
The typical-weekday profile used to reshape the selected hours into
(-1, 24) rows, so one partial day either crashed it outright (the
shipped export ends on a 15-hour Saturday) or silently shifted every
later day into the wrong hours. The anomaly explanation and the
daily disaggregation took the first 24 values positionally, dropping
the fall-back day's last hour and misaligning every hour after the
spring-forward gap. These tests pin clock-hour alignment.
"""

import datetime as dt

import numpy as np
import pandas as pd

from wattwise.anomalies import explain_anomaly, typical_weekday_profile
from wattwise.disagg import _default_shapes, disaggregate


def _hourly(days):
    """days: list of (date, {hour: kwh}) with a 0.1 kWh floor hour."""
    stamps, values = [], []
    for date, overrides in days:
        for hour in range(24):
            stamps.append(pd.Timestamp(date) + pd.Timedelta(hours=hour))
            values.append(overrides.get(hour, 0.1))
    return pd.Series(values, index=pd.DatetimeIndex(stamps))


def test_typical_profile_survives_partial_final_day():
    # Eight full Saturdays plus a final Saturday cut off at 15:00,
    # the shape of the shipped interval export. Reshaping the
    # selected hours positionally cannot form 24-wide rows here.
    saturdays = [dt.date(2026, 9, 5) + dt.timedelta(weeks=i)
                 for i in range(8)]
    hourly = _hourly([(d, {18: 2.0}) for d in saturdays])
    partial = _hourly([(saturdays[-1] + dt.timedelta(weeks=1),
                        {18: 2.0})]).iloc[:15]
    hourly = pd.concat([hourly, partial])
    prof = typical_weekday_profile(hourly, 5)  # Saturday
    assert len(prof) == 24
    assert prof[18] > 1.5  # the evening hour stays at 18:00
    assert prof[3] < 0.5


def test_typical_profile_ignores_gap_shift():
    # A missing 03:00 reading on one day must not pull that day's
    # evening peak into the 17:00 slot of the profile.
    mondays = [dt.date(2026, 9, 7) + dt.timedelta(weeks=i)
               for i in range(8)]
    hourly = _hourly([(d, {18: 3.0}) for d in mondays])
    gap_day = pd.Timestamp(mondays[3])
    hourly = hourly.drop(gap_day + pd.Timedelta(hours=3))
    prof = typical_weekday_profile(hourly, 0)  # Monday
    assert prof[18] > 2.5
    assert prof[17] < 0.5


def test_explain_anomaly_spring_forward_day_aligns_by_clock():
    # 2026-03-08 has no 02:00 hour in America/New_York. A spike at
    # 18:00 clock time must be reported at 18:00, not shifted to
    # 17:00 by positional indexing, and the day must not crash.
    index = pd.date_range("2026-03-08", periods=23, freq="h",
                          tz="America/New_York")
    values = np.full(23, 0.1)
    values[index.hour == 18] = 3.1
    hourly = pd.Series(values, index=index)
    exp = explain_anomaly(hourly, dt.date(2026, 3, 8),
                          _default_shapes(), np.full(24, 0.1))
    assert exp["peak_hours"][0] == 18
    assert abs(exp["excess_kwh"] - 3.0) < 0.01


def test_explain_anomaly_fall_back_day_keeps_last_hour():
    # 2026-11-01 has 25 absolute hours. The 23:00 spike is the 25th
    # value; taking the first 24 positionally dropped it entirely.
    index = pd.date_range("2026-11-01", periods=25, freq="h",
                          tz="America/New_York")
    values = np.full(25, 0.1)
    values[-1] = 3.1  # 23:00 EST
    hourly = pd.Series(values, index=index)
    exp = explain_anomaly(hourly, dt.date(2026, 11, 1),
                          _default_shapes(), np.full(24, 0.1))
    assert exp["peak_hours"][0] == 23
    # 3.0 kWh of spike plus the duplicated 01:00 hour's extra
    # 0.1 kWh over the single-hour baseline: energy is conserved.
    assert abs(exp["excess_kwh"] - 3.1) < 0.01


def test_disaggregate_includes_spring_forward_day():
    # A 23-hour spring-forward day is a complete day of meter data;
    # it used to be skipped for having fewer than 24 values, while
    # a 25-hour fall-back day lost its last hour.
    spring = pd.date_range("2026-03-08", periods=23, freq="h",
                           tz="America/New_York")
    fall = pd.date_range("2026-11-01", periods=25, freq="h",
                         tz="America/New_York")
    hourly = pd.concat([
        pd.Series(np.full(23, 0.2), index=spring),
        pd.Series(np.full(25, 0.2), index=fall),
    ])
    out = disaggregate(hourly)
    assert dt.date(2026, 3, 8) in out.index
    assert dt.date(2026, 11, 1) in out.index
    # Attributed energy tracks the metered day totals (4.6 and
    # 5.0 kWh) instead of dropping an hour from either day.
    assert abs(out.loc[dt.date(2026, 3, 8)].sum() - 4.6) < 0.5
    assert abs(out.loc[dt.date(2026, 11, 1)].sum() - 5.0) < 0.5


def test_disaggregate_skips_partial_day():
    # A day cut off at 15:00 is not a complete day and stays out,
    # so its truncated total is never attributed as a full day.
    full = _hourly([(dt.date(2026, 9, 7), {})])
    partial = _hourly([(dt.date(2026, 9, 8), {})]).iloc[:15]
    out = disaggregate(pd.concat([full, partial]))
    assert dt.date(2026, 9, 7) in out.index
    assert dt.date(2026, 9, 8) not in out.index


def test_daily_anomalies_ignores_partial_final_day():
    # A final day cut off at 15:00 sums to a fraction of a full day.
    # It is not a low-usage anomaly and must not enter the baseline.
    from wattwise.anomalies import daily_anomalies
    days = [dt.date(2026, 8, 3) + dt.timedelta(days=i) for i in range(70)]
    hourly = _hourly([(d, {18: 1.0 + (i % 5) * 0.1})
                      for i, d in enumerate(days)])
    partial = _hourly([(days[-1] + dt.timedelta(days=1), {})]).iloc[:15]
    hourly = pd.concat([hourly, partial])
    anoms = daily_anomalies(hourly, min_history=8)
    assert (days[-1] + dt.timedelta(days=1)) not in set(anoms.get("date", []))
