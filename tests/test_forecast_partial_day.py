"""The month-end forecast must not drop the rest of today.

Meter data almost never ends at 23:00. When the latest reading is
midday, the old forecast treated the partial current day as fully
observed: it fit the model on that partial day as if it were a whole
day, counted only the morning in actual kWh, and forecast from
tomorrow onward, so the rest of today (including the 3 to 7 PM peak
window) vanished from the projection. On a flat 10 kWh/day house
read at noon on October 15, the month projected to 301.3 kWh and
$86.77 instead of 310 kWh and $89.45.
"""

import numpy as np
import pandas as pd
import pytest

from wattwise.forecast import BillForecaster, forecast_month_bill
from wattwise.rates import Rate194


def _flat(end, kwh_per_day=10.0):
    idx = pd.date_range("2026-08-01", end, freq="h")
    return pd.Series(kwh_per_day / 24.0, index=idx)


def test_midday_reading_projects_the_full_month():
    out = forecast_month_bill(_flat("2026-10-15 12:00"), Rate194())
    total = out["actual_kwh"] + out["forecast_kwh"]
    assert total == pytest.approx(310.0, abs=1.0)
    complete = forecast_month_bill(_flat("2026-10-15 23:00"), Rate194())
    # The projected kWh match; the priced bill can differ slightly
    # because the forecast remainder is priced at the month-to-date
    # peak mix observed so far.
    assert out["bill_forecast"] == pytest.approx(
        complete["bill_forecast"], abs=0.75)


def test_earlier_in_the_day_projects_the_same_month():
    morning = forecast_month_bill(_flat("2026-10-15 06:00"), Rate194())
    evening = forecast_month_bill(_flat("2026-10-15 20:00"), Rate194())
    for out in (morning, evening):
        total = out["actual_kwh"] + out["forecast_kwh"]
        assert total == pytest.approx(310.0, abs=1.0)


def test_partial_last_day_of_month_still_forecasts_the_remainder():
    out = forecast_month_bill(_flat("2026-10-31 12:00"), Rate194())
    total = out["actual_kwh"] + out["forecast_kwh"]
    assert total == pytest.approx(310.0, abs=1.0)
    assert out["forecast_kwh"] > 0


def test_complete_day_behavior_unchanged():
    out = forecast_month_bill(_flat("2026-10-15 23:00"), Rate194())
    assert out["actual_kwh"] == pytest.approx(150.0)
    assert out["forecast_kwh"] == pytest.approx(160.0, abs=1.0)
    assert out["days_so_far"] + len(out["daily_forecast"]) == 31


def test_fit_ignores_partial_first_and_last_days():
    # Exact 10 kWh/day load, but the series starts at noon on day 1
    # and ends at noon on the last day. Fitting those two partial
    # days as whole days would drag the level down.
    idx = pd.date_range("2026-08-01 12:00", "2026-09-26 12:00",
                        freq="h")
    hourly = pd.Series(10.0 / 24.0, index=idx)
    model = BillForecaster(n_fourier=0).fit(hourly)
    pred = model.predict_days(pd.date_range("2026-09-27", periods=7,
                                            freq="D"))
    assert pred["forecast_kwh"].to_numpy() == pytest.approx(
        np.full(7, 10.0), abs=0.05)
