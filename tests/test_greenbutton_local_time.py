"""Green Button readings land in household local time, on any host.

Epoch seconds are absolute time. The reader used to convert them in
the host machine's timezone, so the same PSEG export read on a UTC
server stamped the 3 PM peak hour as 7 PM and priced it off-peak.
These tests pin the conversion to the household timezone (America/
New_York by default, matching the strict ingest path) and the
allocation of readings that straddle an hour boundary.
"""

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

from wattwise.greenbutton import read_greenbutton_xml
from wattwise.rates import Rate194, is_peak_hour


def _feed(readings):
    """readings: list of (epoch_seconds, duration_seconds, watt_hours)."""
    blocks = "".join(
        "<espi:IntervalReading>"
        f"<espi:timePeriod><espi:start>{start}</espi:start>"
        f"<espi:duration>{duration}</espi:duration></espi:timePeriod>"
        f"<espi:value>{value}</espi:value>"
        "</espi:IntervalReading>"
        for start, duration, value in readings)
    return ('<feed xmlns="http://www.w3.org/2005/Atom" '
            'xmlns:espi="http://naesb.org/espi"><entry><content>'
            f"<espi:IntervalBlock>{blocks}</espi:IntervalBlock>"
            "</content></entry></feed>")


def _epoch(year, month, day, hour, minute=0):
    return int(dt.datetime(year, month, day, hour, minute,
                           tzinfo=dt.timezone.utc).timestamp())


def test_summer_peak_hour_stamped_in_new_york_time():
    # 2026-07-01 19:00 UTC is 15:00 EDT, the first Rate 194 peak hour
    # of a Wednesday. On a UTC host this used to stamp as 19:00.
    s = read_greenbutton_xml(_feed([(_epoch(2026, 7, 1, 19), 3600, 1000)]))
    assert s.index[0] == pd.Timestamp("2026-07-01 15:00")
    assert s.iloc[0] == 1.0
    assert is_peak_hour(s.index[0].to_pydatetime())
    assert Rate194().marginal_price(s.index[0].to_pydatetime()) > 0.40


def test_winter_peak_hour_uses_standard_time_offset():
    # 2026-01-15 20:00 UTC is 15:00 EST (Thursday).
    s = read_greenbutton_xml(_feed([(_epoch(2026, 1, 15, 20), 3600, 500)]))
    assert s.index[0] == pd.Timestamp("2026-01-15 15:00")
    assert is_peak_hour(s.index[0].to_pydatetime())


def test_timezone_is_a_declared_parameter():
    epoch = _epoch(2026, 7, 1, 19)
    utc = read_greenbutton_xml(_feed([(epoch, 3600, 1000)]), tz="UTC")
    assert utc.index[0] == pd.Timestamp("2026-07-01 19:00")
    chicago = read_greenbutton_xml(
        _feed([(epoch, 3600, 1000)]), tz=ZoneInfo("America/Chicago"))
    assert chicago.index[0] == pd.Timestamp("2026-07-01 14:00")


def test_ninety_minute_reading_splits_by_overlap_not_evenly():
    # 15:00-16:30 EDT, 0.9 kWh: 60 of the 90 minutes fall in the
    # 15:00 hour and 30 in the 16:00 hour, so 0.6 / 0.3 kWh, not the
    # even 0.45 / 0.45 the rounded-hour allocation produced.
    s = read_greenbutton_xml(_feed([(_epoch(2026, 7, 1, 19), 5400, 900)]))
    assert list(s.index) == [pd.Timestamp("2026-07-01 15:00"),
                             pd.Timestamp("2026-07-01 16:00")]
    assert abs(s.iloc[0] - 0.6) < 1e-12
    assert abs(s.iloc[1] - 0.3) < 1e-12


def test_subhourly_reading_crossing_into_peak_splits_at_boundary():
    # 14:45-15:15 EDT, 0.6 kWh: half lands before the peak window
    # and half inside it. The whole reading used to be stamped into
    # the 14:00 off-peak hour.
    s = read_greenbutton_xml(
        _feed([(_epoch(2026, 7, 1, 18, 45), 1800, 600)]))
    assert list(s.index) == [pd.Timestamp("2026-07-01 14:00"),
                             pd.Timestamp("2026-07-01 15:00")]
    assert abs(s.iloc[0] - 0.3) < 1e-12
    assert abs(s.iloc[1] - 0.3) < 1e-12


def test_quarter_hour_readings_still_sum_into_their_hour():
    base = _epoch(2026, 7, 1, 19)
    s = read_greenbutton_xml(_feed(
        [(base + 900 * i, 900, 250) for i in range(4)]))
    assert list(s.index) == [pd.Timestamp("2026-07-01 15:00")]
    assert abs(s.iloc[0] - 1.0) < 1e-12


def test_fall_back_duplicate_hour_conserves_energy():
    # 2026-11-01 05:00 UTC is 01:00 EDT and 06:00 UTC is 01:00 EST.
    # The naive local index has one 01:00 stamp; both hours of energy
    # land on it instead of one overwriting or shifting the other.
    s = read_greenbutton_xml(_feed([
        (_epoch(2026, 11, 1, 5), 3600, 1000),
        (_epoch(2026, 11, 1, 6), 3600, 2000),
        (_epoch(2026, 11, 1, 7), 3600, 500),
    ]))
    assert list(s.index) == [pd.Timestamp("2026-11-01 01:00"),
                             pd.Timestamp("2026-11-01 02:00")]
    assert abs(s.loc["2026-11-01 01:00"] - 3.0) < 1e-12
    assert abs(s.sum() - 3.5) < 1e-12
