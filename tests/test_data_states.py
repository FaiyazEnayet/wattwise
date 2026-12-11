"""Stage 3 P6: data-quality state machine and safe ingestion.

The interval export is the one input every downstream number depends on,
so bad input must be caught at the door, not repaired in silence. These
tests pin the contract: interleaved duplicates, non-monotonic exports,
92/100-slot DST days, missing blocks, mismatched time units and parser
re-runs, each with a known answer. Raw data is never modified, and no
UTC offset is ever invented: wall times stay naive America/New_York
labels, and ambiguous or nonexistent labels are reported as events.

Known-answer pins:
- The shipped export audits to 39,800 rows and 4,264.91 kWh.
- 2026-03-08 (spring forward) carries 92 rows: the 02:45 label is
  nonexistent and the real 01:45 slot is missing, so the day is
  dst_unresolved, not a clean DST transition.
- 2025-11-02 and 2026-11-01 (fall back) carry 96 distinct wall labels
  against 100 expected slots: the repeated 01:00-01:45 hour has no fold
  recorded, so both days are dst_unresolved with ambiguous-label events.
- The only genuinely missing wall slot in the shipped export is
  2026-03-08 01:45:00.
"""

from pathlib import Path

import pandas as pd
import pytest

from wattwise.contracts import (
    DayState,
    DataQualityKind,
    IntervalAudit,
    InvalidExportError,
    audit_intervals,
    ingest_intervals,
)
from wattwise.decision_analysis import (
    interval_quality,
    read_intervals,
    reconcile_bills,
)
from wattwise.greenbutton import ingest_greenbutton_xml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _csv_rows(stamps, kwh=0.25, kw=1.0):
    """PSEG-format CSV text for the given naive wall timestamps."""
    lines = ["Start,kWh,kW"]
    for ts in stamps:
        stamp = pd.Timestamp(ts).strftime("%m/%d/%Y %-I:%M:%S %p")
        lines.append(f'"{stamp}","{kwh}","{kw}"')
    return "\n".join(lines) + "\n"


def _write_csv(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def _quarter_hours(day, start_hour=0, end_hour=24):
    """Naive 15-minute wall labels for one day, [start_hour, end_hour)."""
    base = pd.Timestamp(day)
    return pd.date_range(base + pd.Timedelta(hours=start_hour),
                         base + pd.Timedelta(hours=end_hour),
                         freq="15min", inclusive="left")


def _frame(stamps, kwh=0.25, kw=1.0):
    index = pd.DatetimeIndex([pd.Timestamp(s) for s in stamps])
    return pd.DataFrame({"kwh": kwh, "kw": kw}, index=index)


def _gb_xml(readings):
    """Green Button feed from (epoch_start, duration_seconds, value_wh)."""
    entries = []
    for start, duration, value in readings:
        entries.append(
            "        <espi:IntervalReading>\n"
            f"          <espi:timePeriod><espi:start>{start}</espi:start>"
            f"<espi:duration>{duration}</espi:duration></espi:timePeriod>\n"
            f"          <espi:value>{value}</espi:value>\n"
            "        </espi:IntervalReading>\n")
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:espi="http://naesb.org/espi">\n'
        "  <entry><content><espi:IntervalBlock>\n"
        + "".join(entries)
        + "        <espi:readingType><espi:powerOfTenMultiplier>0</espi:powerOfTenMultiplier></espi:readingType>\n"
        "      </espi:IntervalBlock></content></entry>\n"
        "</feed>\n")


def _kinds(events):
    return [e.kind for e in events]


def _event_dicts(events):
    return [e.as_dict() if hasattr(e, "as_dict") else dict(e) for e in events]


# ---------------------------------------------------------------------------
# Duplicates and ordering
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_interleaved_duplicates_rejected(tmp_path):
    stamps = list(_quarter_hours("2026-01-05"))[:8]
    stamps.insert(5, stamps[1])  # duplicate of 00:15, interleaved
    path = _write_csv(tmp_path, "dup.csv", _csv_rows(stamps))
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_intervals(path)
    kinds = _kinds(excinfo.value.events)
    assert DataQualityKind.DUPLICATE in kinds
    assert any("2026-01-05 00:15:00" in (e.timestamp or "")
               for e in excinfo.value.events
               if e.kind == DataQualityKind.DUPLICATE)
    with pytest.raises(ValueError, match="Duplicate"):
        read_intervals(path)


def test_stage3_wattwise_6_non_monotonic_export_rejected(tmp_path):
    stamps = list(_quarter_hours("2026-01-05"))[:8]
    shuffled = [stamps[2], stamps[0], stamps[1]] + stamps[3:]
    before = _csv_rows(shuffled)
    path = _write_csv(tmp_path, "shuffled.csv", before)
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_intervals(path)
    assert DataQualityKind.NON_MONOTONIC in _kinds(excinfo.value.events)
    with pytest.raises(ValueError, match="Non-monotonic"):
        read_intervals(path)
    assert path.read_text() == before  # the rejected file is untouched


# ---------------------------------------------------------------------------
# DST days: 92 and 100 slots
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_spring_forward_92_slot_day():
    # 2026-03-08: 02:00-02:59 never occurs. The 92 valid labels are a
    # clean DST transition, not a gap.
    labels = [t for t in _quarter_hours("2026-03-08") if t.hour != 2]
    assert len(labels) == 92
    audit = audit_intervals(_frame(labels))
    assert audit.day_states["2026-03-08"] == DayState.DST_TRANSITION
    assert audit.expected_slots["2026-03-08"] == 92
    assert DataQualityKind.GAP not in _kinds(audit.events)
    assert DataQualityKind.DST_TRANSITION in _kinds(audit.events)


def test_stage3_wattwise_6_fall_back_100_slot_day_tz_aware():
    # 2025-11-02 with the fold recorded: 100 distinct absolute slots.
    day = pd.Timestamp("2025-11-02", tz="America/New_York")
    absolute = pd.date_range(day, periods=100, freq="15min")
    frame = pd.DataFrame({"kwh": 0.25, "kw": 1.0}, index=absolute)
    audit = audit_intervals(frame)
    assert audit.day_states["2025-11-02"] == DayState.DST_TRANSITION
    assert audit.expected_slots["2025-11-02"] == 100
    assert DataQualityKind.GAP not in _kinds(audit.events)


def test_stage3_wattwise_6_fall_back_naive_day_unresolved():
    # The CSV schema cannot record the fold: 96 distinct wall labels
    # against 100 expected slots, and the 01:xx labels are ambiguous.
    audit = audit_intervals(_frame(_quarter_hours("2025-11-02")))
    assert audit.day_states["2025-11-02"] == DayState.DST_UNRESOLVED
    assert audit.expected_slots["2025-11-02"] == 100
    ambiguous = [e for e in audit.events
                 if e.kind == DataQualityKind.WALL_CLOCK_AMBIGUOUS]
    assert {e.timestamp for e in ambiguous} == {
        "2025-11-02 01:00:00", "2025-11-02 01:15:00",
        "2025-11-02 01:30:00", "2025-11-02 01:45:00"}


def test_stage3_wattwise_6_92_slots_on_ordinary_day_is_gap():
    # The short day is followed by a complete day, so it is a gap in
    # the middle of the export, not a partial export day.
    stamps = (list(_quarter_hours("2026-03-10"))[:92]
              + list(_quarter_hours("2026-03-11")))
    audit = audit_intervals(_frame(stamps))
    assert audit.day_states["2026-03-10"] == DayState.COVERAGE_GAP
    assert audit.day_states["2026-03-11"] == DayState.COMPLETE
    assert DataQualityKind.DST_TRANSITION not in _kinds(audit.events)
    gaps = [e for e in audit.events if e.kind == DataQualityKind.GAP]
    assert len(gaps) == 1 and "23:00" in gaps[0].detail


# ---------------------------------------------------------------------------
# Gaps, zeros, partial days
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_missing_block_flagged_not_filled():
    day1 = [t for t in _quarter_hours("2026-01-05")
            if not (pd.Timestamp("2026-01-05 10:00") <= t
                    < pd.Timestamp("2026-01-05 12:00"))]
    frame = _frame(day1 + list(_quarter_hours("2026-01-06")))
    before = frame.copy(deep=True)
    audit = audit_intervals(frame)
    assert audit.day_states["2026-01-05"] == DayState.COVERAGE_GAP
    assert audit.day_states["2026-01-06"] == DayState.COMPLETE
    gaps = [e for e in audit.events if e.kind == DataQualityKind.GAP]
    assert len(gaps) == 1
    assert "2026-01-05 10:00:00" in gaps[0].detail
    assert "8 slots" in gaps[0].detail
    assert list(audit.missing_slots) == [
        f"2026-01-05 {h:02d}:{m:02d}:00"
        for h in (10, 11) for m in (0, 15, 30, 45)]
    pd.testing.assert_frame_equal(frame, before)  # audit never mutates


def test_stage3_wattwise_6_zero_readings_flagged():
    frame = _frame(_quarter_hours("2026-01-05"))
    frame.iloc[4, frame.columns.get_loc("kwh")] = 0.0
    frame.iloc[4, frame.columns.get_loc("kw")] = 0.0
    audit = audit_intervals(frame)
    zeros = [e for e in audit.events
             if e.kind == DataQualityKind.ZERO_READING]
    assert len(zeros) == 1 and "1 of 96" in zeros[0].detail
    assert audit.day_states["2026-01-05"] == DayState.COMPLETE
    assert len(frame) == 96  # zero readings are flagged, never dropped


def test_stage3_wattwise_6_all_zero_day_state():
    audit = audit_intervals(_frame(_quarter_hours("2026-01-05"),
                                   kwh=0.0, kw=0.0))
    assert audit.day_states["2026-01-05"] == DayState.ZERO_DAY


def test_stage3_wattwise_6_partial_day_flagged():
    stamps = (list(_quarter_hours("2026-01-05"))
              + list(_quarter_hours("2026-01-06", end_hour=10)))
    audit = audit_intervals(_frame(stamps))
    assert audit.day_states["2026-01-05"] == DayState.COMPLETE
    assert audit.day_states["2026-01-06"] == DayState.PARTIAL_DAY
    partials = [e for e in audit.events
                if e.kind == DataQualityKind.PARTIAL_DAY]
    assert len(partials) == 1
    assert "2026-01-06" in (partials[0].timestamp or "")


# ---------------------------------------------------------------------------
# Mismatched time units
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_mismatched_time_units_rejected(tmp_path):
    # Hourly-spaced rows: 60-minute spacing on a 15-minute grid.
    hourly = pd.date_range("2026-01-05", periods=8, freq="h")
    path = _write_csv(tmp_path, "hourly.csv",
                      _csv_rows(hourly, kwh=1.0, kw=1.0))
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_intervals(path)
    assert DataQualityKind.TIME_UNIT_MISMATCH in _kinds(excinfo.value.events)
    # 15-minute rows whose energy disagrees with power by a factor of 4:
    # kWh 0.50 with kW 0.50 cannot be a 15-minute interval (kw is ~4*kwh).
    path = _write_csv(tmp_path, "units.csv",
                      _csv_rows(list(_quarter_hours("2026-01-05"))[:8],
                                kwh=0.50, kw=0.50))
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_intervals(path)
    assert DataQualityKind.TIME_UNIT_MISMATCH in _kinds(excinfo.value.events)
    # Consistent rows pass: kw is 4*kwh on a 15-minute interval.
    path = _write_csv(tmp_path, "ok.csv",
                      _csv_rows(list(_quarter_hours("2026-01-05"))[:8],
                                kwh=0.25, kw=1.0))
    frame, audit = ingest_intervals(path)
    assert len(frame) == 8
    assert isinstance(audit, IntervalAudit)


# ---------------------------------------------------------------------------
# Parser re-runs and raw-data immutability
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_parser_reruns_identical(tmp_path):
    stamps = (list(_quarter_hours("2026-01-05"))
              + list(_quarter_hours("2026-01-06", end_hour=10)))
    path = _write_csv(tmp_path, "rerun.csv", _csv_rows(stamps))
    before = path.read_bytes()
    frame1, audit1 = ingest_intervals(path)
    frame2, audit2 = ingest_intervals(path)
    pd.testing.assert_frame_equal(frame1, frame2)
    assert _event_dicts(audit1.events) == _event_dicts(audit2.events)
    assert audit1.day_states == audit2.day_states
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# Shipped export: known answers
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_real_export_known_answers():
    frame, audit = ingest_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    assert len(frame) == 39800
    assert frame.kwh.sum() == pytest.approx(4264.91)
    assert audit.day_states["2026-03-08"] == DayState.DST_UNRESOLVED
    assert audit.day_states["2025-11-02"] == DayState.DST_UNRESOLVED
    assert audit.day_states["2026-11-01"] == DayState.DST_UNRESOLVED
    assert audit.day_states["2026-11-07"] == DayState.PARTIAL_DAY
    assert list(audit.missing_slots) == ["2026-03-08 01:45:00"]
    nonexistent = [e for e in audit.events
                   if e.kind == DataQualityKind.WALL_CLOCK_NONEXISTENT]
    assert [e.timestamp for e in nonexistent] == ["2026-03-08 02:45:00"]
    ambiguous = [e for e in audit.events
                 if e.kind == DataQualityKind.WALL_CLOCK_AMBIGUOUS]
    assert len(ambiguous) == 8  # four 01:xx labels on each fall-back day


def test_stage3_wattwise_6_interval_quality_carries_events():
    iv = read_intervals(ROOT / "demo" / "pseg_interval_15min.csv")
    _, quality = interval_quality(iv)
    assert quality["rows"] == 39800
    assert quality["total_kwh"] == pytest.approx(4264.91)
    assert quality["missing_wall_slots"] == [
        "2026-03-08 01:45:00", "2026-03-08 02:00:00",
        "2026-03-08 02:15:00", "2026-03-08 02:30:00"]
    events = quality["events"]
    assert all(set(e) == {"kind", "timestamp", "detail", "severity"}
               for e in events)
    kinds = {e["kind"] for e in events}
    assert {"raw_timestamp", "wall_clock_ambiguous",
            "wall_clock_nonexistent", "gap", "partial_day",
            "dst_transition"} <= kinds
    flagged = {row["date"]: row for row in quality["flagged_days"]}
    assert flagged["2026-03-08"]["state"] == "dst_unresolved"
    assert flagged["2025-11-02"]["state"] == "dst_unresolved"
    assert flagged["2026-11-07"]["state"] == "partial_day"


# ---------------------------------------------------------------------------
# Billing coverage
# ---------------------------------------------------------------------------

def _bill_row(start, end, kwh=100.0):
    return {"period_start": start, "period_end": end, "kwh": kwh,
            "peak_kwh": 10.0, "offpeak_kwh": 90.0,
            "del_peak_rate": 0.20, "del_offpeak_rate": 0.10,
            "sup_peak_rate": 0.25, "sup_offpeak_rate": 0.10,
            "basic_usd": 15.0, "mfc_usd": 0.5, "der_usd": 1.5,
            "other_taxes_usd": 6.0, "bill_usd": 100.0}


def test_stage3_wattwise_6_billing_coverage_states():
    stamps = list(_quarter_hours("2026-01-01")) + list(
        _quarter_hours("2026-01-02"))
    iv = _frame(stamps)
    details = pd.DataFrame([
        _bill_row("2026-01-01", "2026-01-02"),   # fully covered
        _bill_row("2026-01-02", "2026-01-04"),   # half covered
        _bill_row("2026-02-01", "2026-02-02"),   # no intervals at all
    ])
    rows = reconcile_bills(iv, details)
    assert rows[0]["coverage"] == "full"
    assert rows[0]["coverage_ratio"] == pytest.approx(1.0)
    assert rows[1]["coverage"] == "partial"
    assert rows[1]["coverage_ratio"] == pytest.approx(0.5)
    assert any(e["kind"] == "billing_coverage"
               for e in rows[1]["coverage_events"])
    assert rows[2]["coverage"] == "absent"
    assert rows[2]["coverage_ratio"] == pytest.approx(0.0)
    assert rows[2]["complete"] is False
    assert rows[0]["complete"] is True


# ---------------------------------------------------------------------------
# Green Button safe ingestion
# ---------------------------------------------------------------------------

def test_stage3_wattwise_6_greenbutton_duplicates_rejected():
    xml = _gb_xml([(1767225600, 3600, 1250), (1767225600, 3600, 1250)])
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(xml)
    assert DataQualityKind.DUPLICATE in _kinds(excinfo.value.events)


def test_stage3_wattwise_6_greenbutton_non_monotonic_rejected():
    xml = _gb_xml([(1767229200, 3600, 800), (1767225600, 3600, 1250)])
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(xml)
    assert DataQualityKind.NON_MONOTONIC in _kinds(excinfo.value.events)


def test_stage3_wattwise_6_greenbutton_mismatched_duration_rejected():
    xml = _gb_xml([(1767225600, 5400, 1250)])  # 1.5 hours: no whole-hour grid
    with pytest.raises(InvalidExportError) as excinfo:
        ingest_greenbutton_xml(xml)
    assert DataQualityKind.TIME_UNIT_MISMATCH in _kinds(excinfo.value.events)
    xml = _gb_xml([(1767225600, 900, 1250)])  # 15 minutes on an hourly grid
    with pytest.raises(InvalidExportError):
        ingest_greenbutton_xml(xml)


def test_stage3_wattwise_6_greenbutton_gap_is_nan_not_zero():
    xml = _gb_xml([(1767225600, 3600, 1250),
                   (1767229200, 3600, 800),
                   (1767236400, 3600, 1000)])  # 02:00 UTC hour missing
    series, report = ingest_greenbutton_xml(xml)
    assert series.isna().sum() == 1
    assert series.dropna().sum() == pytest.approx(1.25 + 0.80 + 1.0)
    gaps = [e for e in report["events"] if e["kind"] == "gap"]
    assert len(gaps) == 1
    assert report["missing_hours"] == ["2025-12-31 21:00:00-05:00"]


def test_stage3_wattwise_6_greenbutton_valid_feed_and_rerun():
    # 1767225600 = 2026-01-01 00:00 UTC; values are Wh, multiplier 0.
    xml = _gb_xml([(1767225600, 3600, 1250),
                   (1767229200, 3600, 800),
                   (1767232800, 7200, 2000)])
    series1, report1 = ingest_greenbutton_xml(xml)
    assert series1.iloc[0] == pytest.approx(1.25)
    assert series1.iloc[1] == pytest.approx(0.80)
    assert series1.iloc[2] == pytest.approx(1.0)  # 2-hour reading split
    assert series1.iloc[3] == pytest.approx(1.0)
    assert str(series1.index.tz) == "America/New_York"
    assert series1.index[0] == pd.Timestamp("2025-12-31 19:00",
                                            tz="America/New_York")
    series2, report2 = ingest_greenbutton_xml(xml)
    pd.testing.assert_series_equal(series1, series2)
    assert report1["events"] == report2["events"]
    assert report1["day_states"] == report2["day_states"]
