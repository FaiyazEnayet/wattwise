"""Unit and CLI tests for Green Button ESPI XML bill-audit engine."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from wattwise.cli import main as cli_main
from wattwise.contracts import DataQualityKind, DayState, InvalidExportError
from wattwise.espi_audit import (
    AUDIT_SCHEMA,
    audit_espi_bill,
    format_audit_text,
    parse_espi_intervals,
)
from wattwise.household import rate194_tariff

FIXTURE = Path(__file__).parent / "fixtures" / "synthetic" / "espi_sample_tou.xml"
NY = ZoneInfo("America/New_York")


def _epoch_utc(year, month, day, hour, minute=0) -> int:
    return int(
        dt.datetime(year, month, day, hour, minute, tzinfo=dt.timezone.utc).timestamp()
    )


def _feed(readings, multiplier="0") -> str:
    items = []
    for start, duration, value in readings:
        tp = ""
        if start is not None:
            tp += f"<espi:start>{start}</espi:start>"
        if duration is not None:
            tp += f"<espi:duration>{duration}</espi:duration>"
        val = f"<espi:value>{value}</espi:value>" if value is not None else ""
        items.append(
            f"<espi:IntervalReading><espi:timePeriod>{tp}</espi:timePeriod>{val}</espi:IntervalReading>"
        )
    mult_xml = (
        f"<espi:readingType><espi:powerOfTenMultiplier>{multiplier}"
        "</espi:powerOfTenMultiplier></espi:readingType>"
        if multiplier is not None
        else ""
    )
    return (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:espi="http://naesb.org/espi">'
        f"<entry><content><espi:IntervalBlock>{mult_xml}{''.join(items)}"
        "</espi:IntervalBlock></content></entry></feed>"
    )


def test_fixture_audit_and_determinism():
    tariff = rate194_tariff()
    first = audit_espi_bill(str(FIXTURE), tariff)
    second = audit_espi_bill(str(FIXTURE), tariff)

    assert first.to_dict() == second.to_dict()
    assert first.schema == AUDIT_SCHEMA
    assert first.status == "modeled_only"
    assert first.period["readings_count"] == 48
    assert first.period["billed_days"] == 2
    assert first.quality["gap_count"] == 0
    assert first.quality["dst_days"] == []
    # Two summer weekdays: 4 peak hrs * 1.8 kWh + 11 daytime * 0.9 + 9 overnight * 0.45 per day.
    expected_day_kwh = 4 * 1.8 + 11 * 0.9 + 9 * 0.45
    assert first.energy["total_kwh"] == pytest.approx(2 * expected_day_kwh, abs=1e-6)
    assert first.energy["peak_kwh"] == pytest.approx(2 * 4 * 1.8, abs=1e-6)
    assert first.charges["energy_usd"] == pytest.approx(
        first.charges["peak_energy_usd"] + first.charges["offpeak_energy_usd"],
        abs=1e-6,
    )
    assert first.charges["modeled_bill_usd"] == pytest.approx(
        first.charges["energy_usd"] + first.charges["fixed_charge_usd"],
        abs=1e-6,
    )


def test_subhourly_reading_splits_across_peak_boundary():
    tariff = rate194_tariff()
    # 2026-07-01 18:45 UTC = 14:45 EDT -> 15:15 EDT (0.6 kWh split 50/50).
    xml = _feed([(_epoch_utc(2026, 7, 1, 18, 45), 1800, 600)])
    result = audit_espi_bill(xml, tariff, tz="America/New_York", billed_days=1)

    assert result.energy["total_kwh"] == pytest.approx(0.6, abs=1e-6)
    assert result.energy["peak_kwh"] == pytest.approx(0.3, abs=1e-6)
    assert result.energy["offpeak_kwh"] == pytest.approx(0.3, abs=1e-6)
    assert result.charges["peak_energy_usd"] > result.charges["offpeak_energy_usd"]


def test_dst_fall_back_conserves_both_duplicate_hours():
    tariff = rate194_tariff()
    # 2026-11-01 is US fall-back day (25 hours in America/New_York).
    start = _epoch_utc(2026, 11, 1, 4)  # 00:00 EDT
    readings = [(start + h * 3600, 3600, 1000) for h in range(25)]
    xml = _feed(readings)

    result = audit_espi_bill(xml, tariff, tz="America/New_York")
    assert result.period["readings_count"] == 25
    assert result.energy["total_kwh"] == pytest.approx(25.0, abs=1e-6)
    assert result.quality["gap_count"] == 0
    assert result.quality["dst_days"] == ["2026-11-01"]
    assert result.days[0]["hours_observed"] == 25
    assert result.days[0]["expected_hours"] == 25
    assert result.days[0]["day_state"] == DayState.DST_TRANSITION.value


def test_dst_spring_forward_twenty_three_hour_day_no_false_gap():
    tariff = rate194_tariff()
    # 2026-03-08 is US spring-forward day (23 hours in America/New_York).
    start = _epoch_utc(2026, 3, 8, 5)  # 00:00 EST
    readings = [(start + h * 3600, 3600, 1000) for h in range(23)]
    xml = _feed(readings)

    result = audit_espi_bill(xml, tariff, tz="America/New_York")
    assert result.period["readings_count"] == 23
    assert result.energy["total_kwh"] == pytest.approx(23.0, abs=1e-6)
    assert result.quality["gap_count"] == 0
    assert result.quality["dst_days"] == ["2026-03-08"]
    assert result.days[0]["hours_observed"] == 23
    assert result.days[0]["expected_hours"] == 23
    assert result.days[0]["day_state"] == DayState.DST_TRANSITION.value


def test_declared_timezone_changes_local_period_boundary():
    tariff = rate194_tariff()
    # 2026-07-01 19:00 UTC is 15:00 EDT (peak in NY) but 14:00 CDT (off-peak in Chicago).
    xml = _feed([(_epoch_utc(2026, 7, 1, 19), 3600, 1000)])
    ny_res = audit_espi_bill(xml, tariff, tz="America/New_York", billed_days=1)
    chi_res = audit_espi_bill(xml, tariff, tz="America/Chicago", billed_days=1)

    assert ny_res.energy["peak_kwh"] == pytest.approx(1.0, abs=1e-6)
    assert chi_res.energy["peak_kwh"] == pytest.approx(0.0, abs=1e-6)
    assert ny_res.charges["energy_usd"] > chi_res.charges["energy_usd"]


def test_missing_gap_block_reported_without_zero_filling():
    tariff = rate194_tariff()
    h0 = _epoch_utc(2026, 7, 1, 10)
    readings = [
        (h0, 3600, 1000),
        # Skip h0+3600 and h0+7200 (2-hour gap).
        (h0 + 3 * 3600, 3600, 1500),
    ]
    result = audit_espi_bill(_feed(readings), tariff, billed_days=1)

    assert result.energy["total_kwh"] == pytest.approx(2.5, abs=1e-6)
    assert result.quality["gap_count"] == 1
    assert result.days[0]["day_state"] == DayState.COVERAGE_GAP.value
    gap_events = [
        ev for ev in result.quality["events"] if ev["kind"] == DataQualityKind.GAP.value
    ]
    assert len(gap_events) == 1
    assert "2.00 hours" in gap_events[0]["detail"]


def test_exact_bill_diff_match_and_mismatch():
    tariff = rate194_tariff()
    base = audit_espi_bill(str(FIXTURE), tariff)
    modeled = base.charges["modeled_bill_usd"]

    exact = audit_espi_bill(str(FIXTURE), tariff, billed_usd=modeled, tolerance_usd=0.01)
    assert exact.status == "ok"
    assert exact.reconciliation["within_tolerance"] is True
    assert exact.reconciliation["bill_diff_usd"] == pytest.approx(0.0, abs=1e-6)

    actual = modeled + 0.25
    diff = audit_espi_bill(str(FIXTURE), tariff, billed_usd=actual, tolerance_usd=0.01)
    assert diff.status == "mismatch"
    assert diff.reconciliation["within_tolerance"] is False
    assert diff.reconciliation["bill_diff_usd"] == pytest.approx(0.25, abs=1e-5)
    assert diff.reconciliation["abs_error_usd"] == pytest.approx(0.25, abs=1e-5)
    assert diff.reconciliation["relative_error_pct"] == pytest.approx(
        100.0 * 0.25 / actual, abs=1e-3
    )


def test_malformed_xml_and_missing_blocks_rejected():
    with pytest.raises(InvalidExportError):
        parse_espi_intervals("<feed><broken")

    empty_feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:espi="http://naesb.org/espi"><entry/></feed>'
    )
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(empty_feed)

    empty_block = (
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:espi="http://naesb.org/espi">'
        "<entry><content><espi:IntervalBlock/></content></entry></feed>"
    )
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(empty_block)


@pytest.mark.parametrize("multiplier", ["bad", "1.5", "999999", "-999999"])
def test_invalid_multiplier_rejected(multiplier):
    xml = _feed([(_epoch_utc(2026, 7, 1, 10), 3600, 1000)], multiplier=multiplier)
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(xml)


@pytest.mark.parametrize(
    "reading",
    [
        (None, 3600, 1000),
        (_epoch_utc(2026, 7, 1, 10), None, 1000),
        (_epoch_utc(2026, 7, 1, 10), 3600, None),
        (_epoch_utc(2026, 7, 1, 10), 3600, "abc"),
        (_epoch_utc(2026, 7, 1, 10), 3600, "-10"),
        (_epoch_utc(2026, 7, 1, 10), 3600, "inf"),
        (_epoch_utc(2026, 7, 1, 10), 0, 1000),
        (_epoch_utc(2026, 7, 1, 10), -3600, 1000),
    ],
)
def test_malformed_readings_rejected(reading):
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(_feed([reading]))


def test_duplicate_overlap_and_non_monotonic_rejected():
    h0 = _epoch_utc(2026, 7, 1, 10)
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(_feed([(h0, 3600, 1000), (h0, 3600, 500)]))
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(_feed([(h0, 5400, 1000), (h0 + 3600, 3600, 500)]))
    with pytest.raises(InvalidExportError):
        parse_espi_intervals(_feed([(h0 + 3600, 3600, 1000), (h0, 3600, 500)]))


def test_cli_audit_bill_json_and_text(tmp_path, capsys):
    out_file = tmp_path / "audit.json"
    code = cli_main(
        [
            "audit-bill",
            "--xml",
            str(FIXTURE),
            "--tariff",
            "pseg-194",
            "--out",
            str(out_file),
        ]
    )
    assert code == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["schema"] == AUDIT_SCHEMA
    assert payload["provenance"]["kind"] == "observed"
    modeled = payload["charges"]["modeled_bill_usd"]

    code_text = cli_main(
        [
            "audit-bill",
            "--xml",
            str(FIXTURE),
            "--tariff",
            "pseg-194",
            "--billed-usd",
            str(modeled),
            "--output-format",
            "text",
        ]
    )
    assert code_text == 0
    captured = capsys.readouterr().out
    assert "Green Button ESPI Bill Audit (ok)" in captured
    assert "Modeled bill:" in captured


def test_format_audit_text_includes_diff_when_present():
    res = audit_espi_bill(str(FIXTURE), rate194_tariff(), billed_usd=10.0)
    rendered = format_audit_text(res)
    assert "Actual bill:" in rendered
    assert "Diff (act-mod):" in rendered
