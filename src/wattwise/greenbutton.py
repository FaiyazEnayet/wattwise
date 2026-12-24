"""Green Button XML import.

Parses the ESPI (Energy Services Provider Interface) XML that PSEG's
customer portal exports as "Green Button data": a feed of IntervalBlocks,
each holding timestamped IntervalReadings. Returns an hourly kWh series.

Value semantics follow the spec: energy_kwh = value * 10**powerOfTenMultiplier
/ 1000, where the raw value is in watt-hours. Epoch starts are absolute
time and are converted in the household timezone (America/New_York by
default), never the host machine's timezone, so the same export stamps
the same local hours on a laptop and on a UTC server. Durations other
than one hour are allocated to clock hours in proportion to their
overlap with each hour, so a reading that straddles the 3 PM peak
boundary splits at the boundary instead of landing whole on one side.
"""

import datetime as dt
import math
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import pandas as pd

from wattwise.contracts import (
    DataQualityEvent,
    DataQualityKind,
    DayState,
    InvalidExportError,
    _dst_transition_dates,
    _expected_slots,
)

_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "espi": "http://naesb.org/espi",
}

_NY = ZoneInfo("America/New_York")


def _text(el, path):
    node = el.find(path, _NS)
    return node.text.strip() if node is not None and node.text else None


def _hour_segments(epoch: float, duration: float, zone: ZoneInfo):
    """Split [epoch, epoch + duration) at local clock-hour boundaries.

    Yields (naive local hour stamp, seconds of overlap). Arithmetic
    stays in epoch seconds and each segment start is converted on its
    own, so the fall-back duplicate hour yields two segments with the
    same naive stamp (the caller sums them, conserving energy) and
    the spring-forward missing hour yields none.
    """
    end = epoch + duration
    cursor = epoch
    while cursor < end:
        local = dt.datetime.fromtimestamp(cursor, tz=zone)
        into_hour = local.minute * 60 + local.second \
            + local.microsecond / 1e6
        boundary = cursor - into_hour + 3600.0
        segment_end = min(end, boundary)
        stamp = local.replace(minute=0, second=0,
                              microsecond=0, tzinfo=None)
        yield stamp, segment_end - cursor
        cursor = segment_end


def read_greenbutton_xml(path_or_xml: str,
                         tz="America/New_York") -> pd.Series:
    """Read a Green Button XML file into an hourly kWh pandas Series.

    Accepts a file path or a raw XML string. The series index is
    timezone-naive local timestamps in `tz` (an IANA name or a
    ZoneInfo; America/New_York by default, matching the strict
    `ingest_greenbutton_xml` path); values are kWh per hour. The
    host machine's timezone never enters the conversion: epoch
    seconds are absolute, and pricing a 3 PM peak hour correctly
    cannot depend on where the code happens to run. Readings whose
    duration is not one hour are allocated across the clock hours
    they overlap, in proportion to the overlap.
    """
    zone = tz if isinstance(tz, ZoneInfo) else ZoneInfo(tz)
    if "<feed" in path_or_xml[:5000] or path_or_xml.lstrip().startswith("<"):
        xml_text = path_or_xml
    else:
        with open(path_or_xml, "r", encoding="utf-8") as f:
            xml_text = f.read()

    root = ET.fromstring(xml_text)
    records = []
    for block in root.findall(".//espi:IntervalBlock", _NS):
        mult_txt = _text(block, ".//espi:powerOfTenMultiplier")
        try:
            multiplier = int(mult_txt) if mult_txt is not None else 0
        except ValueError:
            multiplier = 0
        for reading in block.findall("espi:IntervalReading", _NS):
            start = _text(reading, "espi:timePeriod/espi:start")
            duration = _text(reading, "espi:timePeriod/espi:duration")
            value = _text(reading, "espi:value")
            if start is None or value is None:
                continue
            try:
                epoch = int(start)
                # The epoch must name a real instant in the household
                # timezone; out-of-range starts are skipped here and
                # refused outright by the strict ingest path.
                dt.datetime.fromtimestamp(epoch, tz=zone)
                wh = float(value) * (10 ** multiplier)
                dur_s = float(duration) if duration else 3600.0
            except (ValueError, OverflowError, OSError):
                continue
            if dur_s <= 0:
                continue
            # Allocate across clock hours by overlap, so energy is
            # conserved and a reading straddling an hour boundary
            # (the 3 PM peak start included) splits at the boundary.
            kwh_total = wh / 1000.0
            for stamp, overlap_s in _hour_segments(epoch, dur_s, zone):
                records.append((stamp, kwh_total * overlap_s / dur_s))

    if not records:
        raise ValueError("No interval readings found in Green Button XML.")
    df = pd.DataFrame(records, columns=["timestamp", "kwh"])
    series = df.groupby("timestamp")["kwh"].sum().sort_index()
    series.index = pd.to_datetime(series.index)
    # Collapse to clean hourly grid.
    full = pd.date_range(series.index.min().floor("h"),
                         series.index.max().ceil("h"), freq="h")
    return series.reindex(full, fill_value=0.0)


def ingest_greenbutton_xml(path_or_xml: str):
    """Safely ingest a Green Button feed (P6).

    Returns ``(series, report)``. The series index is timezone-aware
    America/New_York: epoch seconds are absolute time, so converting
    them with ``zoneinfo`` records the fold instead of inventing an
    offset, and DST transition hours are flagged, not silently mapped.
    Missing hours stay ``NaN`` (never zero-filled); gaps are reported
    as events. Duplicate readings, non-monotonic document order,
    durations that are not whole hours, and overlapping readings raise
    :class:`InvalidExportError` instead of being summed or split
    silently. The same refusal covers malformed readings: a missing or
    unparseable start, duration or value, a non-finite or negative
    value, a start that falls off the hourly grid, and a
    ``powerOfTenMultiplier`` that is not an integer are each reported
    as typed events and reject the feed, so no reading is dropped,
    defaulted, rescaled by a guessed multiplier or shifted into an
    earlier hour while the rest of the feed imports cleanly.
    Re-running the parser over the same feed gives identical series
    and events.
    """
    if "<feed" in path_or_xml[:5000] or path_or_xml.lstrip().startswith("<"):
        xml_text = path_or_xml
    else:
        with open(path_or_xml, "r", encoding="utf-8") as f:
            xml_text = f.read()

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise InvalidExportError(
            "Invalid Green Button export semantics; see events",
            [DataQualityEvent(
                DataQualityKind.INVALID_EXPORT, None,
                f"Green Button feed is not well-formed XML: {exc}",
                "error")]) from exc
    readings = []  # (epoch start, duration seconds, Wh) in document order
    parse_events: list[DataQualityEvent] = []
    for block in root.findall(".//espi:IntervalBlock", _NS):
        mult_txt = _text(block, ".//espi:powerOfTenMultiplier")
        multiplier = 0
        scale = 1.0
        multiplier_ok = True
        if mult_txt is not None:
            try:
                multiplier = int(mult_txt)
                # The scale factor itself must be representable: an
                # exponent like 999999 would otherwise rescale the
                # whole block by an unrepresentable power of ten, and
                # a large negative exponent underflows to a scale of
                # exactly zero, silently erasing every reading.
                scale = 10.0 ** multiplier
                if scale == 0.0:
                    raise OverflowError("multiplier underflows to zero")
            except (ValueError, OverflowError):
                multiplier_ok = False
                parse_events.append(DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT, None,
                    f"powerOfTenMultiplier {mult_txt!r} is not a "
                    "representable integer power of ten; readings are "
                    "never rescaled by a guessed multiplier", "error"))
        for reading in block.findall("espi:IntervalReading", _NS):
            start = _text(reading, "espi:timePeriod/espi:start")
            duration = _text(reading, "espi:timePeriod/espi:duration")
            value = _text(reading, "espi:value")
            missing = [name for name, text in (
                ("start", start), ("duration", duration),
                ("value", value)) if not text]
            if missing:
                parse_events.append(DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT, None,
                    "Green Button reading is missing "
                    + ", ".join(missing)
                    + "; incomplete readings are never dropped or "
                    "defaulted silently", "error"))
                continue
            try:
                epoch = int(start)
                dur = int(duration)
                wh = float(value) * scale if multiplier_ok else 0.0
                # The epoch must name a real instant; an out-of-range
                # start rejects the feed instead of crashing later.
                dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
            except (ValueError, OverflowError, OSError):
                parse_events.append(DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT, None,
                    f"Green Button reading start={start!r} "
                    f"duration={duration!r} value={value!r} does not "
                    "parse as an epoch start, a whole-second duration "
                    "and a numeric value; malformed readings are "
                    "never dropped silently", "error"))
                continue
            readings.append((epoch, dur, wh))

    if parse_events:
        raise InvalidExportError(
            "Invalid Green Button export semantics; see events",
            parse_events)
    if not readings:
        raise ValueError("No interval readings found in Green Button XML.")
    events: list[DataQualityEvent] = []
    seen: dict[int, int] = {}
    for epoch, _, _ in readings:
        seen[epoch] = seen.get(epoch, 0) + 1
        if seen[epoch] == 2:
            events.append(DataQualityEvent(
                DataQualityKind.DUPLICATE,
                str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                "Green Button reading starts twice at the same epoch; "
                "never summed blindly", "error"))
    for (earlier, _, _), (later, _, _) in zip(readings, readings[1:]):
        if later < earlier:
            events.append(DataQualityEvent(
                DataQualityKind.NON_MONOTONIC,
                str(dt.datetime.fromtimestamp(later, tz=dt.timezone.utc)),
                "Green Button readings are not in epoch order; rows are "
                "not re-sorted silently", "error"))
            break
    for epoch, dur, wh in readings:
        if dur <= 0 or dur % 3600 != 0:
            events.append(DataQualityEvent(
                DataQualityKind.TIME_UNIT_MISMATCH,
                str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                f"duration {dur} seconds is not a whole number of hours "
                "on the hourly grid", "error"))
            break
        if epoch % 3600 != 0:
            events.append(DataQualityEvent(
                DataQualityKind.TIME_UNIT_MISMATCH,
                str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                "reading start is not on the hourly grid; its energy "
                "is never shifted into an earlier hour", "error"))
            break
        if not math.isfinite(wh) or wh < 0:
            events.append(DataQualityEvent(
                DataQualityKind.INVALID_EXPORT,
                str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                "non-finite or negative reading", "error"))
            break
    if events:
        raise InvalidExportError(
            "Invalid Green Button export semantics; see events", events)

    # Expand whole-hour readings onto the hourly grid; two readings
    # covering the same hour overlap and are rejected, not summed.
    hourly: dict[pd.Timestamp, float] = {}
    for epoch, dur, wh in readings:
        start = dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)
        start = start.astimezone(_NY)
        hours = dur // 3600
        per_hour = (wh / 1000.0) / hours
        for i in range(hours):
            hour = (start + dt.timedelta(hours=i)).replace(
                minute=0, second=0, microsecond=0)
            if hour in hourly:
                raise InvalidExportError(
                    "Overlapping Green Button readings cover the same "
                    "hour; never summed blindly",
                    [DataQualityEvent(
                        DataQualityKind.DUPLICATE, str(hour),
                        "two readings cover the same hour", "error")])
            hourly[hour] = per_hour

    index = pd.DatetimeIndex(sorted(hourly))
    series = pd.Series([hourly[t] for t in index], index=index)
    full = pd.date_range(index.min(), index.max(), freq="h")
    missing = [t for t in full if t not in set(index)]
    series = series.reindex(full)  # missing hours stay NaN: never filled
    report_events: list[DataQualityEvent] = [
        DataQualityEvent(
            DataQualityKind.RAW_TIMESTAMP, str(index.min()),
            "epoch seconds converted to timezone-aware America/New_York; "
            f"fold recorded from absolute time, {len(hourly)} readings "
            f"{index.min()}..{index.max()}", "info")]
    # Gaps, one event per contiguous missing block.
    block_start = None
    previous = None
    blocks: list[tuple] = []
    for ts in missing:
        if block_start is None:
            block_start = previous = ts
        elif ts - previous == pd.Timedelta(hours=1):
            previous = ts
        else:
            blocks.append((block_start, previous))
            block_start = previous = ts
    if block_start is not None:
        blocks.append((block_start, previous))
    for start, end in blocks:
        hours = int((end - start).total_seconds() // 3600) + 1
        report_events.append(DataQualityEvent(
            DataQualityKind.GAP, str(start),
            f"missing {hours} hours {start}-{end}", "warning"))
    # Per-day states.
    day_states: dict[str, str] = {}
    days = sorted({ts.date() for ts in full})
    transitions = {y: _dst_transition_dates(y)
                   for y in {d.year for d in days}}
    for day in days:
        key = day.isoformat()
        present = [t for t in index if t.date() == day]
        expected = _expected_slots(day, 60)
        spring, fall = transitions[day.year]
        is_dst_day = day in (spring, fall)
        if is_dst_day:
            report_events.append(DataQualityEvent(
                DataQualityKind.DST_TRANSITION, key,
                f"DST transition day: {len(present)} of {expected} hours",
                "info"))
        missing_today = [t for t in missing if t.date() == day]
        if missing_today:
            state = DayState.COVERAGE_GAP
        elif is_dst_day and len(present) == expected:
            state = DayState.DST_TRANSITION
        elif is_dst_day:
            state = DayState.DST_UNRESOLVED
        else:
            state = DayState.COMPLETE
        day_states[key] = state.value
    report = {
        "events": [e.as_dict() for e in report_events],
        "day_states": day_states,
        "missing_hours": [str(t) for t in missing],
        "rows": len(series),
        "timezone": "America/New_York (tz-aware; epoch seconds are "
                    "absolute, no offset invented)",
    }
    return series, report
