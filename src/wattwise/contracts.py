"""Data-quality state machine and safe ingestion (P6).

Every downstream number depends on the interval export, so bad input is
caught at the door, not repaired in silence. This module is the single
typed record of what happened to each day of raw data: raw timestamps,
wall-clock ambiguity, duplicates, gaps, zero readings, partial days,
DST transitions and billing coverage are all :class:`DataQualityEvent`
values with a kind, a timestamp, a detail and a severity.

Rules the state machine enforces:

- Raw data is never modified: :func:`audit_intervals` only reads its
  input, and :func:`ingest_intervals` returns a new frame.
- Invalid export semantics are rejected with :class:`InvalidExportError`
  instead of filled silently: duplicate wall timestamps, non-monotonic
  file order, spacing that is not a multiple of the declared 15-minute
  grid, and energy/power values inconsistent with a 15-minute interval.
- Gaps, zero readings, partial days and DST days are flagged as events,
  never silently repaired.
- No UTC offset is ever invented. Wall times stay naive America/New_York
  labels; the CSV carries no offset. A label that never occurs
  (spring-forward 02:00-02:59) or occurs twice (fall-back 01:00-01:45)
  is reported as an event, and a day whose fold cannot be recovered
  from its labels is ``dst_unresolved`` rather than silently mapped.
  A frame that already carries timezone-aware stamps (absolute time,
  e.g. Green Button epoch seconds converted with ``zoneinfo``) keeps
  its fold information and is audited in absolute time.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

__all__ = [
    "DataQualityEvent",
    "DataQualityKind",
    "DayState",
    "IntervalAudit",
    "InvalidExportError",
    "audit_intervals",
    "ingest_intervals",
]

_NY = ZoneInfo("America/New_York")

#: kW tolerance for the 15-minute unit check. kW is average power over
#: the interval, so kW is 4*kWh up to the two-decimal rounding of both
#: columns (at most 0.005 + 4*0.005 = 0.025 kW); 0.05 kW leaves margin.
KW_KWH_TOLERANCE = 0.05


class DataQualityKind(str, Enum):
    """Typed vocabulary for everything that can happen to raw intervals."""

    RAW_TIMESTAMP = "raw_timestamp"
    WALL_CLOCK_AMBIGUOUS = "wall_clock_ambiguous"
    WALL_CLOCK_NONEXISTENT = "wall_clock_nonexistent"
    DUPLICATE = "duplicate"
    NON_MONOTONIC = "non_monotonic"
    GAP = "gap"
    ZERO_READING = "zero_reading"
    PARTIAL_DAY = "partial_day"
    DST_TRANSITION = "dst_transition"
    BILLING_COVERAGE = "billing_coverage"
    TIME_UNIT_MISMATCH = "time_unit_mismatch"
    INVALID_EXPORT = "invalid_export"


class DayState(str, Enum):
    """Per-day outcome of the state machine (one state per day)."""

    COMPLETE = "complete"
    PARTIAL_DAY = "partial_day"
    COVERAGE_GAP = "coverage_gap"
    DST_TRANSITION = "dst_transition"
    DST_UNRESOLVED = "dst_unresolved"
    ZERO_DAY = "zero_day"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class DataQualityEvent:
    """One typed thing that happened to the raw data.

    ``timestamp`` is a naive ``YYYY-MM-DD HH:MM:SS`` wall label (or a
    day ``YYYY-MM-DD`` for day-level events, or ``None`` for whole-file
    events). ``severity`` is ``"error"`` for rejected input, ``"warning"``
    for flagged data and ``"info"`` for recorded conventions.
    """

    kind: DataQualityKind
    timestamp: str | None
    detail: str
    severity: str = "warning"

    def as_dict(self) -> dict:
        return {"kind": self.kind.value, "timestamp": self.timestamp,
                "detail": self.detail, "severity": self.severity}


class InvalidExportError(ValueError):
    """Rejected export semantics; the raw file is left untouched.

    ``events`` carries the typed events that explain the rejection, so
    a caller can report exactly what was wrong instead of a bare string.
    """

    def __init__(self, message: str, events=()):
        super().__init__(message)
        self.events = tuple(events)


@dataclass(frozen=True)
class IntervalAudit:
    """The full data-quality record for one parsed interval frame."""

    events: tuple = ()
    day_states: dict = field(default_factory=dict)
    expected_slots: dict = field(default_factory=dict)
    missing_slots: tuple = ()
    duplicate_timestamps: tuple = ()

    def as_dict(self) -> dict:
        return {
            "events": [e.as_dict() for e in self.events],
            "day_states": dict(self.day_states),
            "expected_slots": dict(self.expected_slots),
            "missing_slots": list(self.missing_slots),
            "duplicate_timestamps": list(self.duplicate_timestamps),
        }


# ---------------------------------------------------------------------------
# DST helpers (shared with decision_analysis.validate_local_times)
# ---------------------------------------------------------------------------

def _is_nonexistent_wall_time(moment: dt.datetime) -> bool:
    """True if a naive wall time never occurs in America/New_York."""
    aware = moment.replace(tzinfo=_NY)
    back = aware.astimezone(dt.timezone.utc).astimezone(_NY)
    return back.replace(tzinfo=None) != moment


def _is_ambiguous_wall_time(moment: dt.datetime) -> bool:
    """True if a naive wall time occurs twice in America/New_York."""
    first = moment.replace(tzinfo=_NY, fold=0)
    second = moment.replace(tzinfo=_NY, fold=1)
    return first.utcoffset() != second.utcoffset()


def _dst_transition_dates(year: int):
    """(spring-forward date, fall-back date) for America/New_York."""
    spring = fall = None
    day = dt.date(year, 3, 1)
    while day.month == 3:
        if day.weekday() == 6 and _is_nonexistent_wall_time(
                dt.datetime(year, 3, day.day, 2, 0)):
            spring = day
            break
        day += dt.timedelta(days=1)
    day = dt.date(year, 11, 1)
    while day.month == 11:
        if day.weekday() == 6 and _is_ambiguous_wall_time(
                dt.datetime(year, 11, day.day, 1, 0)):
            fall = day
            break
        day += dt.timedelta(days=1)
    return spring, fall


def _expected_slots(day: dt.date, minutes: int = 15) -> int:
    """15-minute slots in one local day, from absolute elapsed time."""
    start = dt.datetime(day.year, day.month, day.day, tzinfo=_NY)
    end = start + dt.timedelta(days=1)
    seconds = (end.astimezone(dt.timezone.utc)
               - start.astimezone(dt.timezone.utc)).total_seconds()
    return int(seconds // (minutes * 60))


def _expected_wall_labels(day: dt.date, minutes: int = 15):
    """Distinct naive wall labels that occur on one local day.

    On a spring-forward day the 02:00-02:59 labels never occur and are
    excluded; on a fall-back day the repeated 01:00-01:45 hour
    contributes its labels once (the CSV schema cannot record the fold).
    """
    spring, fall = _dst_transition_dates(day.year)
    labels = []
    moment = dt.datetime(day.year, day.month, day.day)
    while moment.date() == day:
        if day == spring and moment.hour == 2:
            moment += dt.timedelta(minutes=minutes)
            continue
        labels.append(moment)
        moment += dt.timedelta(minutes=minutes)
    return labels


def _group_missing_into_blocks(missing):
    """Contiguous runs of missing wall labels, as (first, last, count)."""
    blocks = []
    for ts in missing:
        if blocks and (ts - blocks[-1][1]) == pd.Timedelta(minutes=15):
            blocks[-1] = (blocks[-1][0], ts, blocks[-1][2] + 1)
        else:
            blocks.append((ts, ts, 1))
    return blocks


# ---------------------------------------------------------------------------
# Audit: read-only classification of a parsed frame
# ---------------------------------------------------------------------------

def audit_intervals(frame, *, interval_minutes: int = 15) -> IntervalAudit:
    """Classify one parsed interval frame without modifying it.

    ``frame`` has a ``DatetimeIndex`` (naive wall labels, or
    timezone-aware absolute stamps) and ``kwh``/``kw`` columns. Returns
    an :class:`IntervalAudit` with one typed event per finding and one
    :class:`DayState` per day. Nothing is filled, dropped or reordered.
    """
    index = pd.DatetimeIndex(frame.index)
    if len(index) == 0:
        raise InvalidExportError(
            "Empty interval frame has no data-quality state",
            [DataQualityEvent(DataQualityKind.INVALID_EXPORT, None,
                              "empty interval frame", "error")])
    aware = index.tz is not None
    events: list[DataQualityEvent] = []
    day_states: dict[str, str] = {}
    expected: dict[str, int] = {}

    if aware:
        local = index.tz_convert(_NY)
        wall = local.tz_localize(None)
        first, last = index.min(), index.max()
        events.append(DataQualityEvent(
            DataQualityKind.RAW_TIMESTAMP, str(first),
            "timezone-aware stamps in America/New_York; fold recorded "
            f"from absolute time, {len(index)} rows "
            f"{first}..{last}", "info"))
    else:
        wall = index
        first, last = index.min(), index.max()
        events.append(DataQualityEvent(
            DataQualityKind.RAW_TIMESTAMP, str(first),
            "naive wall time, America/New_York assumed; CSV carries no "
            f"UTC offset, {len(index)} rows {first}..{last}", "info"))

    # Duplicates: same absolute stamp twice. In wall-label space the
    # repeated fall-back hour is the same phenomenon and is reported
    # here too; ingest rejects it before the audit ever runs.
    dupes = sorted({str(ts) for ts in index[index.duplicated()]})
    for ts in dupes:
        count = int((index == pd.Timestamp(ts)).sum())
        events.append(DataQualityEvent(
            DataQualityKind.DUPLICATE, ts,
            f"timestamp appears {count} times; never summed blindly",
            "error"))

    # Missing slots: the wall grid between the first and last stamp,
    # excluding labels that never occur, minus the labels present.
    if aware:
        grid = pd.date_range(first, last, freq=f"{interval_minutes}min")
        missing = [ts for ts in grid if ts not in set(index)]
        missing_labels = [ts.tz_convert(_NY).tz_localize(None)
                          for ts in missing]
    else:
        grid = pd.date_range(first, last, freq=f"{interval_minutes}min")
        spring_days = {y: _dst_transition_dates(y)[0]
                       for y in {ts.year for ts in grid}}
        grid = [ts for ts in grid
                if not (spring_days.get(ts.year) == ts.date()
                        and ts.hour == 2)]
        present = set(wall)
        missing_labels = [ts for ts in grid if ts not in present]
    missing_strs = [ts.strftime("%Y-%m-%d %H:%M:%S")
                    for ts in missing_labels]
    for start, end, count in _group_missing_into_blocks(missing_labels):
        events.append(DataQualityEvent(
            DataQualityKind.GAP,
            start.strftime("%Y-%m-%d %H:%M:%S"),
            f"missing {count} slots "
            f"{start.strftime('%Y-%m-%d %H:%M:%S')}-"
            f"{end.strftime('%Y-%m-%d %H:%M:%S')}",
            "warning"))

    # Per-day wall-clock findings and states. Group positions once;
    # rescanning the whole index per day would be O(days * rows).
    day_positions: dict = {}
    for pos, ts in enumerate(wall):
        day_positions.setdefault(ts.date(), []).append(pos)
    days = sorted(day_positions)
    dupe_days = {label[:10] for label in dupes}
    transitions = {y: _dst_transition_dates(y) for y in {d.year for d in days}}
    last_day = days[-1]
    for day in days:
        key = day.isoformat()
        positions = day_positions[day]
        count = len(positions)
        expected[key] = _expected_slots(day, interval_minutes)
        spring, fall = transitions[day.year]
        is_dst_day = day in (spring, fall)
        day_index = index[positions]
        day_frame = frame.iloc[positions]

        if not aware:
            if day == fall:
                for ts in sorted({t for t in day_index if t.hour == 1}):
                    events.append(DataQualityEvent(
                        DataQualityKind.WALL_CLOCK_AMBIGUOUS,
                        ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "fall-back 01:xx wall label occurs twice; no fold "
                        "recorded, so no UTC offset is assigned",
                        "warning"))
            if day == spring:
                for ts in sorted({t for t in day_index if t.hour == 2}):
                    events.append(DataQualityEvent(
                        DataQualityKind.WALL_CLOCK_NONEXISTENT,
                        ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "spring-forward 02:xx wall label never occurs",
                        "warning"))
            # Labels present that never occur, and real labels absent.
            valid = set(_expected_wall_labels(day, interval_minutes))
            absent = sorted(set(valid) - {t for t in day_index})
            day_missing = [t for t in missing_labels if t.date() == day]
            labels_exact = (count == expected[key]
                            and not absent and not day_missing)
        else:
            day_missing = [t for t in missing_labels if t.date() == day]
            labels_exact = count == expected[key] and not day_missing

        if is_dst_day:
            events.append(DataQualityEvent(
                DataQualityKind.DST_TRANSITION, key,
                f"DST transition day: {count} of {expected[key]} slots",
                "info"))

        zeros = int((day_frame["kwh"] == 0).sum()) if "kwh" in day_frame else 0
        if zeros:
            events.append(DataQualityEvent(
                DataQualityKind.ZERO_READING, key,
                f"{zeros} of {count} intervals read 0.00 kWh",
                "warning"))

        # The last day ends when the export ends: if every slot up to
        # the last timestamp is present, the day is partial, not gapped
        # (the interval_quality convention). A hole inside the observed
        # span is a coverage gap instead.
        is_partial = (day == last_day and len(day_index)
                      and day_index[-1].hour < 23 and not day_missing)
        if is_partial:
            events.append(DataQualityEvent(
                DataQualityKind.PARTIAL_DAY, key,
                f"export ends {day_index[-1].strftime('%Y-%m-%d %H:%M:%S')}; "
                "later slots are not yet exported, not missing",
                "warning"))

        if key in dupe_days:
            state = DayState.DUPLICATE
        elif is_dst_day and not labels_exact:
            state = DayState.DST_UNRESOLVED
        elif is_partial:
            state = DayState.PARTIAL_DAY
        elif count < expected[key]:
            state = DayState.COVERAGE_GAP
        elif zeros and zeros == count and count > 0:
            state = DayState.ZERO_DAY
        elif is_dst_day:
            state = DayState.DST_TRANSITION
        else:
            state = DayState.COMPLETE
        day_states[key] = state.value

    return IntervalAudit(events=tuple(events), day_states=day_states,
                         expected_slots=expected,
                         missing_slots=tuple(missing_strs),
                         duplicate_timestamps=tuple(dupes))


# ---------------------------------------------------------------------------
# Safe ingestion of the PSEG interval CSV
# ---------------------------------------------------------------------------

def _check_file_order(timestamps) -> list[DataQualityEvent]:
    """Duplicate and non-monotonic findings in raw file order."""
    events: list[DataQualityEvent] = []
    seen: dict[str, int] = {}
    for ts in timestamps:
        label = ts.strftime("%Y-%m-%d %H:%M:%S")
        seen[label] = seen.get(label, 0) + 1
        if seen[label] == 2:
            events.append(DataQualityEvent(
                DataQualityKind.DUPLICATE, label,
                "timestamp appears more than once in the export; "
                "never summed blindly", "error"))
    for earlier, later in zip(timestamps, timestamps[1:]):
        if later < earlier:
            events.append(DataQualityEvent(
                DataQualityKind.NON_MONOTONIC,
                later.strftime("%Y-%m-%d %H:%M:%S"),
                f"export order goes back from "
                f"{earlier.strftime('%Y-%m-%d %H:%M:%S')} to "
                f"{later.strftime('%Y-%m-%d %H:%M:%S')}; rows are not "
                "re-sorted silently", "error"))
            break
    return events


def ingest_intervals(path, *, interval_minutes: int = 15):
    """Safely ingest a PSEG interval CSV.

    Returns ``(frame, audit)``: the parsed frame (sorted by timestamp;
    the file on disk is untouched) and its :class:`IntervalAudit`.
    Raises :class:`InvalidExportError` on duplicate timestamps,
    non-monotonic file order, spacing that is not a multiple of the
    declared grid, energy/power values inconsistent with a
    ``interval_minutes``-minute interval, or non-finite/negative
    readings. Gaps, zeros, partial days and DST days are reported by
    the audit, not rejected.
    """
    raw = pd.read_csv(path)
    required = {"Start", "kWh", "kW"}
    if not required.issubset(raw.columns):
        raise InvalidExportError(
            "Interval CSV requires Start, kWh and kW columns",
            [DataQualityEvent(DataQualityKind.INVALID_EXPORT, None,
                              "Interval CSV requires Start, kWh and kW "
                              "columns", "error")])
    timestamps = pd.to_datetime(raw["Start"], format="%m/%d/%Y %I:%M:%S %p",
                                errors="raise")
    order_events = _check_file_order(list(timestamps))
    if order_events:
        kinds = {e.kind for e in order_events}
        if DataQualityKind.DUPLICATE in kinds:
            raise InvalidExportError(
                "Duplicate wall timestamps require meter timezone or "
                "fold metadata; never sum blindly", order_events)
        raise InvalidExportError(
            "Non-monotonic export order; rows are not re-sorted silently",
            order_events)

    frame = pd.DataFrame(
        {"kwh": pd.to_numeric(raw["kWh"], errors="raise").to_numpy(),
         "kw": pd.to_numeric(raw["kW"], errors="raise").to_numpy()},
        index=pd.DatetimeIndex(timestamps))
    frame = frame.sort_index()
    if not np.isfinite(frame.to_numpy()).all() or (frame < 0).any().any():
        raise InvalidExportError(
            "Nonfinite or negative readings require explicit "
            "export/import semantics",
            [DataQualityEvent(DataQualityKind.INVALID_EXPORT, None,
                              "non-finite or negative readings", "error")])

    unit_events: list[DataQualityEvent] = []
    diffs = frame.index.to_series().diff().dropna()
    bad_spacing = diffs[
        (diffs < pd.Timedelta(minutes=interval_minutes))
        | ((diffs / pd.Timedelta(minutes=interval_minutes)) % 1 != 0)]
    if len(bad_spacing):
        first = bad_spacing.index[0]
        unit_events.append(DataQualityEvent(
            DataQualityKind.TIME_UNIT_MISMATCH,
            first.strftime("%Y-%m-%d %H:%M:%S"),
            f"interval spacing {bad_spacing.iloc[0]} is not a multiple "
            f"of {interval_minutes} minutes", "error"))
    mismatch = (frame["kw"] - (60 / interval_minutes)
                * frame["kwh"]).abs() > KW_KWH_TOLERANCE
    if mismatch.any():
        first = frame.index[mismatch][0]
        unit_events.append(DataQualityEvent(
            DataQualityKind.TIME_UNIT_MISMATCH,
            first.strftime("%Y-%m-%d %H:%M:%S"),
            f"kW disagrees with kWh for a {interval_minutes}-minute "
            "interval (kW is 4*kWh up to rounding)", "error"))
    if unit_events:
        raise InvalidExportError(
            "Mismatched time units: spacing or energy/power values do "
            "not match the declared interval", unit_events)
    return frame, audit_intervals(frame, interval_minutes=interval_minutes)
