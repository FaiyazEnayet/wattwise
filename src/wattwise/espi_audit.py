"""Green Button ESPI XML parser and deterministic bill-audit engine.

Parses ESPI (Energy Services Provider Interface) Atom feeds into
UTC-ordered interval records, preserves household-local timestamps and
DST folds without overwriting duplicate fall-back hours, detects missing
and malformed blocks explicitly, and decomposes modeled charges using
wattwise's tariff interface (marginal_price, fixed_charge, is_peak).
"""

from __future__ import annotations

import datetime as dt
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Iterable
from zoneinfo import ZoneInfo

from .contracts import (
    DataQualityEvent,
    DataQualityKind,
    DayState,
    InvalidExportError,
    _dst_transition_dates,
    _expected_slots,
)
from .greenbutton import _NS, _hour_segments, _text

__all__ = [
    "AUDIT_SCHEMA",
    "EspiReading",
    "BillAuditResult",
    "parse_espi_intervals",
    "audit_espi_bill",
    "format_audit_text",
]

AUDIT_SCHEMA = "wattwise-espi-bill-audit/1"


@dataclass(frozen=True)
class EspiReading:
    """Single validated ESPI interval reading anchored in UTC epoch."""

    epoch_start: int
    duration_s: int
    kwh: float
    multiplier: int


@dataclass(frozen=True)
class BillAuditResult:
    """Deterministic bill decomposition and reconciliation result."""

    schema: str
    timezone: str
    tariff_name: str
    status: str
    period: dict
    energy: dict
    charges: dict
    reconciliation: dict
    quality: dict
    days: list[dict]

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "timezone": self.timezone,
            "tariff": self.tariff_name,
            "status": self.status,
            "period": dict(self.period),
            "energy": dict(self.energy),
            "charges": dict(self.charges),
            "reconciliation": dict(self.reconciliation),
            "quality": dict(self.quality),
            "days": [dict(row) for row in self.days],
        }


def _load_xml_text(path_or_xml: str) -> str:
    head = path_or_xml[:5000]
    if "<feed" in head or path_or_xml.lstrip().startswith("<"):
        return path_or_xml
    with open(path_or_xml, "r", encoding="utf-8") as handle:
        return handle.read()


def _parse_multiplier(block) -> tuple[int | None, float, DataQualityEvent | None]:
    mult_txt = _text(block, ".//espi:powerOfTenMultiplier")
    if mult_txt is None:
        return 0, 1.0, None
    try:
        multiplier = int(mult_txt)
        scale = 10.0 ** multiplier
        if scale == 0.0 or not math.isfinite(scale):
            raise OverflowError("multiplier is not representable")
    except (ValueError, OverflowError):
        event = DataQualityEvent(
            DataQualityKind.INVALID_EXPORT,
            None,
            f"powerOfTenMultiplier {mult_txt!r} is not a representable integer",
            "error",
        )
        return None, 0.0, event
    return multiplier, scale, None


def parse_espi_intervals(
    path_or_xml: str,
    tz: str | ZoneInfo = "America/New_York",
) -> tuple[list[EspiReading], list[DataQualityEvent]]:
    """Parse an ESPI XML feed strictly into ordered EspiReading items.

    Rejects malformed XML, empty feeds, invalid powerOfTenMultiplier
    values, missing/unparseable/non-finite/negative readings, duplicate
    starts, overlapping intervals, and non-monotonic ordering by raising
    InvalidExportError with typed DataQualityEvent entries.
    """
    zone = tz if isinstance(tz, ZoneInfo) else ZoneInfo(tz)
    xml_text = _load_xml_text(path_or_xml)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise InvalidExportError(
            "Invalid Green Button XML syntax",
            [
                DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT,
                    None,
                    f"Green Button feed is not well-formed XML: {exc}",
                    "error",
                )
            ],
        ) from exc

    blocks = root.findall(".//espi:IntervalBlock", _NS)
    if not blocks:
        raise InvalidExportError(
            "No IntervalBlock elements found in Green Button XML",
            [
                DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT,
                    None,
                    "Green Button feed contains no espi:IntervalBlock elements",
                    "error",
                )
            ],
        )

    parse_events: list[DataQualityEvent] = []
    readings: list[EspiReading] = []

    for block_idx, block in enumerate(blocks):
        multiplier, scale, mult_err = _parse_multiplier(block)
        if mult_err is not None:
            parse_events.append(mult_err)
        raw_readings = block.findall("espi:IntervalReading", _NS)
        if not raw_readings:
            parse_events.append(
                DataQualityEvent(
                    DataQualityKind.INVALID_EXPORT,
                    None,
                    f"IntervalBlock {block_idx} contains no readings",
                    "error",
                )
            )
            continue
        for item in raw_readings:
            start_txt = _text(item, "espi:timePeriod/espi:start")
            dur_txt = _text(item, "espi:timePeriod/espi:duration")
            val_txt = _text(item, "espi:value")
            missing = [
                name
                for name, text in (
                    ("start", start_txt),
                    ("duration", dur_txt),
                    ("value", val_txt),
                )
                if not text
            ]
            if missing:
                parse_events.append(
                    DataQualityEvent(
                        DataQualityKind.INVALID_EXPORT,
                        None,
                        "Green Button reading is missing " + ", ".join(missing),
                        "error",
                    )
                )
                continue
            try:
                epoch = int(start_txt)
                duration_s = int(dur_txt)
                raw_value = float(val_txt)
                dt.datetime.fromtimestamp(epoch, tz=zone)
                wh = raw_value * scale if multiplier is not None else 0.0
                kwh = wh / 1000.0
            except (ValueError, OverflowError, OSError):
                parse_events.append(
                    DataQualityEvent(
                        DataQualityKind.INVALID_EXPORT,
                        None,
                        f"Malformed reading start={start_txt!r} "
                        f"duration={dur_txt!r} value={val_txt!r}",
                        "error",
                    )
                )
                continue
            if duration_s <= 0:
                parse_events.append(
                    DataQualityEvent(
                        DataQualityKind.TIME_UNIT_MISMATCH,
                        str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                        f"duration {duration_s} seconds must be positive",
                        "error",
                    )
                )
                continue
            if not math.isfinite(kwh) or kwh < 0.0:
                parse_events.append(
                    DataQualityEvent(
                        DataQualityKind.INVALID_EXPORT,
                        str(dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc)),
                        "reading value must be finite and nonnegative",
                        "error",
                    )
                )
                continue
            readings.append(
                EspiReading(
                    epoch_start=epoch,
                    duration_s=duration_s,
                    kwh=kwh,
                    multiplier=multiplier if multiplier is not None else 0,
                )
            )

    if parse_events:
        raise InvalidExportError(
            "Invalid Green Button export semantics; see events",
            parse_events,
        )

    order_events: list[DataQualityEvent] = []
    seen_starts: set[int] = set()
    prev_start: int | None = None
    prev_end: int | None = None
    for reading in readings:
        utc_ts = str(dt.datetime.fromtimestamp(reading.epoch_start, tz=dt.timezone.utc))
        if reading.epoch_start in seen_starts:
            order_events.append(
                DataQualityEvent(
                    DataQualityKind.DUPLICATE,
                    utc_ts,
                    "duplicate reading start epoch",
                    "error",
                )
            )
        seen_starts.add(reading.epoch_start)
        if prev_start is not None and reading.epoch_start < prev_start:
            order_events.append(
                DataQualityEvent(
                    DataQualityKind.NON_MONOTONIC,
                    utc_ts,
                    "readings are not in ascending epoch order",
                    "error",
                )
            )
            break
        if prev_end is not None and reading.epoch_start < prev_end:
            order_events.append(
                DataQualityEvent(
                    DataQualityKind.DUPLICATE,
                    utc_ts,
                    "overlapping interval readings cover the same time span",
                    "error",
                )
            )
            break
        prev_start = reading.epoch_start
        prev_end = reading.epoch_start + reading.duration_s

    if order_events:
        raise InvalidExportError(
            "Invalid Green Button interval ordering; see events",
            order_events,
        )

    return readings, []


def _gap_events(readings: Iterable[EspiReading]) -> list[DataQualityEvent]:
    """Detect contiguous gaps strictly in UTC epoch seconds."""
    ordered = list(readings)
    events: list[DataQualityEvent] = []
    for earlier, later in zip(ordered, ordered[1:]):
        expected_next = earlier.epoch_start + earlier.duration_s
        if later.epoch_start > expected_next:
            gap_s = later.epoch_start - expected_next
            start_utc = dt.datetime.fromtimestamp(expected_next, tz=dt.timezone.utc)
            end_utc = dt.datetime.fromtimestamp(later.epoch_start, tz=dt.timezone.utc)
            hours = gap_s / 3600.0
            events.append(
                DataQualityEvent(
                    DataQualityKind.GAP,
                    str(start_utc),
                    f"missing {hours:.2f} hours between {start_utc} and {end_utc}",
                    "warning",
                )
            )
    return events


def _validate_tariff(tariff) -> None:
    for method in ("marginal_price", "fixed_charge"):
        if not callable(getattr(tariff, method, None)):
            raise ValueError(
                f"tariff must implement {method}(); see wattwise.household"
            )


def _check_positive_tolerance(tolerance_usd: float) -> float:
    if isinstance(tolerance_usd, bool) or not isinstance(
        tolerance_usd, (int, float)
    ):
        raise ValueError(f"tolerance_usd must be numeric, got {tolerance_usd!r}")
    val = float(tolerance_usd)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"tolerance_usd must be finite and nonnegative, got {tolerance_usd!r}")
    return val


def audit_espi_bill(
    path_or_xml: str,
    tariff,
    *,
    tz: str | ZoneInfo = "America/New_York",
    billed_days: int | None = None,
    billed_usd: float | None = None,
    tolerance_usd: float = 0.01,
) -> BillAuditResult:
    """Audit a Green Button ESPI XML feed against a declared tariff.

    Allocates each reading across local clock hours in proportion to
    overlap (using wattwise.greenbutton._hour_segments) so sub-hourly
    intervals that straddle a peak boundary split accurately and DST
    fall-back duplicate hours conserve energy without overwriting.
    """
    _validate_tariff(tariff)
    tol = _check_positive_tolerance(tolerance_usd)
    if billed_usd is not None:
        if isinstance(billed_usd, bool) or not isinstance(billed_usd, (int, float)):
            raise ValueError(f"billed_usd must be numeric, got {billed_usd!r}")
        billed_val = float(billed_usd)
        if not math.isfinite(billed_val) or billed_val < 0.0:
            raise ValueError(f"billed_usd must be finite and nonnegative, got {billed_usd!r}")
    else:
        billed_val = None

    if billed_days is not None:
        if isinstance(billed_days, bool) or not isinstance(billed_days, int) or billed_days < 1:
            raise ValueError(f"billed_days must be a positive integer, got {billed_days!r}")

    zone = tz if isinstance(tz, ZoneInfo) else ZoneInfo(tz)
    tz_name = zone.key if hasattr(zone, "key") and zone.key else str(zone)
    readings, quality_events = parse_espi_intervals(path_or_xml, tz=zone)
    quality_events.extend(_gap_events(readings))

    is_peak_fn = getattr(tariff, "is_peak", None)
    has_peak = callable(is_peak_fn)

    total_kwh = 0.0
    peak_kwh = 0.0
    offpeak_kwh = 0.0
    peak_usd = 0.0
    offpeak_usd = 0.0

    # Per-local-day aggregation keeps each UTC epoch segment distinct so
    # fall-back duplicate hours are both counted in hours_present and costed.
    day_totals: dict[dt.date, dict] = {}
    hour_counts_by_day: dict[dt.date, set[int]] = {}
    missing_gap_dates: set[dt.date] = set()

    for earlier, later in zip(readings, readings[1:]):
        expected_next = earlier.epoch_start + earlier.duration_s
        if later.epoch_start > expected_next:
            cursor = expected_next
            while cursor < later.epoch_start:
                missing_gap_dates.add(dt.datetime.fromtimestamp(cursor, tz=zone).date())
                cursor += 3600

    for reading in readings:
        segments = list(_hour_segments(reading.epoch_start, reading.duration_s, zone))
        seg_cursor = reading.epoch_start
        for local_stamp, overlap_s in segments:
            seg_kwh = reading.kwh * (overlap_s / reading.duration_s)
            price = float(tariff.marginal_price(local_stamp))
            if not math.isfinite(price) or price < 0.0:
                raise ValueError(f"tariff returned invalid price {price!r} at {local_stamp}")
            seg_usd = seg_kwh * price
            peak_flag = bool(is_peak_fn(local_stamp)) if has_peak else False

            total_kwh += seg_kwh
            if peak_flag:
                peak_kwh += seg_kwh
                peak_usd += seg_usd
            else:
                offpeak_kwh += seg_kwh
                offpeak_usd += seg_usd

            day = local_stamp.date()
            row = day_totals.setdefault(
                day,
                {
                    "date": day.isoformat(),
                    "total_kwh": 0.0,
                    "peak_kwh": 0.0,
                    "offpeak_kwh": 0.0,
                    "energy_usd": 0.0,
                },
            )
            row["total_kwh"] += seg_kwh
            if peak_flag:
                row["peak_kwh"] += seg_kwh
            else:
                row["offpeak_kwh"] += seg_kwh
            row["energy_usd"] += seg_usd

            # Track distinct UTC hour buckets mapped into each local day.
            hour_counts_by_day.setdefault(day, set()).add(int(seg_cursor // 3600))
            seg_cursor += overlap_s

    all_days = sorted(day_totals)
    first_local = dt.datetime.fromtimestamp(readings[0].epoch_start, tz=zone)
    last_local = dt.datetime.fromtimestamp(
        readings[-1].epoch_start + readings[-1].duration_s, tz=zone
    )
    if billed_days is None:
        days_used = (all_days[-1] - all_days[0]).days + 1
        days_source = "derived_inclusive_local_days"
    else:
        days_used = billed_days
        days_source = "declared"

    transitions = {year: _dst_transition_dates(year) for year in {d.year for d in all_days}}
    day_rows: list[dict] = []
    dst_days: list[str] = []
    gap_days: list[str] = []

    for day in all_days:
        hours_present = len(hour_counts_by_day.get(day, set()))
        expected_hours = _expected_slots(day, 60)
        spring, fall = transitions[day.year]
        is_dst_day = day in (spring, fall)
        has_gap = day in missing_gap_dates
        if is_dst_day:
            dst_days.append(day.isoformat())
            quality_events.append(
                DataQualityEvent(
                    DataQualityKind.DST_TRANSITION,
                    day.isoformat(),
                    f"DST transition day: {hours_present} of {expected_hours} hours observed",
                    "info",
                )
            )
        if has_gap:
            gap_days.append(day.isoformat())
            state = DayState.COVERAGE_GAP
        elif is_dst_day and hours_present == expected_hours:
            state = DayState.DST_TRANSITION
        elif is_dst_day:
            state = DayState.DST_UNRESOLVED
        else:
            state = DayState.COMPLETE

        row = day_totals[day]
        day_rows.append(
            {
                "date": row["date"],
                "hours_observed": hours_present,
                "expected_hours": expected_hours,
                "is_dst_day": is_dst_day,
                "day_state": state.value,
                "total_kwh": round(row["total_kwh"], 6),
                "peak_kwh": round(row["peak_kwh"], 6) if has_peak else None,
                "offpeak_kwh": round(row["offpeak_kwh"], 6) if has_peak else None,
                "energy_usd": round(row["energy_usd"], 6),
            }
        )

    energy_usd = peak_usd + offpeak_usd
    fixed_charge_usd = float(tariff.fixed_charge(days_used))
    modeled_bill_usd = energy_usd + fixed_charge_usd
    blended = energy_usd / total_kwh if total_kwh > 0 else None
    peak_share = peak_kwh / total_kwh if has_peak and total_kwh > 0 else None

    if billed_val is None:
        status = "modeled_only"
        reconciliation = {
            "actual_billed_usd": None,
            "modeled_bill_usd": round(modeled_bill_usd, 6),
            "bill_diff_usd": None,
            "abs_error_usd": None,
            "relative_error_pct": None,
            "tolerance_usd": tol,
            "within_tolerance": None,
        }
    else:
        diff = billed_val - modeled_bill_usd
        abs_err = abs(diff)
        rel_pct = (100.0 * abs_err / billed_val) if billed_val > 0 else None
        within = abs_err <= tol
        status = "ok" if within else "mismatch"
        reconciliation = {
            "actual_billed_usd": round(billed_val, 6),
            "modeled_bill_usd": round(modeled_bill_usd, 6),
            "bill_diff_usd": round(diff, 6),
            "abs_error_usd": round(abs_err, 6),
            "relative_error_pct": round(rel_pct, 4) if rel_pct is not None else None,
            "tolerance_usd": tol,
            "within_tolerance": within,
        }

    tariff_name = str(getattr(tariff, "name", type(tariff).__name__))
    gap_count = sum(1 for ev in quality_events if ev.kind == DataQualityKind.GAP)

    return BillAuditResult(
        schema=AUDIT_SCHEMA,
        timezone=tz_name,
        tariff_name=tariff_name,
        status=status,
        period={
            "start_local": first_local.isoformat(),
            "end_local": last_local.isoformat(),
            "start_utc": dt.datetime.fromtimestamp(
                readings[0].epoch_start, tz=dt.timezone.utc
            ).isoformat(),
            "end_utc": dt.datetime.fromtimestamp(
                readings[-1].epoch_start + readings[-1].duration_s,
                tz=dt.timezone.utc,
            ).isoformat(),
            "readings_count": len(readings),
            "billed_days": days_used,
            "billed_days_source": days_source,
        },
        energy={
            "total_kwh": round(total_kwh, 6),
            "peak_kwh": round(peak_kwh, 6) if has_peak else None,
            "offpeak_kwh": round(offpeak_kwh, 6) if has_peak else None,
            "peak_share": round(peak_share, 6) if peak_share is not None else None,
            "blended_price_per_kwh": round(blended, 6) if blended is not None else None,
        },
        charges={
            "peak_energy_usd": round(peak_usd, 6) if has_peak else None,
            "offpeak_energy_usd": round(offpeak_usd, 6) if has_peak else None,
            "energy_usd": round(energy_usd, 6),
            "fixed_charge_usd": round(fixed_charge_usd, 6),
            "modeled_bill_usd": round(modeled_bill_usd, 6),
        },
        reconciliation=reconciliation,
        quality={
            "gap_count": gap_count,
            "gap_days": gap_days,
            "dst_days": dst_days,
            "events": [event.as_dict() for event in quality_events],
        },
        days=day_rows,
    )


def format_audit_text(result: BillAuditResult) -> str:
    """Render a compact, readable bill-audit summary for terminal output."""
    rec = result.reconciliation
    ch = result.charges
    en = result.energy
    lines = [
        f"Green Button ESPI Bill Audit ({result.status})",
        f"Tariff:   {result.tariff_name}",
        f"Timezone: {result.timezone}",
        f"Period:   {result.period['start_local']} to {result.period['end_local']} "
        f"({result.period['billed_days']} days, {result.period['readings_count']} readings)",
        f"Energy:   {en['total_kwh']:.3f} kWh",
    ]
    if en["peak_kwh"] is not None:
        pct = 100.0 * en["peak_share"] if en["peak_share"] is not None else 0.0
        lines.append(
            f"  Peak:     {en['peak_kwh']:.3f} kWh ({pct:.1f}%)  ${ch['peak_energy_usd']:.4f}"
        )
        lines.append(
            f"  Off-peak: {en['offpeak_kwh']:.3f} kWh  ${ch['offpeak_energy_usd']:.4f}"
        )
    lines.extend(
        [
            f"Energy charge: ${ch['energy_usd']:.4f}",
            f"Fixed charge:  ${ch['fixed_charge_usd']:.4f}",
            f"Modeled bill:  ${ch['modeled_bill_usd']:.4f}",
        ]
    )
    if rec["actual_billed_usd"] is not None:
        lines.append(f"Actual bill:   ${rec['actual_billed_usd']:.4f}")
        lines.append(
            f"Diff (act-mod): ${rec['bill_diff_usd']:+.6f} "
            f"(tol ${rec['tolerance_usd']:.4f}, within={rec['within_tolerance']})"
        )
    lines.append(
        f"Quality: {result.quality['gap_count']} gap(s), "
        f"DST days={len(result.quality['dst_days'])}"
    )
    return "\n".join(lines) + "\n"
