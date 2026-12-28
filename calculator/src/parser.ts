import { assertNonNegativeFinite, validateTimestamp } from "./tariff";
import type { IntervalSeries, TimestampOptions } from "./types";

export interface DailyAggregate {
  date: string;
  kwh: number;
  slots: number;
  peakSlotCount: number;
}

export interface IntervalCoverageReport {
  presentSlots: number;
  expectedSlots: number;
  coverageRatio: number;
  complete: boolean;
  missingSlots: number;
}

/**
 * Parses a two-column (or named timestamp/kwh) CSV export into a validated
 * interval series, rejecting negative or non-finite values and duplicate timestamps.
 */
export function parseIntervalCsv(
  csvText: string,
  options?: TimestampOptions,
): IntervalSeries {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);
  if (lines.length < 2) {
    throw new Error("Interval CSV must contain a header and at least one row");
  }
  const headers = lines[0]!.split(",").map((h) => h.trim().toLowerCase());
  const tsIdx = headers.findIndex((h) => h === "timestamp" || h === "ts" || h === "datetime");
  const kwhIdx = headers.findIndex((h) => h === "kwh" || h === "energy_kwh" || h === "usage_kwh");
  if (tsIdx === -1 || kwhIdx === -1) {
    throw new Error("Interval CSV header must include timestamp and kwh columns");
  }

  const timestamps: string[] = [];
  const kwh: number[] = [];
  const seen = new Set<string>();

  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i]!.split(",").map((c) => c.trim());
    const rawTs = cells[tsIdx];
    const rawKwh = cells[kwhIdx];
    if (rawTs === undefined || rawKwh === undefined) {
      throw new Error(`Malformed CSV row ${i + 1}`);
    }
    const normalizedTs = rawTs.includes(" ") ? rawTs.replace(" ", "T") : rawTs;
    validateTimestamp(normalizedTs, options);
    if (seen.has(normalizedTs)) {
      throw new Error(`Duplicate timestamp ${normalizedTs} on row ${i + 1}`);
    }
    seen.add(normalizedTs);
    const val = Number(rawKwh);
    assertNonNegativeFinite(`kwh (row ${i + 1})`, val);
    timestamps.push(normalizedTs);
    kwh.push(val);
  }

  return { timestamps, kwh };
}

export function sliceIntervalPeriod(
  series: IntervalSeries,
  startInclusive: string,
  endExclusive: string,
): IntervalSeries {
  const timestamps: string[] = [];
  const kwh: number[] = [];
  for (let i = 0; i < series.timestamps.length; i++) {
    const ts = series.timestamps[i]!;
    if (ts >= startInclusive && ts < endExclusive) {
      timestamps.push(ts);
      kwh.push(series.kwh[i]!);
    }
  }
  return { timestamps, kwh };
}

export function checkFixedCadenceCoverage(
  timestamps: readonly string[],
  expectedSlots: number,
): IntervalCoverageReport {
  if (!Number.isInteger(expectedSlots) || expectedSlots < 0) {
    throw new RangeError("expectedSlots must be a nonnegative integer");
  }
  const presentSlots = timestamps.length;
  const ratio = expectedSlots === 0 ? 0 : presentSlots / expectedSlots;
  return {
    presentSlots,
    expectedSlots,
    coverageRatio: ratio,
    complete: presentSlots === expectedSlots,
    missingSlots: Math.max(0, expectedSlots - presentSlots),
  };
}

export function aggregateDaily(series: IntervalSeries): DailyAggregate[] {
  const byDay = new Map<string, DailyAggregate>();
  for (let i = 0; i < series.timestamps.length; i++) {
    const ts = series.timestamps[i]!;
    const date = ts.slice(0, 10);
    const hour = Number(ts.slice(11, 13));
    const energy = series.kwh[i]!;
    const existing = byDay.get(date);
    if (existing) {
      existing.kwh += energy;
      existing.slots += 1;
      if (hour >= 15 && hour < 19) {
        existing.peakSlotCount += 1;
      }
    } else {
      byDay.set(date, {
        date,
        kwh: energy,
        slots: 1,
        peakSlotCount: hour >= 15 && hour < 19 ? 1 : 0,
      });
    }
  }
  return Array.from(byDay.values()).sort((a, b) => a.date.localeCompare(b.date));
}
