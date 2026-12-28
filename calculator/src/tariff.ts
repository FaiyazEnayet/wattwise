import * as fs from "node:fs";
import * as path from "node:path";
import type {
  IntervalSeries,
  PlanSensitivity,
  ReplayPlanId,
  RepricePlanSummary,
  Season,
  TariffSchedule,
  TimestampOptions,
  TodPlanId,
} from "./types";

export const PUBLISHED_DEFAULT_SUPPLY_RATE = 0.1392;
export const PUBLISHED_DAILY_SERVICE_CHARGE = 0.54;

export function assertNonNegativeFinite(name: string, value: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a finite nonnegative number, got ${String(value)}`);
  }
  return value;
}

export function loadDefaultTariffSchedule(): TariffSchedule {
  const candidates = [
    path.resolve(__dirname, "../../../src/wattwise/tariff_schedule.json"),
    path.resolve(__dirname, "../../src/wattwise/tariff_schedule.json"),
    path.resolve(process.cwd(), "src/wattwise/tariff_schedule.json"),
    path.resolve(process.cwd(), "../src/wattwise/tariff_schedule.json"),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      const raw = fs.readFileSync(candidate, "utf8");
      return JSON.parse(raw) as TariffSchedule;
    }
  }
  throw new Error("Could not locate src/wattwise/tariff_schedule.json");
}

function nthSunday(year: number, month: number, n: number): number {
  const first = new Date(Date.UTC(year, month - 1, 1));
  const offset = (7 - first.getUTCDay()) % 7;
  return 1 + offset + 7 * (n - 1);
}

function formatDate(year: number, month: number, day: number): string {
  return `${year}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function dstDate(year: number, month: number, n: number): string {
  return formatDate(year, month, nthSunday(year, month, n));
}

function nthWeekday(year: number, month: number, weekday: number, n: number): Date {
  // weekday: Mon=0..Sun=6 matching Python date.weekday()
  const first = new Date(Date.UTC(year, month - 1, 1));
  const pyFirstWeekday = (first.getUTCDay() + 6) % 7;
  const offset = (weekday - pyFirstWeekday + 7) % 7;
  return new Date(Date.UTC(year, month - 1, 1 + offset + 7 * (n - 1)));
}

function lastWeekday(year: number, month: number, weekday: number): Date {
  const last = new Date(Date.UTC(year, month, 0));
  const pyLastWeekday = (last.getUTCDay() + 6) % 7;
  const diff = (pyLastWeekday - weekday + 7) % 7;
  return new Date(Date.UTC(year, month - 1, last.getUTCDate() - diff));
}

function observedDate(d: Date): Date {
  const pyWeekday = (d.getUTCDay() + 6) % 7;
  if (pyWeekday === 5) {
    return new Date(d.getTime() - 86_400_000);
  }
  if (pyWeekday === 6) {
    return new Date(d.getTime() + 86_400_000);
  }
  return d;
}

function toIsoDate(d: Date): string {
  return d.toISOString().slice(0, 10);
}

/**
 * US federal holidays whose observed date falls in `year`.
 * Matches src/wattwise/rates.py federal_holidays(year).
 */
export function federalHolidays(year: number): string[] {
  const raw = [
    observedDate(new Date(Date.UTC(year, 0, 1))),
    nthWeekday(year, 1, 0, 3),
    nthWeekday(year, 2, 0, 3),
    lastWeekday(year, 5, 0),
    observedDate(new Date(Date.UTC(year, 5, 19))),
    observedDate(new Date(Date.UTC(year, 6, 4))),
    nthWeekday(year, 9, 0, 1),
    nthWeekday(year, 10, 0, 2),
    observedDate(new Date(Date.UTC(year, 10, 11))),
    nthWeekday(year, 11, 3, 4),
    observedDate(new Date(Date.UTC(year, 11, 25))),
  ];
  const dates = new Set<string>();
  for (const d of raw) {
    if (d.getUTCFullYear() === year) {
      dates.add(toIsoDate(d));
    }
  }
  const nextJan1 = new Date(Date.UTC(year + 1, 0, 1));
  if ((nextJan1.getUTCDay() + 6) % 7 === 5) {
    dates.add(`${year}-12-31`);
  }
  return Array.from(dates).sort();
}

export function validateTimestamp(ts: string, options?: TimestampOptions): string {
  if (typeof ts !== "string") {
    throw new Error(`Invalid timestamp ${String(ts)}`);
  }
  const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?$/.exec(ts);
  if (!m) {
    throw new Error(`Invalid timestamp ${ts}`);
  }
  const y = Number(m[1]);
  const mo = Number(m[2]);
  const d = Number(m[3]);
  const h = Number(m[4]);
  const mi = Number(m[5]);
  const s = m[6] ? Number(m[6]) : 0;
  if (mo < 1 || mo > 12 || h > 23 || mi > 59 || s > 59) {
    throw new Error(`Invalid timestamp ${ts}`);
  }
  const probe = new Date(Date.UTC(y, mo - 1, d));
  if (probe.getUTCFullYear() !== y || probe.getUTCMonth() !== mo - 1 || probe.getUTCDate() !== d) {
    throw new Error(`Invalid timestamp ${ts}`);
  }
  if (!options?.allowUnresolvedDst) {
    const date = ts.slice(0, 10);
    if (date === dstDate(y, 3, 2) && h === 2) {
      throw new Error(`Nonexistent local time ${ts} (spring-forward hour in America/New_York)`);
    }
    if (date === dstDate(y, 11, 1) && h === 1) {
      throw new Error(`Ambiguous local time ${ts} (fall-back hour in America/New_York)`);
    }
  }
  return ts;
}

export function scheduleVersion(
  ts: string,
  schedule: TariffSchedule = loadDefaultTariffSchedule(),
  options?: TimestampOptions,
): string | null {
  validateTimestamp(ts, options);
  const date = ts.slice(0, 10);
  if (date < schedule.effective_from) {
    return null;
  }
  if (schedule.effective_to && date > schedule.effective_to) {
    return null;
  }
  return schedule.version;
}

export function isSummerMonth(month: number, schedule?: TariffSchedule): boolean {
  if (schedule) {
    return schedule.summer_months.includes(month);
  }
  return month >= 6 && month <= 9;
}

export function isPeakHour(
  ts: string,
  holidays?: ReadonlySet<string> | readonly string[],
  options?: TimestampOptions,
): boolean {
  validateTimestamp(ts, options);
  const dateStr = ts.slice(0, 10);
  const year = Number(ts.slice(0, 4));
  const hour = Number(ts.slice(11, 13));
  const d = new Date(`${dateStr}T00:00:00Z`);
  const day = d.getUTCDay();
  if (day === 0 || day === 6) {
    return false;
  }
  const holidayList = holidays ?? federalHolidays(year);
  const isHoliday =
    holidayList instanceof Set ? holidayList.has(dateStr) : (holidayList as readonly string[]).includes(dateStr);
  if (isHoliday) {
    return false;
  }
  return hour >= 15 && hour < 19;
}

/**
 * Standardized versioned 2026.1 replay marginal price ($/kWh) for Rate 194 or 195.
 * Matches src/wattwise/tariff_schedule.json and dashboard_ui/decisions.js exactly.
 */
export function replayPriceUsdPerKwh(
  ts: string,
  plan: TodPlanId,
  supplyUsdPerKwh: number,
  holidays?: ReadonlySet<string> | readonly string[],
  options?: TimestampOptions,
  schedule: TariffSchedule = loadDefaultTariffSchedule(),
): number {
  validateTimestamp(ts, options);
  assertNonNegativeFinite("supplyUsdPerKwh", supplyUsdPerKwh);
  const month = Number(ts.slice(5, 7));
  const hour = Number(ts.slice(11, 13));
  const season: Season = isSummerMonth(month, schedule) ? "summer" : "nonsummer";
  const peak = isPeakHour(ts, holidays, options);

  if (plan === "194") {
    const cell = peak ? schedule.plans["194"][season].peak : schedule.plans["194"][season].offpeak;
    return cell.delivery + cell.supply_multiplier * supplyUsdPerKwh;
  }
  if (hour >= schedule.night_hours.start || hour < schedule.night_hours.end) {
    const cell = schedule.plans["195"][season].night;
    return cell.delivery + cell.supply_multiplier * supplyUsdPerKwh;
  }
  const cell = peak ? schedule.plans["195"][season].peak : schedule.plans["195"][season].offpeak;
  return cell.delivery + cell.supply_multiplier * supplyUsdPerKwh;
}

export interface RepriceOptions extends TimestampOptions {
  startDate?: string;
  endDateExclusive?: string;
  fixedDays?: number;
  schedule?: TariffSchedule;
}

/**
 * Reprices an interval series across Rate 180 (with incremental 250 kWh summer
 * tier splitting), Rate 194, and Rate 195 under the versioned replay schedule.
 */
export function repriceIntervals(
  data: IntervalSeries,
  supplyUsdPerKwh: number,
  holidays?: ReadonlySet<string> | readonly string[],
  options?: RepriceOptions,
): RepricePlanSummary[] {
  assertNonNegativeFinite("supplyUsdPerKwh", supplyUsdPerKwh);
  if (data.timestamps.length !== data.kwh.length) {
    throw new Error("timestamps and kwh arrays must have identical length");
  }
  const schedule = options?.schedule ?? loadDefaultTariffSchedule();
  const startDate = options?.startDate ?? "2025-10-01";
  const endDate = options?.endDateExclusive ?? "2026-10-01";
  const fixedDays = options?.fixedDays ?? 365;

  const totals: Record<ReplayPlanId, number> = { "180": 0, "194": 0, "195": 0 };
  const monthly: Record<ReplayPlanId, number[]> = {
    "180": new Array<number>(12).fill(0),
    "194": new Array<number>(12).fill(0),
    "195": new Array<number>(12).fill(0),
  };
  const cumulative = new Map<string, number>();
  const flat180 = schedule.plans["180"];

  for (let i = 0; i < data.timestamps.length; i++) {
    const ts = data.timestamps[i]!;
    validateTimestamp(ts, options);
    const e = assertNonNegativeFinite("interval kwh", data.kwh[i]!);
    if (ts < startDate || ts >= endDate) {
      continue;
    }
    const key = ts.slice(0, 7);
    const year = Number(ts.slice(0, 4));
    const month = Number(ts.slice(5, 7));
    const monthIdx = (year - 2025) * 12 + month - 10;

    const before = cumulative.get(key) ?? 0;
    const low = Math.min(e, Math.max(flat180.tier_kwh - before, 0));
    const high = e - low;
    const flatDelivery = isSummerMonth(month, schedule)
      ? low * flat180.delivery + high * flat180.summer_high_delivery
      : e * flat180.delivery;
    const flatCost = flatDelivery + e * supplyUsdPerKwh;
    cumulative.set(key, before + e);

    for (const plan of ["180", "194", "195"] as const) {
      const cost =
        plan === "180" ? flatCost : e * replayPriceUsdPerKwh(ts, plan, supplyUsdPerKwh, holidays, options, schedule);
      totals[plan] += cost;
      if (monthIdx >= 0 && monthIdx < 12) {
        monthly[plan][monthIdx] = (monthly[plan][monthIdx] ?? 0) + cost;
      }
    }
  }

  const fixedUsd = fixedDays * schedule.service_usd_per_day;
  return (["180", "194", "195"] as const).map((plan) => ({
    plan,
    energyUsd: totals[plan],
    fixedUsd,
    totalUsd: totals[plan] + fixedUsd,
    monthlyEnergyUsd: monthly[plan],
  }));
}

export function supplySensitivity(
  data: IntervalSeries,
  supplyGrid: readonly number[],
  holidays?: ReadonlySet<string> | readonly string[],
  options?: RepriceOptions,
): {
  control: "194";
  tariffVersion: string;
  sourceDate: string;
  source: string;
  plans: Record<"180" | "195", PlanSensitivity>;
} {
  if (!supplyGrid.length) {
    throw new Error("supplyGrid must be non-empty");
  }
  for (const s of supplyGrid) {
    assertNonNegativeFinite("supplyGrid value", s);
  }
  const schedule = options?.schedule ?? loadDefaultTariffSchedule();
  const diffAt = (plan: "180" | "195", supply: number): number => {
    const rows = repriceIntervals(data, supply, holidays, options);
    const alt = rows.find((r) => r.plan === plan)!;
    const ctrl = rows.find((r) => r.plan === "194")!;
    return alt.energyUsd - ctrl.energyUsd;
  };

  const plans = {} as Record<"180" | "195", PlanSensitivity>;
  for (const plan of ["180", "195"] as const) {
    const d0 = diffAt(plan, 0);
    const d1 = diffAt(plan, 1);
    const slope = d1 - d0;
    const breakEven = slope === 0 ? null : -d0 / slope;
    const bySupply = supplyGrid.map((supply) => {
      const rows = repriceIntervals(data, supply, holidays, options);
      const alt = rows.find((r) => r.plan === plan)!;
      const ctrl = rows.find((r) => r.plan === "194")!;
      const monthlyDiff = alt.monthlyEnergyUsd.map((v, idx) => v - (ctrl.monthlyEnergyUsd[idx] ?? 0));
      return {
        supplyUsdPerKwh: supply,
        annualControlUsd: ctrl.energyUsd,
        annualAlternativeUsd: alt.energyUsd,
        annualDifferentialUsd: alt.energyUsd - ctrl.energyUsd,
        monthsAlternativeWins: monthlyDiff.filter((d) => d < 0).length,
        monthsAlternativeLoses: monthlyDiff.filter((d) => d > 0).length,
        monthlyDifferentialUsd: monthlyDiff,
      };
    });
    const minS = supplyGrid[0]!;
    const maxS = supplyGrid[supplyGrid.length - 1]!;
    plans[plan] = {
      label: "eligibility-dependent",
      bySupply,
      breakEvenSupplyUsdPerKwh: breakEven,
      breakEvenInDocumentedRange: breakEven !== null && breakEven >= minS && breakEven <= maxS,
      crossingDirection:
        breakEven === null ? null : slope < 0 ? "alternative_wins_above" : "alternative_wins_below",
      tariffVersion: schedule.version,
      source: schedule.source,
      sourceDate: schedule.effective_from,
    };
  }
  return {
    control: "194",
    tariffVersion: schedule.version,
    sourceDate: schedule.effective_from,
    source: schedule.source,
    plans,
  };
}

/**
 * Published-rate approximation mirroring src/wattwise/rates.py Rate180.
 * Do not substitute for the versioned 2026.1 replay schedule.
 */
export class PublishedRate180 {
  readonly name = "Rate 180 (flat, published approx)";
  readonly supplyRate: number;

  constructor(supplyRate: number = PUBLISHED_DEFAULT_SUPPLY_RATE) {
    this.supplyRate = assertNonNegativeFinite("supplyRate", supplyRate);
  }

  deliveryRate(monthlyKwh: number, summer: boolean): number {
    assertNonNegativeFinite("monthlyKwh", monthlyKwh);
    if (summer) {
      return monthlyKwh <= 250 ? 0.1021 : 0.1294;
    }
    return 0.1021;
  }

  energyCharge(monthlyKwh: number, summer: boolean): number {
    assertNonNegativeFinite("monthlyKwh", monthlyKwh);
    const low = Math.min(monthlyKwh, 250);
    const high = Math.max(monthlyKwh - 250, 0);
    const delivery = summer ? low * 0.1021 + high * 0.1294 : monthlyKwh * 0.1021;
    return delivery + monthlyKwh * this.supplyRate;
  }

  fixedCharge(days: number): number {
    assertNonNegativeFinite("days", days);
    return Math.trunc(days) * PUBLISHED_DAILY_SERVICE_CHARGE;
  }
}

/**
 * Published-rate approximation mirroring src/wattwise/rates.py Rate194.
 * Do not substitute for the versioned 2026.1 replay schedule.
 */
export class PublishedRate194 {
  readonly name = "Rate 194 (time-of-day, published approx)";
  readonly supplyRate: number;
  private readonly holidays?: ReadonlySet<string>;

  private static readonly DELIVERY: Record<string, number> = {
    "true:true": 0.2127,
    "true:false": 0.1049,
    "false:true": 0.1809,
    "false:false": 0.0891,
  };

  private static readonly SUPPLY_MULT: Record<string, number> = {
    "true:true": 1.9465,
    "true:false": 0.83,
    "false:true": 2.1036,
    "false:false": 0.83,
  };

  constructor(supplyRate: number = PUBLISHED_DEFAULT_SUPPLY_RATE, holidays?: readonly string[]) {
    this.supplyRate = assertNonNegativeFinite("supplyRate", supplyRate);
    this.holidays = holidays ? new Set(holidays) : undefined;
  }

  energyCharge(kwh: number, ts: string, options?: TimestampOptions): number {
    assertNonNegativeFinite("kwh", kwh);
    validateTimestamp(ts, options);
    const month = Number(ts.slice(5, 7));
    const summer = isSummerMonth(month);
    const peak = isPeakHour(ts, this.holidays, options);
    const key = `${summer}:${peak}`;
    const delivery = PublishedRate194.DELIVERY[key]!;
    const supply = PublishedRate194.SUPPLY_MULT[key]! * this.supplyRate;
    return kwh * (delivery + supply);
  }

  marginalPrice(ts: string, options?: TimestampOptions): number {
    return this.energyCharge(1.0, ts, options);
  }

  fixedCharge(days: number): number {
    assertNonNegativeFinite("days", days);
    return Math.trunc(days) * PUBLISHED_DAILY_SERVICE_CHARGE;
  }
}
