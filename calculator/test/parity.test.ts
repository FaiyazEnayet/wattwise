import test from "node:test";
import * as assert from "node:assert/strict";
import * as fs from "node:fs";
import * as path from "node:path";
import {
  federalHolidays,
  loadDefaultTariffSchedule,
  loadDetailedBills,
  PublishedRate180,
  PublishedRate194,
  reconcileCsvBillLines,
  reconcilePerKwhRates,
  replayPriceUsdPerKwh,
  repriceIntervals,
  scheduleVersion,
  supplySensitivity,
  validateTimestamp,
} from "../src/index";
import type { IntervalSeries, TodPlanId } from "../src/types";

const repoRoot = path.resolve(__dirname, "../../..");
const golden = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "tests/fixtures/tariff_golden.json"), "utf8"),
) as {
  supply_usd_per_kwh: string;
  fixtures: Array<{
    id: string;
    timestamp: string;
    plan: TodPlanId;
    kwh: string;
    supply_usd_per_kwh: string;
    expected_price_usd_per_kwh: string;
    expected_cost_usd: string;
  }>;
  invalid_timestamps: Array<{ timestamp: string }>;
  tier_crossing_bill_180: {
    intervals: Array<{ timestamp: string; kwh: string }>;
    expected_energy_usd: string;
  };
};

const analysis = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "demo/analysis.json"), "utf8"),
) as {
  intervals: IntervalSeries;
  holidays: string[];
  tariffs: Array<{ plan: string; subtotal_usd: number }>;
};

const close = (a: number, b: number, eps = 1e-7): void => {
  assert.ok(Math.abs(a - b) < eps, `Expected ${a} to be within ${eps} of ${b} (diff ${Math.abs(a - b)})`);
};

test("replay tariff kernel matches all pinned golden vectors", () => {
  const schedule = loadDefaultTariffSchedule();
  assert.ok(golden.fixtures.length >= 24);
  for (const f of golden.fixtures) {
    const price = replayPriceUsdPerKwh(
      f.timestamp,
      f.plan,
      Number(f.supply_usd_per_kwh),
      analysis.holidays,
      undefined,
      schedule,
    );
    close(price, Number(f.expected_price_usd_per_kwh), 1e-9);
    close(price * Number(f.kwh), Number(f.expected_cost_usd), 1e-7);
  }
});

test("invalid and DST-ambiguous local timestamps are rejected", () => {
  for (const bad of golden.invalid_timestamps) {
    assert.throws(() => validateTimestamp(bad.timestamp));
    assert.throws(() =>
      replayPriceUsdPerKwh(bad.timestamp, "194", 0.139822, analysis.holidays),
    );
  }
  assert.throws(() => validateTimestamp("2026-03-08T02:30"), /nonexistent/i);
  assert.throws(() => validateTimestamp("2026-11-01T01:30"), /ambiguous/i);
});

test("schedule version reports null before effective_from", () => {
  assert.equal(scheduleVersion("2026-01-01T00:00"), "2026.1");
  assert.equal(scheduleVersion("2026-12-31T23:45"), "2026.1");
  assert.equal(scheduleVersion("2025-12-31T16:00"), null);
});

test("summer tier crossing splits interval cost on Rate 180", () => {
  const bill = golden.tier_crossing_bill_180;
  const data: IntervalSeries = {
    timestamps: bill.intervals.map((r) => r.timestamp),
    kwh: bill.intervals.map((r) => Number(r.kwh)),
  };
  const rows = repriceIntervals(data, Number(golden.supply_usd_per_kwh), analysis.holidays);
  const plan180 = rows.find((r) => r.plan === "180")!;
  close(plan180.energyUsd, Number(bill.expected_energy_usd), 0.01);
});

test("TypeScript full-year tariff replay matches demo/analysis.json", () => {
  const rows = repriceIntervals(analysis.intervals, 0.139822, analysis.holidays, {
    allowUnresolvedDst: true,
  });
  for (const r of rows) {
    const expected = analysis.tariffs.find((t) => t.plan === r.plan)!.subtotal_usd;
    close(r.totalUsd, expected, 1e-6);
  }
});

test("supply sensitivity matches Python break-even and annual differentials", () => {
  const grid = [
    0.10995316159250586,
    0.12275806451612903,
    0.1392,
    0.139822,
    0.16543478260869565,
    0.17940928270042195,
  ];
  const s = supplySensitivity(analysis.intervals, grid, analysis.holidays, {
    allowUnresolvedDst: true,
  });
  const base195 = s.plans["195"].bySupply.find((r) => r.supplyUsdPerKwh === 0.139822)!;
  const base180 = s.plans["180"].bySupply.find((r) => r.supplyUsdPerKwh === 0.139822)!;
  close(base195.annualDifferentialUsd, -12.712874466587891, 1e-6);
  close(base180.annualDifferentialUsd, 4.448563196090049, 1e-6);
  assert.equal(base195.monthsAlternativeWins, 8);
  assert.equal(base180.monthsAlternativeWins, 6);
  close(s.plans["195"].breakEvenSupplyUsdPerKwh!, -2.5666837834146348, 1e-6);
  close(s.plans["180"].breakEvenSupplyUsdPerKwh!, 0.06942397956563615, 1e-6);
});

test("13-bill reconciliation preserves exact $0.005136 vs $0.004927 rounding difference", () => {
  const bills = loadDetailedBills();
  assert.equal(bills.length, 13);

  const csvSummary = reconcileCsvBillLines(bills);
  close(csvSummary.maxAbsErrorUsd, 0.005136, 1e-6);

  const rateSummary = reconcilePerKwhRates(bills);
  close(rateSummary.maxAbsErrorUsd, 0.004927, 1e-6);
  assert.equal(rateSummary.worstBillDate, "2026-04-06");
});

test("federalHolidays(2026) and published Rate180/Rate194 match rates.py", () => {
  assert.deepEqual(federalHolidays(2026), [
    "2026-01-01",
    "2026-01-19",
    "2026-02-16",
    "2026-05-25",
    "2026-06-19",
    "2026-07-03",
    "2026-09-07",
    "2026-10-12",
    "2026-11-11",
    "2026-11-26",
    "2026-12-25",
  ]);
  const r180 = new PublishedRate180();
  close(r180.energyCharge(300, true), 250 * 0.1021 + 50 * 0.1294 + 300 * 0.1392, 1e-9);
  const r194 = new PublishedRate194();
  close(r194.marginalPrice("2026-07-15T16:00"), 0.2127 + 1.9465 * 0.1392, 1e-9);
  close(r194.marginalPrice("2026-07-03T16:00"), 0.1049 + 0.83 * 0.1392, 1e-9);
});
