import test from "node:test";
import * as assert from "node:assert/strict";
import * as fs from "node:fs";
import * as path from "node:path";
import {
  DEFAULT_HOUSEHOLD_APPLIANCES,
  estimateBatterySchedule,
  federalHolidays,
  planMultiApplianceDay,
  replayPriceUsdPerKwh,
  runSolarBatteryPreset,
  scheduleFlexibleTask,
  simulateLoadShift,
  sweepBatterySizes,
} from "../src/index";
import type { IntervalSeries } from "../src/types";

const repoRoot = path.resolve(__dirname, "../../..");
const analysis = JSON.parse(
  fs.readFileSync(path.join(repoRoot, "demo/analysis.json"), "utf8"),
) as {
  intervals: IntervalSeries;
  holidays: string[];
  bills: Array<{
    period_start: string;
    period_end: string;
    peak_price: number;
    offpeak_price: number;
    mfc_rate: number;
    der_rate: number;
    shift_ceiling: number;
  }>;
};

const close = (a: number, b: number, eps = 1e-6): void => {
  assert.ok(Math.abs(a - b) < eps, `Expected ${a} close to ${b} (diff ${Math.abs(a - b)})`);
};

test("battery schedule conserves energy, obeys SoC bounds, and suppresses unprofitable cycles", () => {
  const holidays = federalHolidays(2026);
  const prices = Array.from({ length: 24 }, (_, h) =>
    replayPriceUsdPerKwh(`2026-07-15T${String(h).padStart(2, "0")}:00`, "194", 0.139822, holidays),
  );
  const load = Array.from({ length: 24 }, (_, h) => (h >= 15 && h < 20 ? 2.5 : 0.6));

  const res = estimateBatterySchedule(
    prices,
    {
      capacityKwh: 13.5,
      maxChargeKw: 5.0,
      maxDischargeKw: 5.0,
      roundTripEfficiency: 0.9,
      minSocFraction: 0.1,
      maxSocFraction: 1.0,
      initialSocFraction: 0.1,
      degradationUsdPerKwh: 0.02,
      allowGridExport: false,
    },
    1.0,
    load,
  );

  assert.ok(res.totalChargedKwh > 0);
  close(res.totalDischargedKwh, res.totalChargedKwh * 0.9, 1e-7);
  assert.ok(res.netSavingsUsd > 0);
  for (const s of res.slots) {
    assert.ok(s.socFraction >= 0.1 - 1e-9 && s.socFraction <= 1.0 + 1e-9);
    assert.ok(s.dischargeKwh <= s.baseLoadKwh + 1e-9);
    assert.ok(s.chargeKwh <= 5.0 + 1e-9);
    assert.ok(s.dischargeKwh <= 5.0 + 1e-9);
  }

  // Flat prices produce zero charge/discharge
  const flat = estimateBatterySchedule(
    new Array<number>(24).fill(0.25),
    {
      capacityKwh: 10,
      maxChargeKw: 4,
      maxDischargeKw: 4,
      roundTripEfficiency: 0.9,
      degradationUsdPerKwh: 0.01,
    },
    1.0,
    load,
  );
  assert.equal(flat.totalChargedKwh, 0);
  assert.equal(flat.netSavingsUsd, 0);
});

test("high degradation hurdle prevents cycling", () => {
  const prices = [0.2, 0.2, 0.2, 0.35, 0.35, 0.2];
  const res = estimateBatterySchedule(
    prices,
    {
      capacityKwh: 10,
      maxChargeKw: 5,
      maxDischargeKw: 5,
      roundTripEfficiency: 0.9,
      degradationUsdPerKwh: 0.5,
      allowGridExport: true,
    },
    1.0,
  );
  assert.equal(res.totalChargedKwh, 0);
  assert.equal(res.netSavingsUsd, 0);
});

test("simulateLoadShift conserves energy and respects historical peak ceiling", () => {
  const bill = analysis.bills.at(-1)!;
  const iv = analysis.intervals;
  const segTs: string[] = [];
  const segKwh: number[] = [];
  for (let i = 0; i < iv.timestamps.length; i++) {
    const ts = iv.timestamps[i]!;
    if (ts >= bill.period_start && ts < bill.period_end) {
      segTs.push(ts);
      segKwh.push(iv.kwh[i]!);
    }
  }
  const zero = simulateLoadShift(
    segTs,
    segKwh,
    bill.peak_price,
    bill.offpeak_price,
    bill.mfc_rate,
    bill.der_rate,
    0,
    0,
    4,
    analysis.holidays,
    { allowUnresolvedDst: true },
  );
  close(zero.totalSavingsUsd, 0);

  const full = simulateLoadShift(
    segTs,
    segKwh,
    bill.peak_price,
    bill.offpeak_price,
    bill.mfc_rate,
    bill.der_rate,
    1,
    0,
    100,
    analysis.holidays,
    { allowUnresolvedDst: true },
  );
  close(full.totalSavingsUsd, bill.shift_ceiling, 1e-6);
});

test("scheduleFlexibleTask matches dashboard_ui/decisions.js schedule()", () => {
  const r = scheduleFlexibleTask("2026-10-20", 1, 1.5, 15, 24, 0.139822, analysis.holidays);
  assert.equal(r.bestSlot, 19 * 4);
  assert.equal(r.bestStartTime, "19:00");
  close(r.energyKwh, 1.5);
  assert.ok(r.savingsUsd > 0);
  assert.throws(() => scheduleFlexibleTask("2026-10-20", 1, 5, 15, 19, 0.1, analysis.holidays));
});

test("multi-appliance day planner respects household cap and reduces cost", () => {
  const res = planMultiApplianceDay(
    "2026-07-15",
    "194",
    0.139822,
    DEFAULT_HOUSEHOLD_APPLIANCES,
    new Array<number>(24).fill(1.0),
    12.0,
  );
  assert.ok(res.peakKwAfter <= 12.0 + 1e-9);
  assert.ok(res.totalSavingsUsd > 0);
  assert.equal(res.runs.length, DEFAULT_HOUSEHOLD_APPLIANCES.length);
});

test("solar + battery preset and sweep return consistent nonnegative metrics", () => {
  const load = Array.from({ length: 24 }, (_, h) => (h >= 15 && h < 21 ? 1.8 : 0.7));
  const preset = runSolarBatteryPreset(
    "2026-07-15",
    "194",
    0.139822,
    load,
    { systemKw: 6.0, cloudFactor: 0.9 },
    {
      capacityKwh: 13.5,
      maxChargeKw: 5.0,
      maxDischargeKw: 5.0,
      roundTripEfficiency: 0.9,
      degradationUsdPerKwh: 0.02,
      allowGridExport: false,
    },
  );
  assert.ok(preset.solarGenKwh > 0);
  assert.ok(preset.solarOnlyBillUsd <= preset.baselineBillUsd);
  assert.ok(preset.solarPlusBatteryBillUsd <= preset.solarOnlyBillUsd);

  const prices = Array.from({ length: 24 }, (_, h) =>
    replayPriceUsdPerKwh(`2026-07-15T${String(h).padStart(2, "0")}:00`, "194", 0.139822),
  );
  const sweep = sweepBatterySizes(prices, load, [5, 10], [0.85, 0.95]);
  assert.equal(sweep.length, 4);
  for (const row of sweep) {
    assert.ok(row.netSavingsUsd >= -1e-9);
  }
});
