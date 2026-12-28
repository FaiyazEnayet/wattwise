import test from "node:test";
import * as assert from "node:assert/strict";
import {
  aggregateDaily,
  assertSamePolicy,
  calculateInformationValue,
  checkFixedCadenceCoverage,
  compareTariffTotals,
  flatPolicy,
  parseIntervalCsv,
  renderBatteryDispatchSvg,
  renderComparisonBarsSvg,
  renderHourlyPriceSvg,
  shapleyBillAttribution,
  TariffPolicy,
  TariffPolicyMismatchError,
} from "../src/index";

const close = (a: number, b: number, eps = 1e-7): void => {
  assert.ok(Math.abs(a - b) < eps, `Expected ${a} close to ${b}`);
};

test("TariffPolicy fingerprint guards against mismatched policies", () => {
  const p1 = new TariffPolicy("plan-a", [0.2, 0.4], 1.0);
  const p2 = new TariffPolicy("plan-a", [0.2, 0.5], 1.0);
  const p3 = new TariffPolicy("plan-a", [0.2, 0.4], 1.0);
  assert.equal(p1.fingerprint, p3.fingerprint);
  assert.notEqual(p1.fingerprint, p2.fingerprint);
  assert.doesNotThrow(() => assertSamePolicy(p1, p3.identity()));
  assert.throws(() => assertSamePolicy(p1, p2), TariffPolicyMismatchError);

  const flat = flatPolicy("flat-20c", 0.2, 2, 1.0);
  close(flat.costUsd([1, 2]), 0.6);
  close(flat.incrementalCostUsd([3, 3], [1, 1]), 0.4);
});

test("Shapley attribution reconciles exactly to total bill change", () => {
  const a = {
    kwh: 290,
    peakKwh: 38,
    peakPrice: 0.529774,
    offpeakPrice: 0.226078,
    basicUsd: 16.24,
    mfcUsd: 0.51,
    derUsd: 1.74,
    otherTaxesUsd: 6.72,
  };
  const b = {
    kwh: 364,
    peakKwh: 40,
    peakPrice: 0.5178,
    offpeakPrice: 0.235164,
    basicUsd: 16.8,
    mfcUsd: 0.64,
    derUsd: 2.19,
    otherTaxesUsd: 8.25,
  };
  const res = shapleyBillAttribution(a, b);
  const sumVals = res.values.reduce((x, y) => x + y, 0);
  close(sumVals, res.deltaUsd, 1e-8);
});

test("EVPI is positive only when perfect information flips the optimal choice", () => {
  const noFlip = calculateInformationValue(0, 200, 0.5, 0.25, 50, 1, 0);
  close(noFlip.expectedNpvUsd, -25);
  close(noFlip.evpiUsd, 0);

  const flip = calculateInformationValue(0, 400, 0.5, 0.25, 50, 1, 0);
  close(flip.expectedNpvUsd, 0);
  close(flip.evpiUsd, 25);

  assert.throws(() => calculateInformationValue(500, 400, 0.5, 0.25, 50, 1, 0));
});

test("compareTariffTotals enforces exact reproduction guard", () => {
  const periods = [
    {
      periodStart: "2026-07-01",
      periodEnd: "2026-08-01",
      days: 31,
      billedUsd: 100.0,
      costsByTariff: { "Rate 194": 100.004, "Rate 195": 95.0 },
      energyByTariff: { "Rate 194": 82.644, "Rate 195": 77.64 },
      fixedByTariff: { "Rate 194": 17.36, "Rate 195": 17.36 },
    },
    {
      periodStart: "2026-08-01",
      periodEnd: "2026-09-01",
      days: 31,
      billedUsd: 120.0,
      costsByTariff: { "Rate 194": 120.003, "Rate 195": 112.0 },
      energyByTariff: { "Rate 194": 102.643, "Rate 195": 94.64 },
      fixedByTariff: { "Rate 194": 17.36, "Rate 195": 17.36 },
    },
  ];
  const pass = compareTariffTotals(periods, ["Rate 194", "Rate 195"], "Rate 194", 0.01);
  assert.equal(pass.guard.status, "passed");
  assert.equal(pass.recommendation, "Rate 195");
  assert.equal(pass.leaveOnePeriodOut?.winnerUnchanged, 2);

  const fail = compareTariffTotals(periods, ["Rate 194", "Rate 195"], "Rate 194", 0.001);
  assert.equal(fail.guard.status, "failed");
  assert.equal(fail.recommendation, null);
});

test("CSV parser rejects duplicates/negatives and aggregates daily usage", () => {
  const csv = [
    "timestamp,kwh",
    "2026-07-15T14:00,0.5",
    "2026-07-15T15:00,1.2",
    "2026-07-15T16:00,1.3",
  ].join("\n");
  const parsed = parseIntervalCsv(csv);
  assert.equal(parsed.timestamps.length, 3);
  const daily = aggregateDaily(parsed);
  assert.equal(daily.length, 1);
  close(daily[0]!.kwh, 3.0);
  assert.equal(daily[0]!.peakSlotCount, 2);
  assert.equal(checkFixedCadenceCoverage(parsed.timestamps, 3).complete, true);

  assert.throws(() => parseIntervalCsv("timestamp,kwh\n2026-07-15T14:00,-0.2"));
  assert.throws(() =>
    parseIntervalCsv("timestamp,kwh\n2026-07-15T14:00,0.5\n2026-07-15T14:00,0.6"),
  );
});

test("SVG chart generators output valid SVG markup", () => {
  const priceSvg = renderHourlyPriceSvg(new Array<number>(24).fill(0.25));
  assert.ok(priceSvg.startsWith("<svg"));
  assert.ok(priceSvg.includes("</svg>"));

  const barsSvg = renderComparisonBarsSvg([
    { label: "Rate 194", valueUsd: 120.5 },
    { label: "Rate 195", valueUsd: 107.79, highlight: true },
  ]);
  assert.ok(barsSvg.includes("Rate 195"));

  const dispatchSvg = renderBatteryDispatchSvg([
    {
      index: 0,
      priceUsdPerKwh: 0.2,
      baseLoadKwh: 1.0,
      chargeKwh: 2.0,
      dischargeKwh: 0,
      netGridKwh: 3.0,
      socKwh: 3.0,
      socFraction: 0.3,
      baselineCostUsd: 0.2,
      adjustedCostUsd: 0.6,
    },
  ]);
  assert.ok(dispatchSvg.startsWith("<svg"));
});
