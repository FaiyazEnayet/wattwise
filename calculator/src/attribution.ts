import { assertNonNegativeFinite } from "./tariff";

export interface ShapleyBillInput {
  kwh: number;
  peakKwh: number;
  peakPrice: number;
  offpeakPrice: number;
  basicUsd: number;
  mfcUsd: number;
  derUsd: number;
  otherTaxesUsd: number;
}

export interface ShapleyAttributionResult {
  keys: readonly [
    "Usage volume",
    "Peak timing",
    "Energy rates",
    "Service and other items",
  ];
  values: readonly [number, number, number, number];
  totalBeforeUsd: number;
  totalAfterUsd: number;
  deltaUsd: number;
}

function billValue(
  s: readonly [number, number, number, number],
  a: ShapleyBillInput,
  b: ShapleyBillInput,
): number {
  const q = (s[0] ? b : a).kwh;
  const t = s[1] ? b : a;
  const r = s[2] ? b : a;
  const f = s[3] ? b : a;
  const peakShare = t.kwh === 0 ? 0 : t.peakKwh / t.kwh;
  const energy = q * (peakShare * r.peakPrice + (1 - peakShare) * r.offpeakPrice);
  return energy + f.basicUsd + f.mfcUsd + f.derUsd + f.otherTaxesUsd;
}

/**
 * Exact 4-factor Shapley attribution of a bill change from period A to B.
 * Mirrors dashboard_ui/decisions.js shapley().
 */
export function shapleyBillAttribution(
  a: ShapleyBillInput,
  b: ShapleyBillInput,
): ShapleyAttributionResult {
  const keys = [
    "Usage volume",
    "Peak timing",
    "Energy rates",
    "Service and other items",
  ] as const;
  const totals: [number, number, number, number] = [0, 0, 0, 0];

  const visit = (prefix: number[], remaining: number[]): void => {
    if (remaining.length === 0) {
      const state: [number, number, number, number] = [0, 0, 0, 0];
      let previous = billValue(state, a, b);
      for (const idx of prefix) {
        state[idx as 0 | 1 | 2 | 3] = 1;
        const current = billValue(state, a, b);
        totals[idx as 0 | 1 | 2 | 3] += (current - previous) / 24;
        previous = current;
      }
      return;
    }
    for (let i = 0; i < remaining.length; i++) {
      const next = remaining[i]!;
      const rest = remaining.filter((_, j) => j !== i);
      visit([...prefix, next], rest);
    }
  };

  visit([], [0, 1, 2, 3]);
  const totalBeforeUsd = billValue([0, 0, 0, 0], a, b);
  const totalAfterUsd = billValue([1, 1, 1, 1], a, b);
  return {
    keys,
    values: totals,
    totalBeforeUsd,
    totalAfterUsd,
    deltaUsd: totalAfterUsd - totalBeforeUsd,
  };
}

export interface EvpiResult {
  lowNpvUsd: number;
  highNpvUsd: number;
  expectedNpvUsd: number;
  bestNowUsd: number;
  perfectInfoUsd: number;
  evpiUsd: number;
  annuityFactor: number;
  breakEvenProbHigh: number | null;
  action: "Intervention" | "No purchase";
}

/**
 * Expected Value of Perfect Information (EVPI) for a two-outcome energy
 * investment (e.g. battery, smart thermostat, insulation upgrade).
 * Mirrors dashboard_ui/decisions.js informationValue().
 */
export function calculateInformationValue(
  lowKwhPerYear: number,
  highKwhPerYear: number,
  pHigh: number,
  priceUsdPerKwh: number,
  upfrontCostUsd: number,
  years: number,
  discountRate = 0.04,
): EvpiResult {
  assertNonNegativeFinite("lowKwhPerYear", lowKwhPerYear);
  assertNonNegativeFinite("highKwhPerYear", highKwhPerYear);
  assertNonNegativeFinite("priceUsdPerKwh", priceUsdPerKwh);
  assertNonNegativeFinite("upfrontCostUsd", upfrontCostUsd);
  assertNonNegativeFinite("years", years);
  assertNonNegativeFinite("discountRate", discountRate);

  if (highKwhPerYear < lowKwhPerYear) {
    throw new RangeError("highKwhPerYear must be at least lowKwhPerYear");
  }
  if (!Number.isFinite(pHigh) || pHigh < 0 || pHigh > 1) {
    throw new RangeError("pHigh must be between 0 and 1");
  }
  if (years <= 0) {
    throw new RangeError("years must be positive");
  }

  const annuity =
    discountRate === 0 ? years : (1 - Math.pow(1 + discountRate, -years)) / discountRate;
  const low = lowKwhPerYear * priceUsdPerKwh * annuity - upfrontCostUsd;
  const high = highKwhPerYear * priceUsdPerKwh * annuity - upfrontCostUsd;
  const expected = (1 - pHigh) * low + pHigh * high;
  const bestNow = Math.max(0, expected);
  const perfect = (1 - pHigh) * Math.max(0, low) + pHigh * Math.max(0, high);

  return {
    lowNpvUsd: low,
    highNpvUsd: high,
    expectedNpvUsd: expected,
    bestNowUsd: bestNow,
    perfectInfoUsd: perfect,
    evpiUsd: Math.max(0, perfect - bestNow),
    annuityFactor: annuity,
    breakEvenProbHigh: high === low ? null : -low / (high - low),
    action: expected > 0 ? "Intervention" : "No purchase",
  };
}
