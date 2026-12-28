import * as fs from "node:fs";
import * as path from "node:path";
import type {
  BillReconciliationRow,
  BillReconciliationSummary,
  DetailedBillRow,
  GuardStatus,
  PeriodTariffInput,
} from "./types";
import { assertNonNegativeFinite } from "./tariff";

const NUMERIC_BILL_FIELDS: ReadonlyArray<keyof DetailedBillRow> = [
  "days",
  "kwh",
  "peak_kwh",
  "offpeak_kwh",
  "basic_daily_rate",
  "basic_usd",
  "mfc_rate",
  "mfc_usd",
  "del_peak_rate",
  "del_offpeak_rate",
  "sup_peak_rate",
  "sup_offpeak_rate",
  "delivery_usd",
  "supply_usd",
  "der_rate",
  "der_usd",
  "other_taxes_usd",
  "taxes_usd",
  "bill_usd",
];

export function loadDefaultDetailedBillsPath(): string {
  const candidates = [
    path.resolve(__dirname, "../../../demo/pseg_rates_detailed.csv"),
    path.resolve(__dirname, "../../demo/pseg_rates_detailed.csv"),
    path.resolve(process.cwd(), "demo/pseg_rates_detailed.csv"),
    path.resolve(process.cwd(), "../demo/pseg_rates_detailed.csv"),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error("Could not locate demo/pseg_rates_detailed.csv");
}

export function parseDetailedBillsCsv(csvText: string): DetailedBillRow[] {
  const lines = csvText
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);
  if (lines.length < 2) {
    throw new Error("Detailed bills CSV must contain a header and at least one row");
  }
  const headers = lines[0]!.split(",").map((h) => h.trim());
  const rows: DetailedBillRow[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i]!.split(",").map((c) => c.trim());
    if (cells.length !== headers.length) {
      throw new Error(`Row ${i + 1} has ${cells.length} columns, expected ${headers.length}`);
    }
    const record: Record<string, string | number> = {};
    for (let j = 0; j < headers.length; j++) {
      const key = headers[j]!;
      const value = cells[j]!;
      if (NUMERIC_BILL_FIELDS.includes(key as keyof DetailedBillRow)) {
        const num = Number(value);
        if (!Number.isFinite(num)) {
          throw new Error(`Invalid numeric value for ${key} on row ${i + 1}: ${value}`);
        }
        record[key] = num;
      } else {
        record[key] = value;
      }
    }
    rows.push(record as unknown as DetailedBillRow);
  }
  return rows;
}

export function loadDetailedBills(filePath?: string): DetailedBillRow[] {
  const target = filePath ?? loadDefaultDetailedBillsPath();
  return parseDetailedBillsCsv(fs.readFileSync(target, "utf8"));
}

/**
 * Reconciles detailed bills using the CSV rounded dollar lines
 * (basic_usd, mfc_usd, der_usd, other_taxes_usd), matching
 * decision_analysis.py reconcile_bills (max unrounded error ~$0.005136 over 13 bills).
 */
export function reconcileCsvBillLines(bills: readonly DetailedBillRow[]): BillReconciliationSummary {
  if (!bills.length) {
    throw new Error("At least one bill is required");
  }
  const rows: BillReconciliationRow[] = bills.map((row) => {
    const peakPrice = row.del_peak_rate + row.sup_peak_rate;
    const offpeakPrice = row.del_offpeak_rate + row.sup_offpeak_rate;
    const energy = row.peak_kwh * peakPrice + row.offpeak_kwh * offpeakPrice;
    const reconstructedUsd = energy + row.basic_usd + row.mfc_usd + row.der_usd + row.other_taxes_usd;
    return {
      billDate: row.bill_date,
      period: `${row.period_start} to ${row.period_end}`,
      actualUsd: row.bill_usd,
      reconstructedUsd,
      errorUsd: reconstructedUsd - row.bill_usd,
    };
  });

  let worst = rows[0]!;
  for (const r of rows) {
    if (Math.abs(r.errorUsd) > Math.abs(worst.errorUsd)) {
      worst = r;
    }
  }
  return {
    method: "csv_rounded_lines",
    billCount: rows.length,
    maxAbsErrorUsd: Math.abs(worst.errorUsd),
    worstBillDate: worst.billDate,
    rows,
  };
}

/**
 * Recomputes a single bill for arbitrary peak/off-peak usage at a stored
 * period's rates, scaling MFC and DER from per-kWh rates and taxes at
 * the period's observed pre-tax share. Matches Rate194History.bill_for
 * in src/wattwise/rates.py (max unrounded error ~$0.004927 over 13 bills).
 */
export function recomputeBillForPeriod(
  period: DetailedBillRow,
  peakKwh: number,
  offpeakKwh: number,
): number {
  assertNonNegativeFinite("peakKwh", peakKwh);
  assertNonNegativeFinite("offpeakKwh", offpeakKwh);
  const subtotal = (peak: number, offpeak: number): number => {
    const total = peak + offpeak;
    const energy =
      peak * (period.del_peak_rate + period.sup_peak_rate) +
      offpeak * (period.del_offpeak_rate + period.sup_offpeak_rate);
    return period.basic_usd + period.mfc_rate * total + energy + period.der_rate * total;
  };
  const anchorSubtotal = subtotal(period.peak_kwh, period.offpeak_kwh);
  const taxRatio = period.other_taxes_usd / anchorSubtotal;
  return subtotal(peakKwh, offpeakKwh) * (1.0 + taxRatio);
}

export function reconcilePerKwhRates(bills: readonly DetailedBillRow[]): BillReconciliationSummary {
  if (!bills.length) {
    throw new Error("At least one bill is required");
  }
  const sorted = [...bills].sort((a, b) => a.bill_date.localeCompare(b.bill_date));
  const rows: BillReconciliationRow[] = sorted.map((row) => {
    const reconstructedUsd = recomputeBillForPeriod(row, row.peak_kwh, row.offpeak_kwh);
    return {
      billDate: row.bill_date,
      period: `${row.period_start} to ${row.period_end}`,
      actualUsd: row.bill_usd,
      reconstructedUsd,
      errorUsd: reconstructedUsd - row.bill_usd,
    };
  });

  let worst = rows[0]!;
  for (const r of rows) {
    if (Math.abs(r.errorUsd) > Math.abs(worst.errorUsd)) {
      worst = r;
    }
  }
  return {
    method: "per_kwh_rates",
    billCount: rows.length,
    maxAbsErrorUsd: Math.abs(worst.errorUsd),
    worstBillDate: worst.billDate,
    rows,
  };
}

export interface TariffComparisonRow {
  name: string;
  isCurrent: boolean;
  totalUsd: number;
  energyUsd: number;
  fixedUsd: number;
  usdPerDay: number;
  savingsVsCurrentUsd: number;
  savingsVsCurrentPct: number | null;
  periodWins: number;
  meanPeriodRegretUsd: number;
  worstPeriodRegretUsd: number;
  breakEvenEnergyPriceScaleVsCurrent: number | null;
  breakEvenUsageScaleVsCurrent: number | null;
}

export interface TariffComparisonReport {
  currentTariff: string;
  scoredPeriods: number;
  scoredDays: number;
  guard: {
    status: GuardStatus;
    toleranceUsd: number;
    periodsChecked: number;
    maxAbsErrorUsd: number | null;
    meanSignedErrorUsd: number | null;
  };
  tariffs: TariffComparisonRow[];
  cheapestTotal: string;
  minimaxRegretTariff: string;
  leaveOnePeriodOut: {
    windows: number;
    winnerUnchanged: number;
  } | null;
  recommendation: string | null;
  verdict: string;
}

function priceBreakEven(currentTotal: number, candidateEnergy: number, candidateFixed: number): number | null {
  if (candidateEnergy === 0) {
    return null;
  }
  const scale = (currentTotal - candidateFixed) / candidateEnergy;
  return scale >= 0 ? scale : null;
}

function usageBreakEven(
  currentEnergy: number,
  currentFixed: number,
  candidateEnergy: number,
  candidateFixed: number,
): number | null {
  const denom = currentEnergy - candidateEnergy;
  if (denom === 0) {
    return null;
  }
  const scale = (candidateFixed - currentFixed) / denom;
  return scale >= 0 ? scale : null;
}

/**
 * Compares tariff totals across scored billing periods with the exact
 * reproduction guard, regret, minimax regret, LOO stability, and break-even
 * scales matching src/wattwise/tariff_choice.py.
 */
export function compareTariffTotals(
  periods: readonly PeriodTariffInput[],
  tariffNames: readonly string[],
  currentTariff: string,
  toleranceUsd = 0.01,
): TariffComparisonReport {
  if (periods.length === 0) {
    throw new Error("At least one scored period is required");
  }
  if (tariffNames.length < 2) {
    throw new Error("Tariff comparison requires at least two tariffs");
  }
  if (!tariffNames.includes(currentTariff)) {
    throw new Error(`currentTariff ${currentTariff} is not in tariffNames`);
  }
  assertNonNegativeFinite("toleranceUsd", toleranceUsd);

  const scoredDays = periods.reduce((acc, p) => acc + p.days, 0);
  if (scoredDays <= 0) {
    throw new Error("Total scored days must be positive");
  }

  const guardErrors: number[] = [];
  for (const p of periods) {
    if (p.billedUsd !== undefined && p.billedUsd !== null) {
      const recon = p.costsByTariff[currentTariff];
      if (recon === undefined) {
        throw new Error(`Missing cost for ${currentTariff} in period ${p.periodStart}`);
      }
      guardErrors.push(recon - p.billedUsd);
    }
  }
  let guardStatus: GuardStatus = "unverified";
  let maxAbsErrorUsd: number | null = null;
  let meanSignedErrorUsd: number | null = null;
  if (guardErrors.length > 0) {
    maxAbsErrorUsd = Math.max(...guardErrors.map((e) => Math.abs(e)));
    meanSignedErrorUsd = guardErrors.reduce((a, b) => a + b, 0) / guardErrors.length;
    guardStatus = maxAbsErrorUsd <= toleranceUsd ? "passed" : "failed";
  }

  const totals = tariffNames.map((name) =>
    periods.reduce((acc, p) => acc + (p.costsByTariff[name] ?? 0), 0),
  );
  const energies = tariffNames.map((name) =>
    periods.reduce((acc, p) => acc + (p.energyByTariff[name] ?? 0), 0),
  );
  const fixeds = tariffNames.map((name) =>
    periods.reduce((acc, p) => acc + (p.fixedByTariff[name] ?? 0), 0),
  );

  const currentIdx = tariffNames.indexOf(currentTariff);
  const currentTotal = totals[currentIdx]!;

  let winnerIdx = 0;
  for (let t = 1; t < tariffNames.length; t++) {
    if (totals[t]! < totals[winnerIdx]!) {
      winnerIdx = t;
    }
  }

  const bestEach = periods.map((p) =>
    Math.min(...tariffNames.map((name) => p.costsByTariff[name] ?? Infinity)),
  );

  const tariffRows: TariffComparisonRow[] = tariffNames.map((name, t) => {
    const regrets = periods.map((p, w) => (p.costsByTariff[name] ?? 0) - bestEach[w]!);
    const wins = periods.filter((p, w) => (p.costsByTariff[name] ?? 0) === bestEach[w]!).length;
    const meanRegret = regrets.reduce((a, b) => a + b, 0) / periods.length;
    const worstRegret = Math.max(...regrets);
    const total = totals[t]!;
    return {
      name,
      isCurrent: t === currentIdx,
      totalUsd: total,
      energyUsd: energies[t]!,
      fixedUsd: fixeds[t]!,
      usdPerDay: total / scoredDays,
      savingsVsCurrentUsd: currentTotal - total,
      savingsVsCurrentPct: currentTotal === 0 ? null : (100 * (currentTotal - total)) / currentTotal,
      periodWins: wins,
      meanPeriodRegretUsd: meanRegret,
      worstPeriodRegretUsd: worstRegret,
      breakEvenEnergyPriceScaleVsCurrent:
        t === currentIdx ? null : priceBreakEven(currentTotal, energies[t]!, fixeds[t]!),
      breakEvenUsageScaleVsCurrent:
        t === currentIdx
          ? null
          : usageBreakEven(energies[currentIdx]!, fixeds[currentIdx]!, energies[t]!, fixeds[t]!),
    };
  });

  let minimaxIdx = 0;
  for (let t = 1; t < tariffRows.length; t++) {
    if (tariffRows[t]!.worstPeriodRegretUsd < tariffRows[minimaxIdx]!.worstPeriodRegretUsd) {
      minimaxIdx = t;
    }
  }

  let loo: TariffComparisonReport["leaveOnePeriodOut"] = null;
  if (periods.length >= 2) {
    let unchanged = 0;
    for (let drop = 0; drop < periods.length; drop++) {
      let bestDrop = 0;
      let bestCost = Infinity;
      for (let t = 0; t < tariffNames.length; t++) {
        const name = tariffNames[t]!;
        const c = totals[t]! - (periods[drop]!.costsByTariff[name] ?? 0);
        if (c < bestCost) {
          bestCost = c;
          bestDrop = t;
        }
      }
      if (bestDrop === winnerIdx) {
        unchanged++;
      }
    }
    loo = { windows: periods.length, winnerUnchanged: unchanged };
  }

  let recommendation: string | null;
  let verdict: string;
  if (guardStatus === "failed") {
    recommendation = null;
    verdict =
      "Withheld: the current tariff does not reproduce the bills within the declared tolerance, so no switch recommendation is issued.";
  } else if (winnerIdx === currentIdx) {
    recommendation = tariffNames[winnerIdx]!;
    verdict = `Stay on ${recommendation}: cheapest across scored periods${
      guardStatus === "passed" ? " with bill reproduction verified." : " (no billed period verified it)."
    }`;
  } else {
    recommendation = tariffNames[winnerIdx]!;
    const saving = currentTotal - totals[winnerIdx]!;
    verdict = `Switching to ${recommendation} would have saved $${saving.toFixed(2)} over the scored history${
      guardStatus === "passed"
        ? ", anchored by verified bill reproduction."
        : " (unverified: no billed period supplied)."
    }`;
  }

  return {
    currentTariff,
    scoredPeriods: periods.length,
    scoredDays,
    guard: {
      status: guardStatus,
      toleranceUsd,
      periodsChecked: guardErrors.length,
      maxAbsErrorUsd,
      meanSignedErrorUsd,
    },
    tariffs: tariffRows,
    cheapestTotal: tariffNames[winnerIdx]!,
    minimaxRegretTariff: tariffNames[minimaxIdx]!,
    leaveOnePeriodOut: loo,
    recommendation,
    verdict,
  };
}
