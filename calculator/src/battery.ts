import type { BatteryConfig, BatteryScheduleResult, BatterySlotResult, TimestampOptions } from "./types";
import { assertNonNegativeFinite, isPeakHour, replayPriceUsdPerKwh } from "./tariff";

/**
 * Estimates a cost-minimizing battery charge/discharge schedule over a price
 * vector and optional household base load using marginal spread pairing.
 *
 * Strictly preserves:
 * - State of charge within [minSocFraction * capacityKwh, maxSocFraction * capacityKwh]
 * - Per-slot charge/discharge power limits (kW * slotHours)
 * - Symmetric one-way efficiencies eta_c = eta_d = sqrt(roundTripEfficiency)
 * - Optional self-consumption constraint (allowGridExport = false caps discharge at baseLoadKwh)
 * - Throughput degradation hurdle (degradationUsdPerKwh)
 */
export function estimateBatterySchedule(
  pricesUsdPerKwh: readonly number[],
  config: BatteryConfig,
  slotHours = 1.0,
  baseLoadKwh?: readonly number[],
  timestamps?: readonly string[],
): BatteryScheduleResult {
  if (!pricesUsdPerKwh.length) {
    throw new Error("pricesUsdPerKwh must cover at least one slot");
  }
  assertNonNegativeFinite("slotHours", slotHours);
  if (slotHours <= 0) {
    throw new RangeError("slotHours must be positive");
  }
  assertNonNegativeFinite("capacityKwh", config.capacityKwh);
  assertNonNegativeFinite("maxChargeKw", config.maxChargeKw);
  assertNonNegativeFinite("maxDischargeKw", config.maxDischargeKw);
  if (
    !Number.isFinite(config.roundTripEfficiency) ||
    config.roundTripEfficiency <= 0 ||
    config.roundTripEfficiency > 1
  ) {
    throw new RangeError("roundTripEfficiency must be in (0, 1]");
  }
  const minSocFrac = config.minSocFraction ?? 0.1;
  const maxSocFrac = config.maxSocFraction ?? 1.0;
  const initSocFrac = config.initialSocFraction ?? minSocFrac;
  if (minSocFrac < 0 || maxSocFrac > 1 || minSocFrac > maxSocFrac) {
    throw new RangeError("Require 0 <= minSocFraction <= maxSocFraction <= 1");
  }
  if (initSocFrac < minSocFrac || initSocFrac > maxSocFrac) {
    throw new RangeError("initialSocFraction must lie within [minSocFraction, maxSocFraction]");
  }
  const degradationUsdPerKwh = assertNonNegativeFinite(
    "degradationUsdPerKwh",
    config.degradationUsdPerKwh ?? 0,
  );
  const allowGridExport = config.allowGridExport ?? false;

  const n = pricesUsdPerKwh.length;
  const load = baseLoadKwh ?? new Array<number>(n).fill(0);
  if (load.length !== n) {
    throw new Error("baseLoadKwh length must match pricesUsdPerKwh length");
  }
  for (let i = 0; i < n; i++) {
    assertNonNegativeFinite("price", pricesUsdPerKwh[i]!);
    assertNonNegativeFinite("baseLoadKwh", load[i]!);
  }

  const eta = Math.sqrt(config.roundTripEfficiency);
  const rte = config.roundTripEfficiency;
  const minSoc = minSocFrac * config.capacityKwh;
  const maxSoc = maxSocFrac * config.capacityKwh;
  const usableCapacity = Math.max(0, maxSoc - minSoc);
  const maxChargeGrid = config.maxChargeKw * slotHours;
  const maxDischargeGrid = config.maxDischargeKw * slotHours;

  const chargeGrid = new Array<number>(n).fill(0);
  const dischargeGrid = new Array<number>(n).fill(0);

  // Pair cheapest earlier charging slots with most expensive later discharging
  // slots whenever spread covers round-trip losses and throughput degradation.
  // Discretized to 0.05 kWh steps for predictable SoC feasibility on personal runs.
  const canMove = (cIdx: number, dIdx: number, addChargeGrid: number): boolean => {
    const addDischargeGrid = addChargeGrid * rte;
    if (chargeGrid[cIdx]! + addChargeGrid > maxChargeGrid + 1e-12) {
      return false;
    }
    if (dischargeGrid[dIdx]! + addDischargeGrid > maxDischargeGrid + 1e-12) {
      return false;
    }
    if (!allowGridExport && dischargeGrid[dIdx]! + addDischargeGrid > load[dIdx]! + 1e-12) {
      return false;
    }
    let soc = initSocFrac * config.capacityKwh;
    for (let i = 0; i < n; i++) {
      const ch = chargeGrid[i]! + (i === cIdx ? addChargeGrid : 0);
      const dis = dischargeGrid[i]! + (i === dIdx ? addDischargeGrid : 0);
      soc += ch * eta - dis / eta;
      if (soc < minSoc - 1e-9 || soc > maxSoc + 1e-9) {
        return false;
      }
    }
    return true;
  };

  interface Pair {
    cIdx: number;
    dIdx: number;
    marginPerGridCharge: number;
  }

  const pairs: Pair[] = [];
  for (let c = 0; c < n; c++) {
    for (let d = c + 1; d < n; d++) {
      const margin =
        pricesUsdPerKwh[d]! * rte -
        pricesUsdPerKwh[c]! -
        degradationUsdPerKwh * rte;
      if (margin > 1e-12) {
        pairs.push({ cIdx: c, dIdx: d, marginPerGridCharge: margin });
      }
    }
  }
  pairs.sort((a, b) => b.marginPerGridCharge - a.marginPerGridCharge || a.cIdx - b.cIdx || a.dIdx - b.dIdx);

  const stepGrid = usableCapacity > 0 ? Math.min(0.25, usableCapacity / 100) : 0;
  if (stepGrid > 0) {
    for (const pair of pairs) {
      const remCharge = maxChargeGrid - chargeGrid[pair.cIdx]!;
      const remDischargeByPower = (maxDischargeGrid - dischargeGrid[pair.dIdx]!) / rte;
      const remDischargeByLoad = allowGridExport
        ? Infinity
        : (load[pair.dIdx]! - dischargeGrid[pair.dIdx]!) / rte;
      let maxAdd = Math.min(remCharge, remDischargeByPower, remDischargeByLoad);
      if (maxAdd <= 1e-12) {
        continue;
      }

      // Compute exact maximum SoC-feasible transfer between cIdx and dIdx.
      let soc = initSocFrac * config.capacityKwh;
      let minHeadroom = Infinity;
      for (let i = 0; i < n; i++) {
        soc += chargeGrid[i]! * eta - dischargeGrid[i]! / eta;
        if (i >= pair.cIdx && i < pair.dIdx) {
          minHeadroom = Math.min(minHeadroom, maxSoc - soc);
        }
      }
      const remBySoc = Math.max(0, minHeadroom / eta);
      const transfer = Math.min(maxAdd, remBySoc);
      if (transfer > 1e-12 && canMove(pair.cIdx, pair.dIdx, transfer)) {
        chargeGrid[pair.cIdx] = chargeGrid[pair.cIdx]! + transfer;
        dischargeGrid[pair.dIdx] = dischargeGrid[pair.dIdx]! + transfer * rte;
      }
    }
  }

  let soc = initSocFrac * config.capacityKwh;
  let totalCharged = 0;
  let totalDischarged = 0;
  let baselineCost = 0;
  let adjustedCost = 0;
  const slots: BatterySlotResult[] = [];

  for (let i = 0; i < n; i++) {
    const ch = chargeGrid[i]!;
    const dis = dischargeGrid[i]!;
    soc += ch * eta - dis / eta;
    const clampedSoc = Math.max(minSoc, Math.min(maxSoc, soc));
    const netGrid = load[i]! + ch - dis;
    const p = pricesUsdPerKwh[i]!;
    const baseCost = load[i]! * p;
    const adjCost = netGrid * p;

    totalCharged += ch;
    totalDischarged += dis;
    baselineCost += baseCost;
    adjustedCost += adjCost;

    slots.push({
      index: i,
      timestamp: timestamps?.[i],
      priceUsdPerKwh: p,
      baseLoadKwh: load[i]!,
      chargeKwh: ch,
      dischargeKwh: dis,
      netGridKwh: netGrid,
      socKwh: clampedSoc,
      socFraction: config.capacityKwh > 0 ? clampedSoc / config.capacityKwh : 0,
      baselineCostUsd: baseCost,
      adjustedCostUsd: adjCost,
    });
  }

  const grossSavings = baselineCost - adjustedCost;
  const degradationCost = totalDischarged * degradationUsdPerKwh;
  return {
    slotHours,
    slots,
    totalChargedKwh: totalCharged,
    totalDischargedKwh: totalDischarged,
    efficiencyLossKwh: Math.max(0, totalCharged - totalDischarged),
    finalSocKwh: soc,
    baselineCostUsd: baselineCost,
    adjustedEnergyCostUsd: adjustedCost,
    grossSavingsUsd: grossSavings,
    degradationCostUsd: degradationCost,
    netSavingsUsd: grossSavings - degradationCost,
    equivalentCycles: usableCapacity > 0 ? totalDischarged / usableCapacity : 0,
    effectiveRoundTripEfficiency: totalCharged > 0 ? totalDischarged / totalCharged : rte,
  };
}

export interface LoadShiftResult {
  totalKwhBefore: number;
  totalKwhAfter: number;
  removedKwh: number;
  shiftedKwh: number;
  requestedShiftKwh: number;
  overloadSlots: number;
  energySavingsUsd: number;
  usageFeesUsd: number;
  totalSavingsUsd: number;
  modifiedKwh: number[];
}

/**
 * Mirrors dashboard_ui/decisions.js simulate() for peak-to-offpeak shifting
 * with watt reduction, per-interval cap, and later off-peak preference.
 */
export function simulateLoadShift(
  timestamps: readonly string[],
  kwh: readonly number[],
  peakPrice: number,
  offpeakPrice: number,
  mfcRate: number,
  derRate: number,
  fraction: number,
  wattsReduction: number,
  loadLimitKw: number,
  holidays?: readonly string[],
  options?: TimestampOptions,
): LoadShiftResult {
  if (!Number.isFinite(fraction) || fraction < 0 || fraction > 1) {
    throw new RangeError("fraction must be between 0 and 1");
  }
  assertNonNegativeFinite("wattsReduction", wattsReduction);
  assertNonNegativeFinite("loadLimitKw", loadLimitKw);
  if (loadLimitKw === 0) {
    throw new RangeError("loadLimitKw must be positive");
  }
  if (timestamps.length !== kwh.length || timestamps.length === 0) {
    throw new Error("timestamps and kwh must be non-empty and equal length");
  }

  const slotCap = loadLimitKw / 4;
  const rows = timestamps.map((ts, i) => ({
    ts,
    kwh: assertNonNegativeFinite("interval kwh", kwh[i]!),
    pk: isPeakHour(ts, holidays, options),
  }));
  const modified = rows.map((r) => Math.max(0, r.kwh - wattsReduction / 4000));
  const totalBefore = rows.reduce((a, r) => a + r.kwh, 0);
  const totalAfter = modified.reduce((a, v) => a + v, 0);
  const removed = totalBefore - totalAfter;

  let requested = 0;
  let shifted = 0;
  let overloads = 0;
  const byDay = new Map<string, number[]>();

  rows.forEach((r, i) => {
    const d = r.ts.slice(0, 10);
    const list = byDay.get(d);
    if (list) {
      list.push(i);
    } else {
      byDay.set(d, [i]);
    }
    if (modified[i]! > slotCap + 1e-9) {
      overloads++;
    }
  });

  for (const indexes of byDay.values()) {
    const sources = indexes.filter((i) => rows[i]!.pk);
    const targets = indexes.filter((i) => !rows[i]!.pk);
    const wanted = sources.reduce((a, i) => a + modified[i]!, 0) * fraction;
    requested += wanted;
    const capacity = targets.reduce((a, i) => a + Math.max(0, slotCap - modified[i]!), 0);
    const move = Math.min(wanted, capacity);
    if (move <= 0) {
      continue;
    }
    const sourceTotal = sources.reduce((a, i) => a + modified[i]!, 0);
    for (const i of sources) {
      modified[i] = modified[i]! - (move * modified[i]!) / sourceTotal;
    }
    let left = move;
    const ordered = targets
      .filter((i) => Number(rows[i]!.ts.slice(11, 13)) >= 19)
      .concat(targets.filter((i) => Number(rows[i]!.ts.slice(11, 13)) < 15));
    for (const i of ordered) {
      const add = Math.min(left, Math.max(0, slotCap - modified[i]!));
      modified[i] = modified[i]! + add;
      left -= add;
      if (left < 1e-10) {
        break;
      }
    }
    shifted += move - left;
  }

  const beforeCost = rows.reduce((a, r) => a + r.kwh * (r.pk ? peakPrice : offpeakPrice), 0);
  const afterCost = rows.reduce((a, r, i) => a + modified[i]! * (r.pk ? peakPrice : offpeakPrice), 0);
  const usageFees = removed * (mfcRate + derRate);
  return {
    totalKwhBefore: totalBefore,
    totalKwhAfter: totalAfter,
    removedKwh: removed,
    shiftedKwh: shifted,
    requestedShiftKwh: requested,
    overloadSlots: overloads,
    energySavingsUsd: beforeCost - afterCost,
    usageFeesUsd: usageFees,
    totalSavingsUsd: beforeCost - afterCost + usageFees,
    modifiedKwh: modified,
  };
}

/**
 * Mirrors dashboard_ui/decisions.js schedule() for one contiguous
 * noninterruptible task inside [earliestHour, deadlineHour].
 */
export function scheduleFlexibleTask(
  date: string,
  powerKw: number,
  durationHours: number,
  earliestHour: number,
  deadlineHour: number,
  supplyUsdPerKwh: number,
  holidays?: readonly string[],
): {
  bestSlot: number;
  bestStartTime: string;
  bestCostUsd: number;
  earliestSlot: number;
  earliestCostUsd: number;
  savingsUsd: number;
  energyKwh: number;
  lengthSlots: number;
} {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    throw new Error(`Invalid date ${date}`);
  }
  assertNonNegativeFinite("powerKw", powerKw);
  assertNonNegativeFinite("durationHours", durationHours);
  if (
    powerKw === 0 ||
    durationHours < 0.25 ||
    durationHours > 24 ||
    Math.abs(durationHours * 4 - Math.round(durationHours * 4)) > 1e-8
  ) {
    throw new RangeError("Use positive powerKw and durationHours in quarter-hour increments");
  }
  if (earliestHour < 0 || deadlineHour > 24 || deadlineHour <= earliestHour || durationHours > deadlineHour - earliestHour) {
    throw new RangeError("Task must fit between earliestHour and deadlineHour on the same day");
  }
  const length = Math.round(durationHours * 4);
  const start = Math.ceil(earliestHour * 4);
  const end = Math.floor(deadlineHour * 4);
  const options: Array<{ slot: number; cost: number }> = [];

  for (let slot = start; slot + length <= end; slot++) {
    let cost = 0;
    for (let q = slot; q < slot + length; q++) {
      const hour = String(Math.floor(q / 4)).padStart(2, "0");
      const min = String((q % 4) * 15).padStart(2, "0");
      cost += (powerKw / 4) * replayPriceUsdPerKwh(`${date}T${hour}:${min}`, "194", supplyUsdPerKwh, holidays);
    }
    options.push({ slot, cost });
  }
  if (!options.length) {
    throw new Error("No feasible start slot");
  }
  options.sort((a, b) => a.cost - b.cost || a.slot - b.slot);
  const best = options[0]!;
  const earliest = options.find((o) => o.slot === start)!;
  const startH = String(Math.floor(best.slot / 4)).padStart(2, "0");
  const startM = String((best.slot % 4) * 15).padStart(2, "0");
  return {
    bestSlot: best.slot,
    bestStartTime: `${startH}:${startM}`,
    bestCostUsd: best.cost,
    earliestSlot: earliest.slot,
    earliestCostUsd: earliest.cost,
    savingsUsd: earliest.cost - best.cost,
    energyKwh: powerKw * durationHours,
    lengthSlots: length,
  };
}
